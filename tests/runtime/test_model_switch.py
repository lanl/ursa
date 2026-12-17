"""Live switches retain each runner's mailbox, history, and public address."""

import asyncio

import pytest

from tests.agents.utils import recording_model
from tests.runtime.fixtures import spawn_managed
from ursa.cli.config import ChatModelConfig, EmbModelConfig
from ursa.runtime import AgentInvocationError, AgentManager
from ursa.runtime.config import RuntimeConfig


@pytest.fixture
async def live_runtime(runtime_factory, monkeypatch):
    def validate(config, kind):
        if config.model == "unavailable":
            raise ValueError(f"Unavailable {kind} model")

    monkeypatch.setattr(
        "ursa.runtime.agent_runtime.validate_model_provider", validate
    )
    monkeypatch.setattr(
        ChatModelConfig,
        "init_chat_model",
        lambda config: recording_model([], config.model),
    )
    manager = AgentManager(runtime=RuntimeConfig(backend="thread"))
    runtime, _ = runtime_factory(
        manager=manager, llm_model={"model": "openai:chat"}
    )
    assert await runtime.run_agent("chat", "original request") == "chat"
    root = runtime.agents["chat"].runtime_id
    child = await spawn_managed(runtime, "root/worker", "child request")
    await asyncio.gather(*runtime._background_agent_tasks)
    return runtime, manager, root, child


async def test_switch_applies_only_to_selected_agent(live_runtime):
    runtime, manager, root, child = live_runtime
    before = await manager.snapshot(child)
    hierarchy = runtime._hierarchies[root].copy()

    await runtime.reconfigure_models(
        ChatModelConfig(model="openai:second"), None, path="root/worker"
    )
    after = await manager.snapshot(child)
    assert after.generation == before.generation
    assert after.state == before.state
    assert runtime._hierarchies[root] == hierarchy
    assert runtime.agent_config("root/worker").llm_model.model == "second"
    assert runtime.agent_config().llm_model.model == "chat"
    assert await runtime.run_active_agent("root/worker", "continue") == "second"
    assert await runtime.run_active_agent("root", "continue") == "chat"
    state = (await manager.snapshot(child)).state
    assert "child request" in [m.content for m in state["messages"]]

    await runtime.reconfigure_model("openai:third", None)
    assert runtime._hierarchies[root] == hierarchy
    assert runtime.active_agent_path == "root"
    assert await runtime.run_active_agent("root", "new root turn") == "third"
    assert await runtime.run_active_agent("root/worker", "more") == "second"
    assert await manager.call(root, "list_subagents") == list(hierarchy)
    await runtime.restart_agent("chat")
    assert await runtime.run_active_agent("root", "restart") == "third"


@pytest.mark.parametrize("kind", ["chat", "embedding"])
async def test_failed_switch_leaves_the_active_hierarchy_intact(
    live_runtime, kind
):
    runtime, manager, root, child = live_runtime
    before = await manager.snapshot(root)
    with pytest.raises(AgentInvocationError, match=f"Unavailable {kind} model"):
        await runtime.reconfigure_models(
            ChatModelConfig(
                model="openai:unavailable"
                if kind == "chat"
                else "openai:second"
            ),
            EmbModelConfig(model="openai:unavailable"),
        )
    assert runtime.agent_config().llm_model.model == "chat"
    assert runtime._hierarchies[root]["root/worker"] == child
    assert (await manager.snapshot(root)).state == before.state
    assert await runtime.run_active_agent("root", "retry") == "chat"


async def test_switch_preserves_buffered_followup(live_runtime):
    runtime, _, root, _ = live_runtime
    runtime._mark_working(root, 1)
    followup = asyncio.create_task(runtime.run_active_agent("root", "queued"))
    try:
        await asyncio.sleep(0)
        assert runtime.hierarchy_status()[0].pending_messages == 1
        await runtime.reconfigure_model("openai:replacement", None)
        assert runtime.hierarchy_status()[0].pending_messages == 1
    finally:
        runtime._mark_working(root, -1)
    assert await asyncio.wait_for(followup, 5) == "replacement"


async def test_cancelled_picker_keeps_accepted_switch_consistent(
    live_runtime, monkeypatch
):
    runtime, manager, root, _ = live_runtime
    accepted = asyncio.Event()
    release = asyncio.Event()
    reconfigure = manager.reconfigure_agent

    async def delayed_response(agent_id, config):
        await reconfigure(agent_id, config)
        accepted.set()
        await release.wait()

    monkeypatch.setattr(manager, "reconfigure_agent", delayed_response)
    switch = asyncio.create_task(
        runtime.reconfigure_model("openai:second", None)
    )
    await asyncio.wait_for(accepted.wait(), 5)
    switch.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await switch
    assert runtime.agent_config().llm_model.model == "second"
    assert await manager.invoke(root, "after cancellation") == "second"


async def test_switch_resolves_new_providers_inherited_key(
    runtime_factory, monkeypatch
):
    monkeypatch.setenv("PRIMARY_KEY", "primary")
    monkeypatch.setenv("SECONDARY_KEY", "secondary")
    runtime, _ = runtime_factory(
        llm_model={"model": "test", "inference_provider": "primary"},
        inference_providers={
            name: {
                "model_provider": "openai",
                "base_url": f"https://{name}.example.test",
                "api_key": {"env": f"{name.upper()}_KEY"},
            }
            for name in ("primary", "secondary")
        },
    )
    selected = runtime.agent_config().llm_model
    assert "api_key" not in selected.model_fields_set
    await runtime.reconfigure_models(
        selected.model_copy(update={"inference_provider": "secondary"}), None
    )
    assert (
        runtime.agent_config().llm_model.api_key.get_secret_value()
        == "secondary"
    )


async def test_picker_can_correct_a_failed_first_launch(
    runtime_factory, monkeypatch
):
    def validate(config, kind):
        if config.model == "unavailable":
            raise ValueError("Unknown model")

    monkeypatch.setattr(
        "ursa.runtime.agent_runtime.validate_model_provider", validate
    )
    runtime, _ = runtime_factory(
        manager=AgentManager(runtime=RuntimeConfig(backend="thread")),
        llm_model={"model": "openai:unavailable"},
    )
    with pytest.raises(AgentInvocationError, match="Unknown model"):
        await runtime.run_agent("chat", "first attempt")
    await runtime.reconfigure_model("openai:replacement", None)
    assert await runtime.run_agent("chat", "retry") == "ok"


async def test_live_switch_reuses_tools_and_restart_rediscovers_them(
    runtime_factory, monkeypatch
):
    from langchain_core.tools import tool

    from ursa.agents.base import AgentWithTools

    discoveries = []

    async def discover(agent, client):
        name = f"lookup_{len(discoveries)}"

        @tool(
            name,
            args_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        )
        def lookup(query: str) -> str:
            """Search the remote catalog."""
            return query

        discoveries.append(name)
        agent.add_tool(lookup)
        return {name: "catalog"}

    monkeypatch.setattr(
        "ursa.runtime.agent_runtime.validate_model_provider", lambda *_: None
    )
    monkeypatch.setattr(
        "ursa.runtime.agent_runtime.start_mcp_client", lambda _: object()
    )
    monkeypatch.setattr(AgentWithTools, "add_mcp_tools", discover)
    runtime, manager = runtime_factory(
        manager=AgentManager(runtime=RuntimeConfig(backend="thread")),
        mcp_servers={
            "catalog": {
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
            }
        },
    )
    root = await runtime.get_agent("chat")
    await runtime.reconfigure_model("openai:replacement", None)
    tools = await manager.call(root.runtime_id, "describe_mcp_tools")
    assert [item["name"] for item in tools["tools"]] == ["lookup_0"]
    assert discoveries == ["lookup_0"]
    await runtime.restart_agent("chat")
    assert discoveries == ["lookup_0", "lookup_1"]
    assert runtime._cached_mcp_tool_specs()[0]["name"] == "lookup_1"
