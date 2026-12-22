import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain.tools import ToolException, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from tests.agents.utils import RecordingChatModel, tool_call_message
from ursa.agents.chat_agent import ChatAgent
from ursa.tools import download_file_tool, get_supported_term_tools, run_command
from ursa.tools.term_tool import TERM_TOOLS


@pytest.fixture
async def agent(chat_model, tmp_path):
    agent = ChatAgent(llm=chat_model, workspace=tmp_path)
    yield agent
    await agent.stop_message_loop(descendants=True)


def test_network_policy_removes_builtin_network_tools_on_linux(
    monkeypatch, chat_model, tmpdir
):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setattr("platform.system", lambda: "Linux")

    agent = ChatAgent(llm=chat_model, workspace=tmpdir, use_web=True)

    assert "term" in agent.tools
    assert "download_file_tool" not in agent.tools
    assert "run_web_search" not in agent.tools
    assert "run_osti_search" not in agent.tools
    assert "run_arxiv_search" not in agent.tools

    agent.add_tool(download_file_tool)
    assert "download_file_tool" not in agent.tools


async def test_chat_agent_appends_ai_response(chat_model, tmpdir):
    agent = ChatAgent(llm=chat_model, workspace=tmpdir)
    user_prompt = "Share a quick greeting."
    initial_message = HumanMessage(content=user_prompt)

    result = await agent.ainvoke({
        "messages": [initial_message],
        "thread_id": agent.thread_id,
    })

    assert "messages" in result
    messages = result["messages"]
    assert len(messages) >= 2
    assert messages[0].type == "human"
    assert messages[0].content == user_prompt

    ai_message = messages[-1]
    assert isinstance(ai_message, AIMessage)
    assert ai_message.type == "ai"
    assert ai_message.usage_metadata["total_tokens"] > 0
    assert result["thread_id"] == agent.thread_id


@pytest.mark.parametrize("parallel", [None, False, True])
def test_chat_agent_preserves_openai_parallel_tool_setting(tmp_path, parallel):
    options = {} if parallel is None else {"parallel_tool_calls": parallel}
    model = ChatOpenAI(
        model="gpt-5.4", api_key="test-key", model_kwargs=options
    )

    agent = ChatAgent(llm=model, workspace=tmp_path)

    assert "parallel_tool_calls" not in agent.llm.kwargs
    assert agent.llm.bound.model_kwargs == options


async def test_chat_agent_runs_independent_tool_calls_concurrently(tmp_path):
    """One tool-call turn uses LangGraph's concurrent ToolNode execution."""
    model = RecordingChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": f"{name}_independent_action",
                        "args": {},
                        "id": name,
                        "type": "tool_call",
                    }
                    for name in ("first", "second")
                ],
            ),
            AIMessage(content="Both independent actions completed."),
        ]
    )
    first_started = asyncio.Event()
    second_started = asyncio.Event()

    @tool
    async def first_independent_action() -> str:
        """Complete the first independent action."""
        first_started.set()
        await asyncio.wait_for(second_started.wait(), timeout=5)
        return "first complete"

    @tool
    async def second_independent_action() -> str:
        """Complete the second independent action."""
        second_started.set()
        await asyncio.wait_for(first_started.wait(), timeout=5)
        return "second complete"

    agent = ChatAgent(llm=model, workspace=tmp_path)
    agent.add_tool([first_independent_action, second_independent_action])

    result = await agent.ainvoke("Run the independent actions together.")

    assert (
        result["messages"][-1].content == "Both independent actions completed."
    )
    assert [m.content for m in result["messages"] if m.type == "tool"] == [
        "first complete",
        "second complete",
    ]


async def test_spawn_startup_timeout_is_a_recoverable_tool_error(agent):
    async def failed_start(_name, _message, _agent_type):
        raise RuntimeError(
            "Agent 'session:sub:root/slow' did not become ready within 120 seconds"
        )

    agent._process_runtime = SimpleNamespace(spawn_subagent=failed_start)
    with pytest.raises(ToolException, match="did not become ready"):
        await agent.tools["spawn_agent"].ainvoke({
            "name": "slow",
            "message": "Work on an independent task.",
        })


async def test_chat_agent_exposes_hierarchy_tools(agent):
    assert {
        "spawn_agent",
        "send_message",
        "wait_for",
        "stop_agent",
        "list_agents",
    } <= agent.tools.keys()
    spawned = await agent.tools["spawn_agent"].ainvoke({
        "name": "reviewer",
        "message": "Review the greeting.",
    })

    assert spawned.startswith("Spawned agent root/reviewer\n\n")
    reviewer = agent.resolve_agent("root/reviewer")
    assert reviewer.agent_path == "root/reviewer"

    nested = await reviewer.tools["spawn_agent"].ainvoke({
        "name": "critic",
        "message": "Critique the greeting.",
    })
    assert nested.startswith("Spawned agent root/reviewer/critic\n\n")
    assert (await reviewer.tools["list_agents"].ainvoke({})).splitlines() == [
        "root",
        "root/reviewer (self)",
        "root/reviewer/critic",
    ]

    listing = await agent.tools["list_agents"].ainvoke({})
    assert listing.splitlines() == [
        "root (self)",
        "root/reviewer",
        "root/reviewer/critic",
    ]

    response = await agent.tools["send_message"].ainvoke({
        "target": "root/reviewer",
        "message": "Share a quick greeting.",
    })
    assert isinstance(response, str)
    assert response


async def test_spawn_agent_limit_becomes_recoverable_tool_error(
    chat_model, tmp_path
):
    agent = ChatAgent(
        llm=chat_model,
        workspace=tmp_path,
        subagent_max_agents=1,
    )
    await agent.tools["spawn_agent"].ainvoke({
        "name": "first",
        "message": "Handle the first task.",
    })

    with pytest.raises(ToolException) as error:
        await agent.tools["spawn_agent"].ainvoke({
            "name": "overflow",
            "message": "This should not launch.",
        })

    assert "subagents.max_agents=1" in str(error.value)
    assert agent.handle_tool_errors(error.value) == str(error.value)
    assert [member.agent_path for member in agent.walk_agents()] == [
        "root",
        "root/first",
    ]

    listing = await agent.tools["list_agents"].ainvoke({})
    assert "root/first" in listing
    await agent.stop_message_loop(descendants=True)


async def test_local_spawn_agent_rejects_host_agent_type_selection(agent):
    with pytest.raises(ToolException, match="managed AgentRuntime"):
        await agent.tools["spawn_agent"].ainvoke({
            "name": "worker",
            "message": "Execute the plan.",
            "agent_type": "execute",
        })

    assert [member.agent_path for member in agent.walk_agents()] == ["root"]


async def test_invalid_spawn_name_returns_an_error_to_the_model(tmp_path):
    model = RecordingChatModel(
        script=[
            tool_call_message(
                "spawn_agent",
                {"name": "bad/name", "message": "Review this."},
                "invalid",
            ),
            AIMessage(content="I'll choose a single name."),
        ]
    )
    agent = ChatAgent(llm=model, workspace=tmp_path)
    result = await agent.ainvoke("Delegate this review.")
    error = model.calls[-1][-1]
    assert error.type == "tool"
    assert error.tool_call_id == "invalid"
    assert error.status == "error"
    assert "Subagent names" in error.content
    assert result["messages"][-1].content == "I'll choose a single name."


@pytest.mark.parametrize(
    "bridge_method", [None, "send_message", "wait_for_agent"]
)
async def test_unknown_agent_path_is_a_recoverable_hierarchy_tool_error(
    agent, monkeypatch, bridge_method
):
    spawned = await agent.tools["spawn_agent"].ainvoke({
        "name": "reviewer",
        "message": "Review this normally.",
    })
    assert spawned.startswith("Spawned agent root/reviewer")
    caller = agent.resolve_agent("root/reviewer")
    tool_name = "send_message"
    options = {"target": "../foo", "message": "Please review this."}
    if bridge_method is not None:
        caller = agent
        error = RuntimeError("Unknown agent path '../foo' from 'root'")
        bridge = SimpleNamespace(**{
            bridge_method: AsyncMock(side_effect=error)
        })
        monkeypatch.setattr(agent, "_process_runtime", bridge, raising=False)
        if bridge_method == "wait_for_agent":
            tool_name = "wait_for"
            options = {"target": "../foo", "timeout_seconds": 0}
    with pytest.raises(ToolException, match="Unknown agent path"):
        await caller.tools[tool_name].ainvoke(options)
    if bridge_method is not None:
        monkeypatch.delattr(agent, "_process_runtime")
    assert "root/reviewer" in await agent.tools["list_agents"].ainvoke({})


async def test_managed_hierarchy_tool_queues_broadcast_in_input_order(agent):
    expected = [
        f"Message queued for {target}."
        for target in ("first", "missing", "second")
    ]
    send_to_runtime = AsyncMock(
        return_value=[{"result": ack} for ack in expected]
    )
    agent._process_runtime = SimpleNamespace(send_messages=send_to_runtime)
    response = await agent.tools["send_message"].ainvoke({
        "target": ["first", "missing", "second"],
        "message": "Review this.",
    })
    send_to_runtime.assert_awaited_once_with(
        ["first", "missing", "second"], "Review this."
    )
    assert response.split("\n\n") == expected


def test_network_policy_removes_builtin_network_tools(
    monkeypatch, chat_model, tmpdir
):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")

    agent = ChatAgent(llm=chat_model, workspace=tmpdir, use_web=True)

    if get_supported_term_tools():
        assert "term" in agent.tools
        assert "run_command" not in agent.tools
    else:
        assert "run_command" in agent.tools
    assert "download_file_tool" not in agent.tools
    assert "run_web_search" not in agent.tools
    assert "run_osti_search" not in agent.tools
    assert "run_arxiv_search" not in agent.tools

    agent.add_tool(download_file_tool)
    assert "download_file_tool" not in agent.tools


class _TermCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize("screen", [True, False], ids=["ghostty", "process"])
def test_chat_agent_registers_supported_terminal_tools(
    monkeypatch, tmp_path, screen
):
    monkeypatch.setenv("URSA_SBX", "0")
    monkeypatch.setattr(
        "ursa.tools.term_tool.term_manager.supports_screen", lambda: screen
    )
    agent = ChatAgent(
        llm=_TermCallingModel(messages=iter([])), workspace=tmp_path
    )
    expected = {"term", "term_read", "term_send", "term_close"}
    if screen:
        expected.update(["term_click", "term_scroll", "term_resize"])
    assert {name for name in agent.tools if name.startswith("term")} == expected
    assert "run_command" not in agent.tools


@pytest.mark.parametrize(
    "enabled, level, sandboxed",
    [
        (None, "default", True),
        ("1", " None ", True),
        ("0", "default", False),
        ("1", " YOLO ", False),
    ],
)
def test_windows_chat_command_tools(
    monkeypatch, tmp_path, chat_model, enabled, level, sandboxed
):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", level)
    if enabled is None:
        monkeypatch.delenv("URSA_SBX", raising=False)
    else:
        monkeypatch.setenv("URSA_SBX", enabled)

    agent = ChatAgent(llm=chat_model, workspace=tmp_path)
    if sandboxed:
        assert get_supported_term_tools() == []
        assert agent.tools["run_command"] is run_command
        assert not any(tool.name in agent.tools for tool in TERM_TOOLS)
        agent.add_tool(TERM_TOOLS)
        assert not any(tool.name in agent.tools for tool in TERM_TOOLS)
    else:
        assert "run_command" not in agent.tools
        assert {
            "term",
            "term_read",
            "term_send",
            "term_close",
        } <= agent.tools.keys()


async def test_chat_agent_dispatches_and_reads_detached_terminal(
    monkeypatch, tmp_path
):
    calls = [
        ("term", {"cmd": "interactive"}, "launch"),
        ("term_read", {"term_id": "PyTerm01", "until": "ready"}, "read"),
        ("term_read", {"term_id": "Missing1"}, "stale"),
    ]
    model = _TermCallingModel(
        messages=iter([
            *[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tool,
                            "args": args,
                            "id": call_id,
                            "type": "tool_call",
                        }
                    ],
                )
                for tool, args, call_id in calls
            ],
            AIMessage(content="Terminal inspected."),
        ])
    )

    async def assess_safety(command, runtime):
        assert "interactive" in command
        return SimpleNamespace(is_safe=True)

    class Manager:
        def supports_screen(self):
            return True

        async def create(self, cmd, *, cwd):
            assert cmd == "interactive"
            assert cwd == tmp_path
            return SimpleNamespace(term_id="PyTerm01")

        async def wait(self, term_id):
            await asyncio.Future()

        async def read(self, term_id, *, until, **kwargs):
            if term_id == "Missing1":
                raise KeyError(term_id)
            assert term_id == "PyTerm01" and until == "ready"
            return {"text": "ready", "reason": "matched"}

    monkeypatch.setattr(
        "ursa.tools.term_tool.assess_command_safety", assess_safety
    )
    monkeypatch.setattr("ursa.tools.term_tool.TERM_TIMEOUT", 0.01)
    monkeypatch.setattr("ursa.tools.term_tool.term_manager", Manager())
    agent = ChatAgent(llm=model, workspace=tmp_path)
    result = await agent.ainvoke({
        "messages": [
            HumanMessage(content="Open the terminal and check its prompt.")
        ],
        "thread_id": agent.thread_id,
    })
    launched, read, stale = [
        msg for msg in result["messages"] if msg.type == "tool"
    ]
    assert (
        json.loads(launched.content)
        == launched.artifact
        == {"term_id": "PyTerm01"}
    )
    assert json.loads(read.content) == {"text": "ready", "reason": "matched"}
    assert (
        stale.status == "error"
        and "Unknown terminal ID 'Missing1'" in stale.content
    )
    assert result["messages"][-1].content == "Terminal inspected."


async def test_sync_stream_opens_terminal_and_sync_input_works_inside_caller_loop(
    monkeypatch, tmp_path, terminal_sandbox
):
    from ursa.tools.term_tool import term_close, term_read, term_send

    safety_prompts = []

    class Model(_TermCallingModel):
        def with_structured_output(self, schema, **kwargs):
            def invoke(prompt):
                safety_prompts.append(prompt)
                return {"is_safe": True, "reason": "test"}

            return SimpleNamespace(invoke=invoke)

    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "default")
    (tmp_path / "prompt.py").write_text("print('ANSWER=' + input('Ready? '))\n")
    model = Model(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "term",
                        "args": {"cmd": "python -u prompt.py"},
                        "type": "tool_call",
                        "id": "launch",
                    }
                ],
            ),
            AIMessage(content="Started."),
        ])
    )
    agent = ChatAgent(llm=model, workspace=tmp_path)
    agent.storage.put(("workspace", "safe_codes"), "sync-chat-test", {})
    with monkeypatch.context() as launch_settings:
        launch_settings.setattr("ursa.tools.term_tool.TERM_TIMEOUT", 0.05)
        updates = list(
            agent.stream({
                "messages": [HumanMessage(content="Start the prompt.")],
                "thread_id": agent.thread_id,
            })
        )
    tool_update = next(
        update["tool_node"] for update in updates if "tool_node" in update
    )
    launch = tool_update["messages"][0]
    args = launch.artifact
    assert args == json.loads(launch.content) and "term_id" in args
    try:
        assert any("sync-chat-test" in prompt for prompt in safety_prompts)
        assert (
            term_read.invoke({**args, "until": "Ready?", "timeout": 5})[
                "reason"
            ]
            == "matched"
        )
        term_send.invoke({**args, "text": "yes"})
        term_send.invoke({**args, "key": "enter"})
        assert (
            "ANSWER=yes"
            in term_read.invoke({**args, "until": "ANSWER=yes", "timeout": 5})[
                "text"
            ]
        )
    finally:
        term_close.invoke(args)
