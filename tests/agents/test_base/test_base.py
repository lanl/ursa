import asyncio
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel

# LangChain core bits
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

# Your project imports
from ursa.agents.base import AgentContext, AgentWithTools, BaseAgent
from ursa.agents.chat_agent import BasicChatAgent
from ursa.util import Checkpointer
from ursa.util.checkpoint_retention import CheckpointPruneResult
from ursa.util.events import DEFAULT_EVENT_LOGGING_HANDLER

FIXED_MONOTONIC_TIMESTAMP_NS = 123456789


# --- Tiny offline model that triggers LLM callbacks and returns usage ---
class TinyCountingModel(BaseChatModel):
    """
    Offline fake chat model:
      - Pretends to be "openai:o3" (so it matches pricing.json keys)
      - Emits small token usage numbers (4 in, 5 out)
      - Never calls any external APIs
    """

    model: str = "openai:o3"

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        # Simulate a small response with usage metadata
        usage = {"input_tokens": 4, "output_tokens": 5, "total_tokens": 9}
        # Also mirror provider-style fields in response_metadata for robustness
        response_metadata = {
            "model": self.model,
            "token_usage": {
                "prompt_tokens": 4,
                "completion_tokens": 5,
                "total_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 0},
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        ai = AIMessage(
            content="ok",
            response_metadata=response_metadata,
            usage_metadata=usage,
        )
        return ChatResult(generations=[ChatGeneration(message=ai)])


class SpecState(TypedDict, total=False):
    messages: Annotated[list, add_messages]


# --- Minimal agent under test (subclasses BaseAgent and makes one LLM call) ---
class Agent(BaseAgent):
    def __init__(
        self,
        llm,
        checkpointer=None,
        enable_metrics=False,
        metrics_dir="ursa_metrics",
        autosave_metrics=True,
        **kwargs,
    ):
        super().__init__(
            llm,
            checkpointer=checkpointer,
            enable_metrics=enable_metrics,
            metrics_dir=metrics_dir,
            **kwargs,
        )

    def _run_impl(self, state: SpecState):
        # Make one LLM call with callbacks + metadata wired in via build_config()
        cfg = self.build_config(tags=["TestAgent"])
        _ = self.llm.invoke(state["messages"], config=cfg)
        # Return something that looks like your agents' shape
        return {"messages": [AIMessage(content="done")]}

    def _build_graph(self):
        self.add_node(self._run_impl, "run_impl")
        self.graph.set_entry_point("run_impl")
        self.graph.set_finish_point("run_impl")


class ChildNodeState(TypedDict, total=False):
    value: str


class ParentNodeState(TypedDict, total=False):
    source: str
    result: str


class ChildNodeAgent(BaseAgent[ChildNodeState]):
    state_type = ChildNodeState

    @staticmethod
    def _uppercase(state: ChildNodeState) -> ChildNodeState:
        return {"value": state["value"].upper()}

    def _build_graph(self):
        self.add_node(self._uppercase, "uppercase")
        self.graph.set_entry_point("uppercase")
        self.graph.set_finish_point("uppercase")


class ParentNodeAgent(BaseAgent[ParentNodeState]):
    state_type = ParentNodeState

    def __init__(self, *args, child: ChildNodeAgent, **kwargs):
        self.child = child
        super().__init__(*args, **kwargs)

    def _build_graph(self):
        self.add_agent_node(
            "child",
            self.child,
            input_fn=lambda state: {"value": state["source"]},
            output_fn=lambda state: {"result": state["value"]},
        )
        self.graph.set_entry_point("child")
        self.graph.set_finish_point("child")


def test_add_agent_node_requires_adapters_and_exposes_one_subgraph(
    tmp_path,
):
    model = TinyCountingModel()
    child = ChildNodeAgent(model, workspace=tmp_path, enable_metrics=False)
    parent = ParentNodeAgent(
        model,
        child=child,
        workspace=tmp_path,
        enable_metrics=False,
    )

    result = parent.invoke({"source": "adapt me"})

    assert result == {"source": "adapt me", "result": "ADAPT ME"}
    assert parent.agent_nodes == {"child": child}
    with pytest.raises(TypeError):
        parent.agent_nodes["other"] = child
    assert [name for name, _graph in parent.compiled_graph.get_subgraphs()] == [
        "child"
    ]
    assert len(parent.compiled_graph.get_graph().nodes) == 3
    parent.close()


def test_add_agent_node_rejects_missing_adapters(tmp_path):
    class InvalidParentNodeAgent(ParentNodeAgent):
        def _build_graph(self):
            self.add_agent_node("child", self.child)

    with pytest.raises(TypeError, match="input_fn.*output_fn"):
        InvalidParentNodeAgent(
            TinyCountingModel(),
            child=ChildNodeAgent(
                TinyCountingModel(),
                workspace=tmp_path,
                enable_metrics=False,
            ),
            workspace=tmp_path,
            enable_metrics=False,
        )


def test_child_tool_change_invalidates_parent_compiled_graph(tmp_path):
    class ToolChildNodeAgent(AgentWithTools, ChildNodeAgent):
        pass

    child = ToolChildNodeAgent(
        TinyCountingModel(), workspace=tmp_path, enable_metrics=False
    )
    parent = ParentNodeAgent(
        TinyCountingModel(),
        child=child,
        workspace=tmp_path,
        enable_metrics=False,
    )
    first_graph = parent.compiled_graph

    @tool
    def added_later() -> str:
        """Return a value."""
        return "value"

    child.add_tool(added_later)

    assert "compiled_graph" not in parent.__dict__
    assert parent.compiled_graph is not first_graph
    parent.close()


def test_composite_detects_async_only_tools_on_a_child(tmp_path):
    child = ChildNodeAgent(
        TinyCountingModel(), workspace=tmp_path, enable_metrics=False
    )

    async def async_tool() -> str:
        return "ok"

    child.tools = [SimpleNamespace(func=None, coroutine=async_tool)]
    parent = ParentNodeAgent(
        TinyCountingModel(),
        child=child,
        workspace=tmp_path,
        enable_metrics=False,
    )

    assert parent._has_async_only_tools()
    parent.close()


@pytest.mark.asyncio
async def test_composite_uses_child_lifecycle_overrides_once(tmp_path):
    class LifecycleChildNodeAgent(ChildNodeAgent):
        def __init__(self, *args, **kwargs):
            self.close_calls = 0
            self.aclose_calls = 0
            super().__init__(*args, **kwargs)

        def close(self):
            self.close_calls += 1
            super().close()

        async def aclose(self):
            self.aclose_calls += 1
            await super().aclose()

    child = LifecycleChildNodeAgent(
        TinyCountingModel(), workspace=tmp_path, enable_metrics=False
    )
    parent = ParentNodeAgent(
        TinyCountingModel(),
        child=child,
        workspace=tmp_path,
        enable_metrics=False,
    )

    parent.close()
    await parent.aclose()

    assert child.close_calls == 1
    assert child.aclose_calls == 1


class EventAgent(Agent):
    def _run_impl(self, state: SpecState, config=None):
        self.events(config).emit("Drafting plan", stage="generate")
        return {"messages": [AIMessage(content="done")]}


class ToolAgent(AgentWithTools, Agent):
    pass


class RecordingAsyncHandler(AsyncCallbackHandler):
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    async def on_custom_event(
        self,
        name: str,
        data,
        *,
        run_id,
        tags=None,
        metadata=None,
        **kwargs,
    ) -> None:
        self.events.append((name, data))


@pytest.fixture(autouse=True)
def fixed_monotonic_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "ursa.util.events.monotonic_ns",
        lambda: FIXED_MONOTONIC_TIMESTAMP_NS,
    )


@pytest.fixture
def pricing_file(tmp_path: Path) -> Path:
    """
    Create a tiny pricing.json that matches the fake model ("openai:o3").
    Prices are per 1K tokens.
      input:  $0.002 / 1K
      output: $0.008 / 1K
    """
    data = {
        "_note": "Test pricing file for unit test",
        "openai:o3": {
            "input_per_1k": 0.002,
            "output_per_1k": 0.008,
            "cached_input_multiplier": 0.25,
        },
    }
    p = tmp_path / "pricing.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def _read_single_metrics_file(metrics_dir: Path) -> dict:
    files = sorted(metrics_dir.glob("*.json"))
    assert files, f"No metrics JSON found in {metrics_dir}"
    # pick the newest
    latest = max(files, key=lambda f: f.stat().st_mtime)
    return json.loads(latest.read_text(encoding="utf-8"))


def test_base_agent_metrics_and_pricing(
    tmpdir: Path, monkeypatch, pricing_file: Path
):
    """
    End-to-end: BaseAgent.invoke() triggers telemetry + pricing using a fake chat model.
    Asserts:
      - llm_events present with 1 call
      - usage_rollup matches fake counts
      - costs computed from pricing.json
      - totals sane
    """
    # Point loader at our local pricing.json
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))

    # Instantiate agent with metrics enabled and autosave on
    agent = Agent(
        llm=TinyCountingModel(),
        enable_metrics=True,
        autosave_metrics=True,
        workspace=tmpdir,
    )

    # Run once (no network); prints telemetry and writes JSON
    out = agent.invoke("hello tiny model")
    assert isinstance(out, dict)
    assert "messages" in out

    # Read the latest metrics JSON
    assert Path(agent.telemetry.output_dir).is_dir()
    payload = _read_single_metrics_file(agent.telemetry.output_dir)

    # Basic structure present
    assert "llm_events" in payload
    assert isinstance(payload["llm_events"], list)
    assert len(payload["llm_events"]) >= 1

    # Pick the last event
    ev = payload["llm_events"][-1]
    assert ev["ok"] is True
    assert ev["metadata"]["model"] == "openai:o3"

    # Usage rollup should reflect our fake numbers
    roll = ev["metrics"]["usage_rollup"]
    assert roll["input_tokens"] == 4
    assert roll["output_tokens"] == 5
    assert roll["total_tokens"] == 9
    assert roll["prompt_tokens"] == 4
    assert roll["completion_tokens"] == 5
    assert roll["reasoning_tokens"] == 0
    assert roll["cached_tokens"] == 0

    # Costs block computed and totals correct:
    # input: 4 * 0.002 / 1000 = 0.000008
    # output: 5 * 0.008 / 1000 = 0.000040
    # total = 0.000048
    assert "costs" in payload
    total_usd = payload["costs"]["total_usd"]
    by_model = payload["costs"]["by_model_usd"]
    assert pytest.approx(total_usd, rel=1e-9, abs=1e-9) == 0.000048
    assert pytest.approx(by_model["openai:o3"], rel=1e-9, abs=1e-9) == 0.000048

    # Per-event cost details should be annotated as computed
    assert ev["metrics"]["cost_source"] == "computed"
    cd = ev["metrics"]["cost_details"]["components_usd"]
    assert pytest.approx(cd["input_cost"], rel=1e-9, abs=1e-9) == 0.000008
    assert pytest.approx(cd["output_cost"], rel=1e-9, abs=1e-9) == 0.000040
    assert pytest.approx(cd["total_cost"], rel=1e-9, abs=1e-9) == 0.000048


class BarrierModel(TinyCountingModel):
    barrier: Any

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.barrier.wait(timeout=10)
        return super()._generate(messages, stop, run_manager, **kwargs)


async def test_concurrent_agents_each_record_their_own_run(
    tmp_path: Path, monkeypatch, pricing_file: Path
):
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))
    barrier = threading.Barrier(2)
    first, second = (
        Agent(
            llm=BarrierModel(barrier=barrier),
            enable_metrics=True,
            workspace=tmp_path / name,
        )
        for name in ("first", "second")
    )

    await asyncio.gather(first.ainvoke("hi"), second.ainvoke("hi"))

    for agent in (first, second):
        files = list(Path(agent.telemetry.output_dir).glob("*.json"))
        assert len(files) == 1, f"{agent.telemetry.output_dir}: {files}"
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        assert len(payload["llm_events"]) == 1
        assert payload["costs"]["total_usd"] == pytest.approx(0.000048)


def test_interleaved_streams_leave_later_runs_top_level(
    tmp_path: Path, monkeypatch, pricing_file: Path
):
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))
    first, second, third = (
        Agent(
            llm=TinyCountingModel(),
            enable_metrics=True,
            workspace=tmp_path / name,
        )
        for name in ("first", "second", "third")
    )

    a, b = first.stream("hi"), second.stream("hi")
    next(a)
    next(b)
    a.close()
    b.close()
    third.invoke("hi")

    for agent in (first, second, third):
        files = list(Path(agent.telemetry.output_dir).glob("*.json"))
        assert len(files) == 1, f"{agent.telemetry.output_dir}: {files}"


def test_exhausted_stream_records_one_run(
    tmp_path: Path, monkeypatch, pricing_file: Path
):
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))
    agent = Agent(
        llm=TinyCountingModel(), enable_metrics=True, workspace=tmp_path
    )

    assert list(agent.stream("hi"))
    agent.invoke("hi")

    files = list(Path(agent.telemetry.output_dir).glob("*.json"))
    assert len(files) == 2, files
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        assert len(payload["llm_events"]) == 1


class StreamingParent(Agent):
    def __init__(self, *args, child, **kwargs):
        self.child = child
        super().__init__(*args, **kwargs)

    def _run_impl(self, state: SpecState):
        list(self.child.stream("sub task"))
        return super()._run_impl(state)


def test_nested_stream_folds_into_parent_run(
    tmp_path: Path, monkeypatch, pricing_file: Path
):
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))
    child = Agent(
        llm=TinyCountingModel(),
        enable_metrics=True,
        workspace=tmp_path / "child",
    )
    parent = StreamingParent(
        llm=TinyCountingModel(),
        child=child,
        enable_metrics=True,
        workspace=tmp_path / "parent",
    )

    parent.invoke("hi")

    assert not list(Path(child.telemetry.output_dir).glob("*.json"))
    assert len(list(Path(parent.telemetry.output_dir).glob("*.json"))) == 1


def test_metrics_toggle_off(tmpdir: Path, monkeypatch, pricing_file: Path):
    """
    When metrics=False, callbacks are disabled and render() prints nothing.
    No JSON should be saved to metrics_dir.
    """
    # Still set pricing, but it shouldn't be used
    monkeypatch.setenv("URSA_PRICING_JSON", str(pricing_file))

    agent = Agent(
        llm=TinyCountingModel(),
        enable_metrics=False,  # <-- disable metrics
        autosave_metrics=True,  # ignored when metrics disabled
        workspace=tmpdir,
    )

    _ = agent.invoke("hello")
    # No files should be created
    files = list(Path(agent.telemetry.output_dir).glob("*.json"))
    assert files == []


def test_base_agent_provisions_sqlite_store(tmpdir: Path):
    agent = Agent(llm=TinyCountingModel(), workspace=tmpdir)

    store = agent.storage
    store.put(("tests",), "key", {"value": "ok"})

    item = store.get(("tests",), "key")
    assert item is not None
    assert item.value["value"] == "ok"


def test_build_config_includes_default_event_logging_handler(tmpdir: Path):
    agent = Agent(
        llm=TinyCountingModel(),
        workspace=tmpdir,
        enable_metrics=False,
    )

    config = agent.build_config()

    assert config["callbacks"] == [DEFAULT_EVENT_LOGGING_HANDLER]


def test_build_config_dedupes_default_callbacks(tmpdir: Path):
    agent = Agent(
        llm=TinyCountingModel(),
        workspace=tmpdir,
        enable_metrics=True,
    )
    custom_handler = RecordingAsyncHandler()

    config = agent.build_config(
        callbacks=[
            agent.telemetry.callbacks[0],
            DEFAULT_EVENT_LOGGING_HANDLER,
            custom_handler,
        ]
    )

    callbacks = config["callbacks"]
    assert callbacks[:4] == [
        *agent.telemetry.callbacks,
        DEFAULT_EVENT_LOGGING_HANDLER,
    ]
    assert callbacks[-1] is custom_handler
    assert (
        sum(callback is DEFAULT_EVENT_LOGGING_HANDLER for callback in callbacks)
        == 1
    )
    assert (
        sum(callback is agent.telemetry.callbacks[0] for callback in callbacks)
        == 1
    )


class AsyncOnlyFlagAgent(Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        async def async_tool() -> str:
            return "ok"

        self.tools = [SimpleNamespace(func=None, coroutine=async_tool)]


def _use_temp_agent_groups(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("ursa.security.URSA_CACHE_DIR", tmp_path / "groups")


def test_agent_with_tools_seeds_safe_codes_in_sync_store(tmp_path: Path):
    agent = ToolAgent(
        llm=TinyCountingModel(),
        workspace=tmp_path,
        safe_codes=["python", "julia"],
        enable_metrics=False,
    )

    try:
        safe_codes = [
            item.key
            for item in agent.storage.search(
                ("workspace", "safe_codes"), limit=1000
            )
        ]
    finally:
        agent.close()

    assert set(safe_codes) == {"python", "julia"}


@pytest.mark.asyncio
async def test_agent_with_tools_seeds_safe_codes_in_async_store(tmp_path: Path):
    agent = ToolAgent(
        llm=TinyCountingModel(),
        workspace=tmp_path,
        safe_codes=["python", "julia"],
        enable_metrics=False,
    )

    try:
        store = await agent._aget_async_storage()
        safe_codes = [
            item.key
            for item in await store.asearch(
                ("workspace", "safe_codes"), limit=1000
            )
        ]
    finally:
        await agent.aclose()
        agent.close()

    assert set(safe_codes) == {"python", "julia"}


@pytest.mark.asyncio
async def test_persistent_agent_ainvoke_uses_async_sqlite_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    agent = Agent(
        llm=TinyCountingModel(),
        agent_name="persistent_async_agent",
        enable_metrics=False,
    )

    try:
        result = await agent.ainvoke("hello persistent async")
    finally:
        await agent.aclose()
        agent.close()

    assert result["messages"][-1].text == "done"
    assert (agent.den / "db" / "checkpointer.db").is_file()
    assert (agent.den / "graph_store.sqlite").is_file()


@pytest.mark.asyncio
async def test_aclose_releases_and_joins_async_sqlite_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """``aclose`` releases async SQLite resources and joins worker threads.

    ``aiosqlite.Connection`` is a non-daemon ``threading.Thread``. ``close()``
    finalizes queued queries and signals the worker to stop, but does not join
    the thread. ``aclose`` explicitly joins after closing (mirroring the HITL
    runtime's own teardown) so shutdown is deterministic and leaves no live
    aiosqlite worker threads, and it resets the cached async resources so a
    subsequent invoke rebuilds them and ``aclose`` is safely idempotent.
    """
    import threading

    import aiosqlite

    _use_temp_agent_groups(monkeypatch, tmp_path)
    agent = Agent(
        llm=TinyCountingModel(),
        agent_name="aclose_join_agent",
        enable_metrics=False,
    )

    baseline = {
        t for t in threading.enumerate() if isinstance(t, aiosqlite.Connection)
    }

    # Provision the async SQLite-backed resources directly so we can assert on
    # them before/after aclose (ainvoke would otherwise close them itself).
    storage = await agent._aget_async_storage()
    checkpointer = await agent._aget_async_checkpointer()
    storage_conn = storage.conn
    checkpointer_conn = checkpointer.conn
    store_worker = storage._task
    assert store_worker is not None and not store_worker.done()

    live_during = {
        t for t in threading.enumerate() if isinstance(t, aiosqlite.Connection)
    } - baseline
    assert live_during, (
        "expected async resources to open aiosqlite connection threads"
    )

    await agent.aclose()

    # Cached async resources are released so the next invoke rebuilds them.
    assert agent._async_storage is None
    assert agent._async_checkpointer is None
    assert store_worker.done() and store_worker.cancelled()
    # Threads were joined (not merely closed), so none remain alive.
    assert not storage_conn.is_alive()
    assert not checkpointer_conn.is_alive()

    # aclose is idempotent: a second call with nothing to close is a no-op.
    await agent.aclose()

    agent.close()


@pytest.mark.asyncio
async def test_named_agent_restores_state_in_a_new_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    first = BasicChatAgent(
        llm=TinyCountingModel(),
        agent_name="resumed-agent",
        thread_id="resumed-thread",
        enable_metrics=False,
    )
    try:
        await first.ainvoke(first.format_query("first turn"))
    finally:
        await first.aclose()
        first.close()

    resumed = BasicChatAgent(
        llm=TinyCountingModel(),
        agent_name="resumed-agent",
        thread_id="resumed-thread",
        enable_metrics=False,
    )
    try:
        result = await resumed.ainvoke(resumed.format_query("second turn"))
    finally:
        await resumed.aclose()
        resumed.close()

    human_messages = [
        message.content
        for message in result["messages"]
        if isinstance(message, HumanMessage)
    ]
    assert human_messages == ["first turn", "second turn"]


@pytest.mark.asyncio
async def test_persistent_agent_supports_sync_and_async_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    agent = Agent(
        llm=TinyCountingModel(),
        agent_name="persistent_sync_async_agent",
        enable_metrics=False,
    )

    try:
        sync_result = agent.invoke("hello sync")
        async_result = await agent.ainvoke("hello async")
    finally:
        await agent.aclose()
        agent.close()

    assert sync_result["messages"][-1].text == "done"
    assert async_result["messages"][-1].text == "done"


def test_persistent_async_only_agent_sync_invoke_uses_async_sqlite_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    agent = AsyncOnlyFlagAgent(
        llm=TinyCountingModel(),
        agent_name="persistent_async_only_agent",
        enable_metrics=False,
    )

    try:
        result = agent.invoke("hello async-only")
    finally:
        asyncio.run(agent.aclose())
        agent.close()

    assert result["messages"][-1].text == "done"


def test_persistent_agent_prunes_after_sync_terminal_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    calls: list[str] = []

    def record_prune(_saver, thread_id):
        calls.append(thread_id)
        return CheckpointPruneResult(pruned=False)

    monkeypatch.setattr(
        "ursa.agents.base.prune_sqlite_checkpoints", record_prune
    )
    agent = Agent(
        llm=TinyCountingModel(),
        agent_name="persistent_sync_retention_agent",
        enable_metrics=False,
    )

    try:
        agent.invoke(
            "terminal sync run",
            config={"configurable": {"thread_id": "custom-thread"}},
        )
    finally:
        agent.close()

    assert calls == ["custom-thread"]


@pytest.mark.asyncio
async def test_persistent_agent_prunes_after_async_terminal_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _use_temp_agent_groups(monkeypatch, tmp_path)
    calls: list[str] = []

    async def record_prune(_saver, thread_id):
        calls.append(thread_id)
        return CheckpointPruneResult(pruned=False)

    monkeypatch.setattr(
        "ursa.agents.base.aprune_sqlite_checkpoints", record_prune
    )
    agent = Agent(
        llm=TinyCountingModel(),
        agent_name="persistent_async_retention_agent",
        enable_metrics=False,
    )

    try:
        await agent.ainvoke("terminal async run")
    finally:
        await agent.aclose()
        agent.close()

    assert calls == [agent.thread_id]


def test_user_supplied_checkpointer_is_not_automatically_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[str] = []

    def record_prune(_saver, thread_id):
        calls.append(thread_id)
        return CheckpointPruneResult(pruned=False)

    monkeypatch.setattr(
        "ursa.agents.base.prune_sqlite_checkpoints", record_prune
    )
    checkpointer = Checkpointer.from_workspace(tmp_path / "provided")
    agent = Agent(
        llm=TinyCountingModel(),
        checkpointer=checkpointer,
        # Without a workspace the agent's store landed in the current
        # directory as graph_store.sqlite.
        workspace=tmp_path / "workspace",
        enable_metrics=False,
    )

    try:
        agent.invoke("terminal provided-checkpointer run")
    finally:
        agent.close()

    assert calls == []


@pytest.mark.asyncio
async def test_ainvoke_merges_callback_config(tmpdir: Path):
    agent = EventAgent(
        llm=TinyCountingModel(),
        workspace=tmpdir,
        enable_metrics=False,
    )
    handler = RecordingAsyncHandler()

    result = await agent.ainvoke(
        "hello",
        config={"callbacks": [handler]},
    )

    assert result["messages"][-1].text == "done"
    assert handler.events == [
        (
            "ursa_agent_progress",
            {
                "agent": "EventAgent",
                "stage": "generate",
                "message": "Drafting plan",
                "monotonic_timestamp_ns": FIXED_MONOTONIC_TIMESTAMP_NS,
            },
        )
    ]


@pytest.mark.asyncio
async def test_ainvoke_logs_progress_event_by_default(
    tmpdir: Path,
    caplog: pytest.LogCaptureFixture,
):
    agent = EventAgent(
        llm=TinyCountingModel(),
        workspace=tmpdir,
        enable_metrics=False,
    )

    with caplog.at_level(logging.INFO, logger="ursa.util.events"):
        result = await agent.ainvoke("hello")

    assert result["messages"][-1].text == "done"
    assert caplog.messages == [
        'event="ursa_agent_progress" agent="EventAgent" '
        'stage="generate" message="Drafting plan" '
        'data={"monotonic_timestamp_ns": 123456789}'
    ]


async def test_chat_interface(tmpdir: Path):
    agent = Agent(
        llm=TinyCountingModel(),
        enable_metrics=False,  # <-- disable metrics
        autosave_metrics=True,  # ignored when metrics disabled
        workspace=tmpdir,
    )

    # Convert a string to a query
    state = agent.format_query("Hello")
    assert "messages" in state

    state = await agent.ainvoke(state)
    result = agent.format_result(state)
    assert isinstance(result, str)

    # Repeat to check state option
    state = agent.format_query("Who are you?", state=state)
    assert "messages" in state
    state = await agent.ainvoke(state)
    result = agent.format_result(state)
    assert isinstance(result, str)


def test_runtime_injection_preserved_for_nodes(tmp_path: Path):
    captured: dict[str, Runtime[AgentContext]] = {}

    class RuntimeAwareAgent(BaseAgent[SpecState]):
        def __init__(self, **kwargs):
            super().__init__(llm=TinyCountingModel(), **kwargs)

        def _runtime_node(
            self, state: SpecState, runtime: Runtime[AgentContext]
        ) -> SpecState:
            captured["runtime"] = runtime
            assert isinstance(runtime.context, AgentContext)
            assert runtime.store is not None
            return state

        def _build_graph(self) -> None:
            self.add_node(self._runtime_node, "runtime_node")
            self.graph.set_entry_point("runtime_node")
            self.graph.set_finish_point("runtime_node")

    agent = RuntimeAwareAgent(workspace=tmp_path)
    agent.invoke("ensure runtime exists")

    runtime = captured.get("runtime")
    assert runtime is not None
    assert isinstance(runtime, Runtime)
    assert runtime.context.workspace == Path(tmp_path)


def test_default_thread_id_is_unique_per_agent(tmp_path):
    """Two agents built without a thread_id must not share a checkpoint thread.

    The constructor docstring promises a generated identifier. A constant one
    puts every library-built agent on the same thread of whatever checkpoint
    store it is given, so two agents sharing a store share a conversation
    (issue #332).
    """
    first = BasicChatAgent(llm=TinyCountingModel(), workspace=tmp_path / "w1")
    second = BasicChatAgent(llm=TinyCountingModel(), workspace=tmp_path / "w2")

    assert first.thread_id != second.thread_id


def test_explicit_thread_id_is_respected(tmp_path):
    """Passing a thread_id still pins it, which is how the CLI shares a thread."""
    agent = BasicChatAgent(
        llm=TinyCountingModel(), workspace=tmp_path / "w", thread_id="ursa"
    )

    assert agent.thread_id == "ursa"
