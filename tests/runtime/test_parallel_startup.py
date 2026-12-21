from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from tests.runtime.fixtures import runtime_request
from ursa.messaging import SubagentLimitError


@pytest.fixture
async def runtime(runtime_factory):
    runtime, _ = runtime_factory(subagents={"max_agents": 2})
    await runtime._ensure_registered("chat")
    runtime._active_root_id = runtime.agents["chat"].runtime_id
    return runtime


async def test_starts_overlap_without_blocking_messages_or_exceeding_limits(
    runtime, monkeypatch
):
    root = runtime.agents["chat"].runtime_id
    both_started = asyncio.Event()
    release = {name: asyncio.Event() for name in ("first", "second")}
    starting = set()
    delivered = []

    async def start(agent_id):
        name = runtime._runtime_paths[agent_id].rsplit("/", 1)[-1]
        starting.add(name)
        if len(starting) == 2:
            both_started.set()
        await release[name].wait()

    async def invoke(agent_id, message, **_kwargs):
        delivered.append((agent_id, message))
        return "ok"

    monkeypatch.setattr(runtime._manager, "start_agent", start)
    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    spawns = [
        asyncio.create_task(
            runtime_request(runtime, root, "spawn", name=name, message=name)
        )
        for name in release
    ]
    try:
        # A serialized implementation cannot reach this barrier.
        await asyncio.wait_for(both_started.wait(), 1)
        assert {
            item.path: item.state for item in runtime.hierarchy_status()
        } == {
            "root": "Ready",
            "root/first": "Starting",
            "root/second": "Starting",
        }
        with pytest.raises(ValueError, match="already exists"):
            await runtime._spawn_runtime_subagent(root, "first")
        with pytest.raises(SubagentLimitError, match="limit reached"):
            await runtime._spawn_runtime_subagent(root, "third")
        assert "did not finish" in await runtime._wait_for_runtime_agent(
            root, "first", 0
        )

        release["first"].set()
        result = await asyncio.wait_for(spawns[0], 1)
        assert result["response"] == "Message queued for root/first."
        assert not spawns[1].done()
        await asyncio.gather(*runtime._background_agent_tasks)
        assert delivered == [
            (runtime._hierarchies[root]["root/first"], "first")
        ]

        release["second"].set()
        await asyncio.wait_for(spawns[1], 1)
    finally:
        for event in release.values():
            event.set()
        await asyncio.gather(*spawns, return_exceptions=True)


async def test_broadcast_during_startup_follows_initial_assignment(
    runtime, monkeypatch
):
    root = runtime.agents["chat"].runtime_id
    starting = asyncio.Event()
    ready = asyncio.Event()
    other_received = asyncio.Event()
    delivered = []

    async def start(agent_id):
        if runtime._runtime_paths[agent_id] == "root/new":
            starting.set()
            await ready.wait()

    async def invoke(agent_id, message, *, config, **_kwargs):
        path = runtime._runtime_paths[agent_id]
        delivered.append((path, message, config["ursa_additional_messages"]))
        if path == "root/other":
            other_received.set()
        return "ok"

    monkeypatch.setattr(runtime._manager, "start_agent", start)
    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    await runtime._spawn_runtime_subagent(root, "other")
    spawn = asyncio.create_task(
        runtime_request(
            runtime, root, "spawn", name="new", message="assignment"
        )
    )
    try:
        await asyncio.wait_for(starting.wait(), 1)
        await runtime_request(
            runtime, root, "invoke", target="@everyone", message="broadcast"
        )
        await asyncio.wait_for(other_received.wait(), 1)
        assert delivered == [("root/other", "broadcast", [])]
    finally:
        ready.set()
        await asyncio.wait_for(spawn, 1)
    while runtime._background_agent_tasks:
        await asyncio.gather(*runtime._background_agent_tasks)
    assert delivered[1:] == [
        ("root/new", "assignment", []),
        ("root/new", "broadcast", []),
    ]


async def test_failed_start_releases_name_and_capacity(runtime, monkeypatch):
    root = runtime.agents["chat"].runtime_id
    fail = True

    async def start(_agent_id):
        if fail:
            raise RuntimeError("startup failed")

    monkeypatch.setattr(runtime._manager, "start_agent", start)
    with pytest.raises(RuntimeError, match="startup failed"):
        await runtime._spawn_runtime_subagent(root, "worker")
    assert runtime._hierarchies[root] == {"root": root}
    assert not runtime._dynamic_runtime_ids
    assert not runtime._subagent_start_tasks
    assert set(runtime._manager._agents) == {root}
    fail = False
    agent_id, path = await runtime._spawn_runtime_subagent(root, "worker")
    assert path == "root/worker"
    assert runtime._hierarchies[root][path] == agent_id


@pytest.mark.parametrize(
    ("operation", "error", "reason"),
    [
        ("fail", RuntimeError, "startup failed"),
        ("stop", ValueError, "stopped during startup"),
        ("close", ValueError, "stopped during startup"),
    ],
)
async def test_aborted_startup_settles_buffered_messages(
    runtime, monkeypatch, operation, error, reason
):
    root = runtime.agents["chat"].runtime_id
    starting = asyncio.Event()
    fail = asyncio.Event()

    async def start(_agent_id):
        starting.set()
        await fail.wait()
        raise RuntimeError("startup failed")

    invoke = AsyncMock()
    monkeypatch.setattr(runtime._manager, "start_agent", start)
    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    spawn = asyncio.create_task(
        runtime_request(
            runtime, root, "spawn", name="worker", message="assignment"
        )
    )
    await asyncio.wait_for(starting.wait(), 1)
    follow_up = asyncio.create_task(
        runtime.run_active_agent("root/worker", "follow up")
    )
    await asyncio.sleep(0)
    assert runtime.hierarchy_status()[-1].pending_messages == 2
    if operation == "fail":
        fail.set()
    elif operation == "stop":
        result = await asyncio.wait_for(
            runtime._stop_runtime_subagent(root, "worker"), 1
        )
        assert result == "Stopped agent root/worker and its subagents."
        with pytest.raises(
            (ValueError, KeyError), match="is stopping|Unknown agent path"
        ):
            runtime._validate_message_target(root, "worker")
    else:
        await asyncio.wait_for(runtime.aclose(), 1)
    with pytest.raises(error, match=reason):
        await asyncio.wait_for(spawn, 1)
    with pytest.raises(RuntimeError, match="root/worker"):
        await asyncio.wait_for(follow_up, 1)
    await asyncio.gather(*runtime._background_teardown_tasks)
    invoke.assert_not_awaited()
    assert not runtime._buffered_agent_messages
    assert not runtime._working_counts
    assert not runtime._background_agent_tasks
    assert not runtime._subagent_start_tasks
    assert not runtime._dynamic_runtime_ids
    if operation != "close":
        assert runtime._hierarchies[root] == {"root": root}
        assert set(runtime._manager._agents) == {root}
    else:
        assert not runtime._manager._agents


async def test_cancel_before_startup_task_runs_releases_reservation(
    runtime, monkeypatch
):
    root = runtime.agents["chat"].runtime_id
    create_task = asyncio.create_task

    def cancelled_start(coro, *, name=None, **kwargs):
        task = create_task(coro, name=name, **kwargs)
        if name and name.startswith("ursa-start-agent-"):
            task.cancel()
        return task

    monkeypatch.setattr(asyncio, "create_task", cancelled_start)
    with pytest.raises(ValueError, match="stopped during startup"):
        await runtime_request(
            runtime, root, "spawn", name="worker", message="assignment"
        )
    assert runtime._hierarchies[root] == {"root": root}
    assert not runtime._subagent_start_tasks
    assert not runtime._buffered_agent_messages
    assert set(runtime._manager._agents) == {root}


async def test_reusing_address_creates_a_new_thread(runtime, monkeypatch):
    root = runtime.agents["chat"].runtime_id

    async def start(_agent_id):
        pass

    monkeypatch.setattr(runtime._manager, "start_agent", start)
    original, path = await runtime._spawn_runtime_subagent(root, "worker")
    await runtime._stop_runtime_subagent(root, path)
    await asyncio.gather(*runtime._background_teardown_tasks)
    replacement, same_path = await runtime._spawn_runtime_subagent(
        root, "worker"
    )
    assert path == same_path
    assert original != replacement
    assert original not in runtime._agent_configs
    assert runtime._resolve_path(root, path) == (replacement, path)
    assert (
        runtime._manager._entry(replacement)
        .spec.config["ursa_config"]
        .thread_id
        == replacement
    )
