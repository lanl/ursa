"""Follow-ups must settle against the root launch they were queued for."""

import asyncio
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
async def launch(runtime_factory, monkeypatch):
    runtime, manager = runtime_factory()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def start_agent(runtime_id):
        entered.set()
        await release.wait()

    async def wait_for_launch():
        async with asyncio.timeout(3):
            return await runtime.wait_for_active_agent()

    monkeypatch.setattr(manager, "start_agent", start_agent)
    monkeypatch.setattr(manager, "invoke", AsyncMock(return_value="ok"))
    root = asyncio.create_task(runtime.run_agent("chat", "start"))
    await asyncio.wait_for(entered.wait(), 3)
    followup = asyncio.create_task(wait_for_launch())
    try:
        await asyncio.sleep(0)
        assert not followup.done()
        yield runtime, root, followup, release
    finally:
        root.cancel()
        followup.cancel()
        await asyncio.gather(root, followup, return_exceptions=True)


async def test_startup_failure_reaches_followup_before_retry(
    launch, monkeypatch
):
    runtime, root, followup, release = launch
    monkeypatch.setattr(
        runtime,
        "_capture_mcp_tool_specs",
        AsyncMock(side_effect=[ValueError("discovery failed"), None]),
    )
    release.set()
    with pytest.raises(ValueError, match="discovery failed"):
        await root
    with pytest.raises(ValueError, match="discovery failed"):
        await followup
    assert runtime.active_agent_path is None
    assert await runtime.run_agent("chat", "retry") == "ok"
    assert await runtime.wait_for_active_agent() == "root"


@pytest.mark.parametrize("shutdown", [False, True])
async def test_cancelled_startup_releases_followup(launch, shutdown):
    runtime, root, followup, _ = launch
    if shutdown:
        other = asyncio.create_task(runtime.run_agent("execute", "second"))
        await asyncio.sleep(0)
        await asyncio.wait_for(runtime.aclose(), 3)
        with pytest.raises(asyncio.CancelledError):
            await other
    else:
        root.cancel()
    with pytest.raises(asyncio.CancelledError):
        await root
    with pytest.raises(RuntimeError, match="startup was cancelled"):
        await followup


async def test_cancelling_followup_does_not_abort_launch(launch):
    runtime, root, followup, release = launch
    followup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await followup
    release.set()
    assert await runtime.wait_for_active_agent() == "root"
    assert await root == "ok"


async def test_followup_cannot_cross_over_to_another_launch(launch):
    runtime, root, followup, release = launch
    other = asyncio.create_task(runtime.run_agent("execute", "second"))
    await asyncio.sleep(0)
    release.set()
    assert await asyncio.gather(root, other) == ["ok", "ok"]
    with pytest.raises(RuntimeError, match="superseded"):
        await followup
    assert await runtime.wait_for_active_agent() == "root"
