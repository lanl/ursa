"""Ctrl+C follows the displayed agent, including background deliveries."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tests.runtime.fixtures import runtime_request, set_hierarchy
from ursa.cli.tui.widgets import PromptArea


@pytest.fixture
def hierarchy(app, monkeypatch):
    runtime = app.runtime
    set_hierarchy(
        runtime,
        {"lead": "root", "worker": "root/reviewer", "other": "root/peer"},
    )
    runtime._active_root_id = "lead"
    kill = AsyncMock()
    monkeypatch.setattr(runtime._manager, "kill_agent", kill)
    return runtime, kill


async def test_ctrl_c_during_root_startup_also_releases_followups(
    app, monkeypatch
):
    runtime = app.runtime
    starting = asyncio.Event()
    kill = AsyncMock()

    async def start(_thread_id):
        starting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(runtime._manager, "start_agent", start)
    monkeypatch.setattr(runtime._manager, "kill_agent", kill)
    async with app.run_test() as pilot, asyncio.timeout(5):
        await app.submit_prompt(PromptArea.Submitted("#execute begin"))
        await starting.wait()
        await app.submit_prompt(PromptArea.Submitted("follow up"))
        await pilot.press("ctrl+c")
        await app.workers.wait_for_complete()
        kill.assert_awaited_once_with(
            runtime.agents["execute"].runtime_id, force=True
        )
        assert app._active_agent_runs == 0
        assert runtime.active_agent_path is None


@pytest.mark.parametrize(
    "path, target", [("root", "lead"), ("root/reviewer", "worker")]
)
async def test_ctrl_c_stops_the_selected_followup(
    app, hierarchy, monkeypatch, path, target
):
    runtime, kill = hierarchy
    started = asyncio.Event()

    async def invoke(thread_id, *_args, **_kwargs):
        assert thread_id == target
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    async with app.run_test() as pilot, asyncio.timeout(5):
        app._set_active_agent(path)
        await app.submit_prompt(PromptArea.Submitted("follow up"))
        await started.wait()
        await app.submit_prompt(PromptArea.Submitted("queued behind it"))
        await pilot.pause()
        assert app._active_agent_runs == 2
        await pilot.press("ctrl+c")
        await app.workers.wait_for_complete()
        kill.assert_awaited_once_with(target, force=True)
        assert app._active_agent_runs == 0
        assert app._active_agent_path == path
        assert runtime.active_agent_thread_id(path) == target
        assert not runtime._buffered_agent_messages
        assert not runtime._working_counts


async def test_ctrl_c_stops_only_displayed_background_agent(
    app, hierarchy, monkeypatch
):
    runtime, kill = hierarchy
    release = asyncio.Event()
    started = set()
    both_started = asyncio.Event()

    async def invoke(thread_id, *_args, **_kwargs):
        started.add(thread_id)
        if len(started) == 2:
            both_started.set()
        await release.wait()
        return "ok"

    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    async with app.run_test() as pilot, asyncio.timeout(5):
        await runtime_request(
            runtime, "lead", "invoke", target="@everyone", message="review"
        )
        await both_started.wait()
        assert not app._active_agent_runs
        app._set_active_agent("root/reviewer")
        await pilot.press("ctrl+c")
        await app.workers.wait_for_complete()
        kill.assert_awaited_once_with("worker", force=True)
        assert runtime._working_counts == {"other": 1}
        release.set()
        await asyncio.gather(*runtime._background_agent_tasks)


async def test_ctrl_c_captures_the_selection_before_the_worker_runs(
    app, hierarchy
):
    runtime, kill = hierarchy
    async with app.run_test():
        app._set_active_agent("root/reviewer")
        app.action_cancel_agent()
        runtime._hierarchies["lead"]["root/reviewer"] = "replacement"
        app._set_active_agent("root/peer")
        await app.workers.wait_for_complete()
        kill.assert_awaited_once_with("worker", force=True)
        assert app._active_agent_path == "root/peer"
