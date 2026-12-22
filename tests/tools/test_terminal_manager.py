import asyncio
import os
import sys
import threading
from types import SimpleNamespace

import pytest

from ursa.tools.terminal import manager as registry
from ursa.tools.terminal import term_manager as manager
from ursa.tools.terminal.base import _limit


@pytest.fixture(autouse=True)
async def cleanup(monkeypatch, terminal_sandbox):
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    yield
    await manager.close_all()


async def test_windows_mxc_has_no_terminal_backend(monkeypatch, tmp_path):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setenv("URSA_SBX", "1")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "none")
    assert "Unavailable" in manager.backend_status()
    with pytest.raises(RuntimeError, match="Windows MXC"):
        await manager.create("echo hello", cwd=tmp_path)
    assert not manager.ids()


def test_backend_selection_and_errors(monkeypatch):
    assert not manager.supports_screen()
    assert "forced" in manager.backend_status()
    monkeypatch.setenv("URSA_TERM_BACKEND", "auto")
    monkeypatch.setitem(sys.modules, "ursa.tools.terminal.ghostty", None)
    assert not manager.supports_screen()
    assert manager.backend_status() == "Process"
    monkeypatch.setenv("URSA_TERM_BACKEND", "ghostty")
    assert "Unavailable" in manager.backend_status()
    with pytest.raises(RuntimeError, match="Ghostty"):
        manager.supports_screen()
    monkeypatch.setenv("URSA_TERM_BACKEND", "invalid")
    with pytest.raises(ValueError, match="URSA_TERM_BACKEND"):
        manager.supports_screen()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_terminal_limits_reject_invalid_settings(monkeypatch, value):
    monkeypatch.setenv("URSA_TERM_TIMEOUT", value)
    with pytest.raises(ValueError, match="URSA_TERM_TIMEOUT"):
        _limit("URSA_TERM_TIMEOUT", 10.0)


def test_sync_calls_cannot_block_the_owner_loop():
    async def nested_call():
        manager.run_sync(manager.close_all())

    with pytest.raises(RuntimeError, match="owner loop"):
        manager.run_sync(nested_call())


def test_exit_cleanup_is_lazy_and_reaps_running_sessions(tmp_path):
    unused = registry.TermManager()
    asyncio.run(unused.close_all())
    unused._at_exit()
    assert unused._loop is None
    session = manager.run_sync(manager.create("python", cwd=tmp_path))
    manager._at_exit()
    assert session.completion.done()
    assert not manager.ids()


def test_sessions_survive_multiple_caller_event_loops(tmp_path):
    s = asyncio.run(manager.create("python -i", cwd=tmp_path))
    asyncio.run(manager.send_bytes(s.term_id, b"exit(3)\n"))
    assert asyncio.run(manager.wait(s.term_id)) == 3
    asyncio.run(manager.remove(s.term_id))
    assert not manager.ids()


async def test_registry_cap_close_and_unknown_id(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "TERM_MAX_SESSIONS", 2)
    creations = await asyncio.gather(
        *(manager.create("python -i", cwd=tmp_path) for _ in range(3)),
        return_exceptions=True,
    )
    assert sum(isinstance(s, RuntimeError) for s in creations) == 1
    assert len(manager.ids()) == 2
    first = manager.ids()[0]
    await manager.remove(first)
    with pytest.raises(KeyError):
        await manager.read(first)
    await manager.create("python -i", cwd=tmp_path)
    await manager.close_all()
    assert not manager.ids()


async def test_collision_and_late_cleanup_cannot_replace_another_session(
    tmp_path, monkeypatch
):
    ids = iter(["aaaaaaaa", "aaaaaaaa", "bbbbbbbb", "aaaaaaaa"])
    monkeypatch.setattr(
        registry, "secrets", SimpleNamespace(token_hex=lambda size: next(ids))
    )
    first = await manager.create("python", cwd=tmp_path)
    second = await manager.create("python", cwd=tmp_path)
    assert second.term_id != first.term_id
    await manager.remove(first.term_id)
    replacement = await manager.create("python", cwd=tmp_path)
    assert replacement.term_id == first.term_id
    manager.run_sync(manager._remove(first.term_id, expected=first))
    assert manager.ids() == (second.term_id, replacement.term_id)


async def test_shutdown_logs_failed_session_and_closes_others(
    tmp_path, monkeypatch, caplog
):
    first = await manager.create("python -i", cwd=tmp_path)
    second = await manager.create("python -i", cwd=tmp_path)

    async def fail_close():
        first.closed = True
        raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(first, "close", fail_close)
        await manager.close_all()

    assert first.term_id in caplog.text
    assert manager.ids() == (first.term_id,)
    with pytest.raises(KeyError):
        await manager.read(first.term_id)
    assert second.completion.done()
    await manager.close_all()
    assert not manager.ids()


@pytest.mark.parametrize("startup_fails", [False, True])
async def test_cancelled_creation_reclaims_session(
    tmp_path, monkeypatch, startup_fails
):
    entered = threading.Event()
    release = threading.Event()
    start = registry.ProcessTerm.start

    async def slow_start(self, command, cwd):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.005)
        if startup_fails:
            raise OSError("launch failed")
        await start(self, command, cwd)

    monkeypatch.setattr(registry.ProcessTerm, "start", slow_start)
    creation = asyncio.create_task(manager.create("python -i", cwd=tmp_path))
    assert await asyncio.to_thread(entered.wait, 5)
    creation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await creation
    monkeypatch.setattr(registry.ProcessTerm, "start", start)
    release.set()
    # The lifecycle lock places this creation after the abandoned launch.
    second = await manager.create("python -i", cwd=tmp_path)
    async with asyncio.timeout(3):
        while manager.ids() != (second.term_id,):
            await asyncio.sleep(0.01)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
async def test_close_releases_process_group(terminal_backend, tmp_path):
    import fcntl

    # A file lock observes the workload even in a private PID namespace.
    (tmp_path / "hold.py").write_text(
        "import fcntl, time\n"
        "with open('lock', 'w') as lock:\n"
        "    fcntl.flock(lock, fcntl.LOCK_EX)\n"
        "    print('LOCKED', flush=True)\n"
        "    time.sleep(600)\n"
    )
    term = await manager.create("python hold.py", cwd=tmp_path)
    ready = await manager.read(term.term_id, until="LOCKED", timeout=3)
    assert ready["reason"] == "matched"
    with (tmp_path / "lock").open() as lock:
        with pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        await manager.remove(term.term_id)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
async def test_completed_shell_cleans_its_background_group(
    terminal_backend, tmp_path
):
    child = tmp_path / "orphan"
    cmd = "(trap '' HUP TERM; sleep .5; touch orphan) </dev/null >/dev/null 2>&1 & exit 7"
    session = await manager.create(cmd, cwd=tmp_path)
    assert await manager.wait(session.term_id) == 7
    await manager.remove(session.term_id)
    await asyncio.sleep(0.65)
    assert not child.exists()


async def test_shutdown_rejects_new_session_and_survives_caller_cancellation(
    monkeypatch,
    tmp_path,
):
    started, finish = threading.Event(), threading.Event()
    original_close = registry.ProcessTerm.close

    async def slow_close(self):
        started.set()
        while not finish.is_set():
            await asyncio.sleep(0.01)
        await original_close(self)

    await manager.create("python -i", cwd=tmp_path)
    monkeypatch.setattr(registry.ProcessTerm, "close", slow_close)
    cleanup_task = asyncio.create_task(manager.close_all())
    try:
        assert await asyncio.to_thread(started.wait, 3)
        with pytest.raises(RuntimeError, match="closing"):
            await manager.create("python -i", cwd=tmp_path)
        cleanup_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cleanup_task
    finally:
        finish.set()
        await manager.close_all()
    assert not manager.ids()
