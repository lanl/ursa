import asyncio
import os
import sys
import threading

import pytest

from ursa.tools.terminal import manager as registry
from ursa.tools.terminal import term_manager as manager


@pytest.fixture(autouse=True)
async def cleanup(monkeypatch):
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    yield
    await manager.close_all()


def test_backend_selection_and_errors(monkeypatch):
    assert not manager.supports_screen()
    assert "forced" in manager.backend_status()
    monkeypatch.setenv("URSA_TERM_BACKEND", "auto")
    monkeypatch.setitem(sys.modules, "ursa.tools.terminal.ghostty", None)
    assert not manager.supports_screen()
    monkeypatch.setenv("URSA_TERM_BACKEND", "ghostty")
    with pytest.raises(RuntimeError, match="Ghostty"):
        manager.supports_screen()
    monkeypatch.setenv("URSA_TERM_BACKEND", "invalid")
    with pytest.raises(ValueError, match="URSA_TERM_BACKEND"):
        manager.supports_screen()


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


async def test_shutdown_logs_failed_session_and_closes_others(
    tmp_path, monkeypatch, caplog
):
    first = await manager.create("python -i", cwd=tmp_path)
    second = await manager.create("python -i", cwd=tmp_path)

    async def fail_close():
        raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(first, "close", fail_close)
        await manager.close_all()

    assert first.term_id in caplog.text
    assert manager.ids() == (first.term_id,)
    assert second.completion.done()
    await manager.close_all()
    assert not manager.ids()


async def test_cancelled_creation_reclaims_session(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    start = registry.ProcessTerm.start

    async def slow_start(self, command, cwd):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.005)
        await start(self, command, cwd)

    monkeypatch.setattr(registry.ProcessTerm, "start", slow_start)
    creation = asyncio.create_task(manager.create("python -i", cwd=tmp_path))
    assert await asyncio.to_thread(entered.wait, 5)
    creation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await creation
    release.set()
    # The lifecycle lock places this creation after the abandoned launch.
    second = await manager.create("python -i", cwd=tmp_path)
    async with asyncio.timeout(3):
        while manager.ids() != (second.term_id,):
            await asyncio.sleep(0.01)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
@pytest.mark.parametrize("backend", ["process", "ghostty"])
async def test_close_releases_process_group(backend, tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setenv("URSA_TERM_BACKEND", backend)
    if backend == "ghostty":
        try:
            manager.supports_screen()
        except RuntimeError:
            pytest.skip("pyghostty unavailable")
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
@pytest.mark.parametrize("backend", ["process", "ghostty"])
async def test_completed_shell_cleans_its_background_group(
    backend, tmp_path, monkeypatch
):
    monkeypatch.setenv("URSA_TERM_BACKEND", backend)
    if backend == "ghostty":
        try:
            manager.supports_screen()
        except RuntimeError:
            pytest.skip("pyghostty unavailable")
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
