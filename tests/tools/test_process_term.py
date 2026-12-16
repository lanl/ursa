"""Portable pipe input, bounded output and detection of unsupported operations."""

import asyncio
import os
import signal
from unittest.mock import Mock

import pytest

from ursa.tools.terminal import process
from ursa.tools.terminal import term_manager as manager


@pytest.fixture(autouse=True)
async def process_term(monkeypatch, terminal_sandbox):
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    yield
    await manager.close_all()


async def test_program_can_be_answered_after_separate_wait(tmp_path):
    (tmp_path / "child.py").write_text(
        "print('Continue?', flush=True)\n"
        "reply = input()\n"
        "print('Accepted', reply, flush=True)\n"
    )
    session = await manager.create("python child.py", cwd=tmp_path)
    term_id = session.term_id
    arrived = await manager.read(term_id, until="Continue?", timeout=5)
    assert arrived["reason"] == "matched"
    # The original prompt still satisfies a later waiter immediately.
    assert (await manager.read(term_id, until="Continue?", timeout=0))[
        "reason"
    ] == "matched"
    assert arrived["cursor"] is None and arrived["rows"] is None
    assert (await manager.read(term_id))["reason"] == "read"
    assert (await manager.read(term_id, until="absent", timeout=0.02))[
        "reason"
    ] == "timeout"
    await manager.send_bytes(term_id, b"yes")
    await manager.send_key(term_id, "enter")
    result = await manager.read(term_id, until="never", timeout=5)
    assert result["reason"] == "exited" and result["exit_code"] == 0
    assert "Accepted yes" in result["text"]
    assert await manager.styled_screen(term_id) == result["text"]


async def test_retained_history_and_default_read_are_bounded(
    tmp_path, monkeypatch
):
    # The deliberately tiny capture spans several writes and cuts through
    # a single old line; the final complete lines should remain pageable.
    monkeypatch.setattr(process, "_CAPTURE_BYTES", 160)
    monkeypatch.setattr(process, "TERM_MAX_BYTES", 20)
    (tmp_path / "output.py").write_text(
        "for i in range(1000): print(f'line-{i:04d}')\n"
    )
    session = await manager.create("python output.py", cwd=tmp_path)
    assert await manager.wait(session.term_id) == 0
    assert len((await manager.contents(session.term_id)).encode()) <= 160
    assert len((await manager.read(session.term_id))["text"].encode()) <= 20
    page = await manager.read(session.term_id, offset=1, lines=2)
    assert page["text"] == "line-0997\nline-0998"
    assert (await manager.read(session.term_id, offset=500, lines=2))[
        "text"
    ] == ""


async def test_unsupported_screen_input_and_cancelled_wait(tmp_path):
    session = await manager.create("python", cwd=tmp_path)
    prompt = await manager.read(session.term_id, until=">>>", timeout=5)
    assert prompt["reason"] == "matched"
    with pytest.raises(NotImplementedError, match="Ghostty"):
        await manager.click(session.term_id, 0, 0)
    with pytest.raises(NotImplementedError, match="Ghostty"):
        await manager.scroll(session.term_id, 0, 0, 1)
    with pytest.raises(NotImplementedError, match="Ghostty"):
        await manager.resize(session.term_id, 10, 80)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(manager.wait(session.term_id), 0.01)
    await manager.send_bytes(session.term_id, b"exit(7)\n")
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 7
    with pytest.raises(RuntimeError, match="terminal session is not running"):
        await manager.send_bytes(session.term_id, b"more\n")


async def test_shell_reports_unmatched_quote(tmp_path):
    session = await manager.create('echo "', cwd=tmp_path)
    assert await asyncio.wait_for(manager.wait(session.term_id), 5) != 0
    assert (await manager.contents(session.term_id)).strip()


async def test_read_validates_history_and_wait_modes(tmp_path):
    session = await manager.create("python", cwd=tmp_path)
    with pytest.raises(ValueError, match="offset"):
        await manager.read(session.term_id, offset=-1)
    with pytest.raises(ValueError, match="current screen"):
        await manager.read(session.term_id, until="prompt", lines=1)
    with pytest.raises(ValueError, match="timeout requires until"):
        await manager.read(session.term_id, timeout=1)


async def test_close_wakes_all_prompt_waiters(tmp_path):
    session = process.ProcessTerm("test")
    await session.start("python", tmp_path)
    readers = [
        asyncio.create_task(session.read(until=prompt, timeout=5))
        for prompt in ("one", "two")
    ]
    await asyncio.sleep(0)
    await session.close()
    for reader in readers:
        with pytest.raises(KeyError, match="test"):
            await reader


@pytest.mark.skipif(os.name == "nt", reason="POSIX subprocess pipes")
@pytest.mark.parametrize("pipe", ["read", "write"])
async def test_pipe_setup_failure_closes_pipe_and_reaps_child(
    tmp_path, monkeypatch, pipe
):
    opened = []

    async def fail_connection(protocol_factory, stream):
        opened.append(stream)
        raise OSError("pipe setup failed")

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, f"connect_{pipe}_pipe", fail_connection)
    session = process.ProcessTerm("test")
    with pytest.raises(OSError, match="pipe setup failed"):
        await asyncio.wait_for(session.start("sleep 10", tmp_path), 5)
    assert opened[0].closed
    assert session._child_exit.result() == -signal.SIGKILL
    with pytest.raises(ChildProcessError):
        os.waitpid(session._pid, os.WNOHANG)


@pytest.mark.skipif(os.name == "nt", reason="POSIX subprocess pipes")
async def test_pipe_setup_failure_after_exit_leaves_reaped_group_alone(
    tmp_path, monkeypatch
):
    session = process.ProcessTerm("test")
    killpg = Mock()

    async def fail_after_exit(protocol_factory, stream):
        assert await session._child_exit == 0
        monkeypatch.setattr(os, "killpg", killpg)
        raise OSError("pipe setup failed")

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "connect_write_pipe", fail_after_exit)
    with pytest.raises(OSError, match="pipe setup failed"):
        await asyncio.wait_for(session.start("exit 0", tmp_path), 5)
    killpg.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="POSIX read transport")
async def test_close_releases_pipe_when_capture_never_receives_eof(tmp_path):
    session = process.ProcessTerm("test")
    await session.start("python -c \"input('ready')\"", tmp_path)
    try:
        assert (await session.read(until="ready", timeout=5))[
            "reason"
        ] == "matched"
        transport = session._read_transport
        assert transport is not None
        transport.pause_reading()
        await session.send_bytes(b"done\n")
        assert (
            await asyncio.wait_for(asyncio.shield(session._child_exit), 5) == 0
        )
        assert not session.completion.done()
    finally:
        await asyncio.wait_for(session.close(), 5)
    assert session.completion.cancelled()
    assert transport.is_closing()
    assert session.contents() == ""
