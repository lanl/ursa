"""Exercise the native VT and a real controlling terminal."""

import asyncio
import errno
import os
import shutil
import signal
import socket
import sys
from unittest.mock import AsyncMock, Mock, call

import pytest

from ursa.tools.terminal import term_manager as manager

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Unix PTY")


@pytest.fixture(autouse=True)
async def native(monkeypatch, terminal_sandbox):
    monkeypatch.setenv("URSA_TERM_BACKEND", "ghostty")
    try:
        from ursa.tools.terminal import ghostty
    except (ImportError, OSError) as exc:
        raise pytest.skip.Exception(str(exc)) from exc
    if not manager.supports_screen():
        pytest.skip("pyghostty is unavailable")
    yield ghostty
    await manager.close_all()


async def test_screen_is_redrawn_and_styles_survive(tmp_path):
    session = await manager.create(
        r"printf '10%%\r\033[7m90%%\033[0m\n'; exit 3", cwd=tmp_path
    )
    assert await manager.wait(session.term_id) == 3
    screen = await manager.read(session.term_id)
    assert screen == {
        "text": "90%",
        "cursor": (1, 0),
        "cols": 120,
        "rows": 40,
        "exit_code": 3,
        "reason": "exited",
    }
    assert "\x1b[7m90%\x1b[0m" in await manager.styled_screen(session.term_id)


@pytest.mark.skipif(not shutil.which("less"), reason="less is unavailable")
async def test_real_pager_turns_page_and_quits(tmp_path):
    (tmp_path / "pages").write_text(
        "\n".join(f"row {i:03d}" for i in range(300))
    )
    session = await manager.create("LESS= less pages", cwd=tmp_path)
    page = await manager.read(session.term_id, until="row 000", timeout=3)
    assert page["reason"] == "matched"
    assert "row 050" not in page["text"]
    await manager.send_bytes(session.term_id, b" ")
    advanced = await manager.read(session.term_id, until="row 050", timeout=3)
    assert advanced["reason"] == "matched"
    await manager.send_bytes(session.term_id, b"q")
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 0


async def test_interrupt_reaches_the_foreground_program(tmp_path):
    (tmp_path / "interrupt.py").write_text(
        "import signal, sys\n"
        "signal.signal(signal.SIGINT, lambda *_: sys.exit(42))\n"
        "with open('/dev/tty', 'w') as tty:\n"
        "    print('READY', file=tty, flush=True)\n"
        "signal.pause()\n"
    )
    session = await manager.create("python interrupt.py", cwd=tmp_path)
    ready = await manager.read(session.term_id, until="READY", timeout=3)
    assert ready["reason"] == "matched"
    await manager.send_key(session.term_id, "ctrl-c")
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 42


async def test_click_wheel_and_resize_reach_child(tmp_path):
    # The child enables SGR mouse input, prints only the reports it receives
    # (terminal echo is disabled), and finally reads its actual PTY size.
    (tmp_path / "mouse.py").write_text(
        "import os, tty\n"
        "tty.setraw(0)\n"
        "os.write(1,b'\\x1b[?1000h\\x1b[?1006hREADY')\n"
        "reports = b''\n"
        "while reports.count(b'\\x1b[<') < 4:\n"
        "    reports += os.read(0, 1024)\n"
        "print(reports.hex(), os.get_terminal_size(), flush=True)\n"
    )
    session = await manager.create("python mouse.py", cwd=tmp_path)
    assert (await manager.read(session.term_id, until="READY", timeout=3))[
        "reason"
    ] == "matched"
    await manager.resize(session.term_id, 20, 80)
    await manager.click(session.term_id, 4, 3)
    await manager.scroll(session.term_id, 4, 3, 2)
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 0
    screen = await manager.read(session.term_id)
    expected = b"\x1b[<0;4;5M\x1b[<0;4;5m" + 2 * b"\x1b[<65;4;5M"
    assert expected.hex() in screen["text"].replace("\n", "")
    assert "columns=80, lines=20" in screen["text"]
    assert (screen["rows"], screen["cols"]) == (20, 80)


async def test_resize_limits_before_native_allocation(tmp_path):
    session = await manager.create("cat", cwd=tmp_path)
    with pytest.raises(ValueError, match="512"):
        await manager.resize(session.term_id, 65536, 65536)
    with pytest.raises(ValueError, match="outside"):
        await manager.click(session.term_id, 40, 0)


async def test_device_query_reply_and_application_cursor_keys(tmp_path):
    (tmp_path / "report.py").write_text(
        "import os, tty\n"
        "tty.setraw(0)\n"
        "os.write(1, b'\\x1b[6n')\n"
        "reply = os.read(0, 30)\n"
        "print(reply.hex(), flush=True)\n"
        "os.write(1, b'\\x1b[?1hAPP')\n"
        "print(os.read(0, 3).hex(), flush=True)\n"
    )
    session = await manager.create("python report.py", cwd=tmp_path)
    assert (await manager.read(session.term_id, until="APP", timeout=3))[
        "reason"
    ] == "matched"
    await manager.send_key(session.term_id, "up")
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 0
    transcript = await manager.contents(session.term_id)
    assert b"\x1b[1;1R".hex() in transcript
    assert b"\x1bOA".hex() in transcript


@pytest.fixture
async def channel(native):
    """A real, nonblocking descriptor under test control for PTY callbacks."""
    term = native.GhosttyTerm("io")
    outbound, peer = socket.socketpair()
    term.fd = outbound.detach()
    os.set_blocking(term.fd, False)
    try:
        yield term, peer
    finally:
        term._end_output()
        term.vt.close()
        peer.close()


@pytest.mark.parametrize("bwrap", [False, True])
async def test_child_attaches_streams_and_executes_in_workspace(
    native, bwrap, tmp_path, monkeypatch
):
    # Simulate the child half in-process: neither execve nor _exit returns.
    syscalls = Mock(environ={})
    syscalls.fork.return_value = 0
    syscalls.execve.side_effect = FileNotFoundError
    syscalls._exit.side_effect = SystemExit(127)
    monkeypatch.setattr(native, "os", syscalls)
    monkeypatch.setattr(native.pty, "openpty", lambda: (30, 31))
    monkeypatch.setattr(native.termios, "tcsetwinsize", Mock())
    sandbox = Mock(spec=native.LinuxBwrapSandbox) if bwrap else Mock()
    sandbox.argv_prefix = ["/wrapper"]
    monkeypatch.setattr(
        native.BaseSandbox, "_get_sandbox", lambda *_a, **_kw: sandbox
    )

    with pytest.raises(SystemExit, match="127"):
        await native.GhosttyTerm("child").start("echo hi", tmp_path)
    if bwrap:
        syscalls.setsid.assert_called_once_with()
        assert syscalls.dup2.call_args_list == [call(31, n) for n in (0, 1, 2)]
    else:
        syscalls.login_tty.assert_called_once_with(31)
    syscalls.chdir.assert_called_once_with(tmp_path)
    executable, argv, env = syscalls.execve.call_args.args
    assert executable == argv[0] == "/wrapper"
    assert argv[-2:] == ["-c", "echo hi"]
    assert env["TERM"] == "xterm-256color"
    syscalls._exit.assert_called_once_with(127)


async def test_launch_failure_releases_both_pty_descriptors(
    native, tmp_path, monkeypatch
):
    fd, slave = native.pty.openpty()
    monkeypatch.setattr(native.pty, "openpty", lambda: (fd, slave))
    monkeypatch.setattr(
        native.BaseSandbox, "_get_sandbox", Mock(side_effect=OSError("sandbox"))
    )
    term = native.GhosttyTerm("start")
    with pytest.raises(OSError, match="sandbox"):
        await term.start("true", tmp_path)
    for descriptor in (fd, slave):
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    assert term.vt._t is None


async def test_launch_failure_after_fork_reaps_child(
    native, tmp_path, monkeypatch
):
    term = native.GhosttyTerm("reader")
    register = asyncio.get_running_loop().add_reader

    def fail_terminal_reader(fd, callback, *args):
        if callback == term._read_ready:
            raise OSError("reader")
        return register(fd, callback, *args)

    monkeypatch.setattr(
        asyncio.get_running_loop(), "add_reader", fail_terminal_reader
    )
    with pytest.raises(OSError, match="reader"):
        await term.start("sleep 20", tmp_path)
    assert term.fd is None and term.vt._t is None
    with pytest.raises(ChildProcessError):
        os.waitpid(term.pid, os.WNOHANG)


@pytest.mark.parametrize("close", [False, True])
async def test_backpressured_write_resumes_or_wakes_on_close(channel, close):
    term, peer = channel
    peer.setblocking(False)
    with pytest.raises(BlockingIOError):
        while True:
            os.write(term.fd, b"x" * 65536)
    sender = asyncio.create_task(term.send_bytes(b"tail"))
    await asyncio.sleep(0)
    assert not sender.done()
    if close:
        term._end_output()
        with pytest.raises(RuntimeError, match="not running"):
            await sender
    else:
        with pytest.raises(BlockingIOError):
            while peer.recv(65536):
                pass
        await asyncio.wait_for(sender, 2)
        assert peer.recv(4) == b"tail"


@pytest.mark.parametrize("err", [None, errno.EIO, errno.EBADF])
async def test_output_eof_and_read_errors(native, channel, err, monkeypatch):
    term, peer = channel
    term._child_exit = asyncio.get_running_loop().create_future()
    term._child_exit.set_result(3)
    term._read_ready()  # A stale readiness event leaves the PTY open.
    assert term.fd is not None
    if err is None:
        peer.close()
    else:
        syscalls = Mock(wraps=os, read=Mock(side_effect=OSError(err, "read")))
        monkeypatch.setattr(native, "os", syscalls)
    term._read_ready()
    if err == errno.EBADF:
        with pytest.raises(RuntimeError, match="failed to read") as exc:
            await term._wait_child()
        assert isinstance(exc.value.__cause__, OSError)
        assert exc.value.__cause__.errno == errno.EBADF
    else:
        assert await term._wait_child() == 3
    assert term.fd is None
    term.resize(12, 48)
    assert term.screen()[2:] == (12, 48)
    with pytest.raises(RuntimeError, match="not running"):
        await term.click(1, 2)


@pytest.mark.parametrize("close", [False, True])
async def test_query_flood_releases_paused_reader_after_reply_failure(
    channel, close, monkeypatch
):
    term, peer = channel
    asyncio.get_running_loop().add_reader(term.fd, term._read_ready)
    for _ in range(48):
        peer.sendall(b"\x1b[6n" * 250)
        term._read_ready()
    assert len(term._replies) > 65536
    task = term._reply_task
    if close:
        term._end_output()
    else:
        monkeypatch.setattr(
            term, "send_bytes", AsyncMock(side_effect=BrokenPipeError)
        )
    await asyncio.wait_for(task, 2)
    if not close:
        peer.sendall(b"resumed")
        async with asyncio.timeout(2):
            while "resumed" not in term.contents():
                await term.changed.wait()


async def test_disabled_mouse_emits_no_input(native, channel, monkeypatch):
    term, _ = channel
    syscalls = Mock(wraps=os, write=Mock(return_value=0))
    monkeypatch.setattr(native, "os", syscalls)
    await term.click(0, 0)
    await term.scroll(0, 0, -1)
    syscalls.write.assert_not_called()
    with pytest.raises(ValueError, match="wheel delta"):
        await term.scroll(0, 0, 0)
    with pytest.raises(RuntimeError, match="not running"):
        await term.send_bytes(b"a")


@pytest.mark.parametrize("group_error", [ProcessLookupError, PermissionError])
async def test_close_can_reap_leader_after_pty_eof(
    native, monkeypatch, group_error
):
    from ursa.tools.terminal import posix

    term = native.GhosttyTerm("no-group")
    term.pid = 123
    term._child_exit = asyncio.get_running_loop().create_future()
    term.completion = asyncio.create_task(term._wait_child())
    syscalls = Mock(wraps=os)
    syscalls.killpg.side_effect = group_error
    syscalls.kill.side_effect = lambda *_: term._child_exit.set_result(-9)
    monkeypatch.setattr(posix, "os", syscalls)
    await term.close()
    syscalls.kill.assert_called_once_with(term.pid, signal.SIGKILL)
    assert await term.wait() == -9


async def test_close_kills_foreground_job_in_its_own_group(native, tmp_path):
    (tmp_path / "worker.py").write_text(
        "import os, time\nprint('FOREGROUND', os.getpgrp(), flush=True)\ntime.sleep(30)\n"
    )
    term = native.GhosttyTerm("jobs")
    await term.start(
        "bash --noprofile --norc -ic 'set -m; python worker.py; exit'", tmp_path
    )
    try:
        ready = await term.read(until="FOREGROUND", timeout=3)
        assert ready["reason"] == "matched"
        assert os.tcgetpgrp(term.fd) != term.pid
    finally:
        await term.close()
    assert await term.wait() < 0
