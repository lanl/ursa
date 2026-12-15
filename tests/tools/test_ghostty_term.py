"""Exercise the native VT and a real controlling terminal."""

import asyncio
import shutil
import sys

import pytest

from ursa.tools.terminal import term_manager as manager

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Unix PTY")


@pytest.fixture(autouse=True)
async def native_terminal(monkeypatch, terminal_sandbox):
    monkeypatch.setenv("URSA_TERM_BACKEND", "ghostty")
    try:
        manager.supports_screen()
    except RuntimeError:
        pytest.skip("pyghostty is unavailable")
    yield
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


async def test_real_pager_turns_page_and_quits(tmp_path):
    if not shutil.which("less"):
        pytest.skip("less is unavailable")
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


async def test_device_query_gets_a_reply(tmp_path):
    (tmp_path / "report.py").write_text(
        "import os, tty\n"
        "tty.setraw(0)\n"
        "os.write(1, b'\\x1b[6n')\n"
        "reply = os.read(0, 30)\n"
        "print(reply.hex(), flush=True)\n"
    )
    session = await manager.create("python report.py", cwd=tmp_path)
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 0
    assert b"\x1b[1;1R".hex() in await manager.contents(session.term_id)
