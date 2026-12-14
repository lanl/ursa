"""Portable pipe input, bounded output and detection of unsupported operations."""

import asyncio

import pytest

from ursa.tools.terminal import process
from ursa.tools.terminal import term_manager as manager


@pytest.fixture(autouse=True)
async def process_term(monkeypatch):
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
    session = await manager.create("python -i", cwd=tmp_path)
    with pytest.raises(NotImplementedError, match="Ghostty"):
        await manager.click(session.term_id, 0, 0)
    with pytest.raises(NotImplementedError, match="Ghostty"):
        await manager.resize(session.term_id, 10, 80)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(manager.wait(session.term_id), 0.01)
    await manager.send_bytes(session.term_id, b"exit(7)\n")
    assert await asyncio.wait_for(manager.wait(session.term_id), 3) == 7
