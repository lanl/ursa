import asyncio
import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from tests.tools.utils import make_runtime
from ursa.sandbox import BaseSandbox, SandboxError
from ursa.tools import term_tool
from ursa.tools.terminal.keys import TerminalKey, key_payload

TERM_ID = "Ab12Cd34"


@pytest.fixture
def manager(monkeypatch):
    manager = AsyncMock()
    manager.create.return_value = SimpleNamespace(term_id=TERM_ID)
    monkeypatch.setattr(term_tool, "term_manager", manager)
    return manager


@pytest.fixture
def assessment(monkeypatch):
    assessment = AsyncMock(return_value=SimpleNamespace(is_safe=True))
    monkeypatch.setattr(term_tool, "assess_command_safety", assessment)
    return assessment


@pytest.fixture
def runtime(tmp_path, chat_model):
    value = make_runtime(tmp_path, llm=chat_model)
    value.context = replace(value.context, den=tmp_path)
    return value


async def test_short_command_returns_output_and_releases_id(
    manager, assessment, runtime
):
    manager.contents.return_value = "done"
    result = await term_tool.term.ainvoke({
        "cmd": "echo done",
        "runtime": runtime,
    })

    assert result == "done"
    query, assessed_runtime = assessment.await_args.args
    assert "echo done" in query
    assert str(runtime.context.workspace) in query
    assert assessed_runtime is runtime
    manager.create.assert_awaited_once_with(
        "echo done", cwd=runtime.context.workspace
    )
    manager.remove.assert_awaited_once_with(TERM_ID)


@pytest.mark.parametrize("output", ["abc\n", "éééé", "a\nb\n"])
async def test_full_output_budget_retains_finished_session(
    output, manager, assessment, runtime, monkeypatch
):
    monkeypatch.setattr(term_tool, "TERM_MAX_BYTES", 4)
    monkeypatch.setattr(term_tool, "TERM_MAX_LINES", 2)
    manager.contents.return_value = output
    assert await term_tool.term.ainvoke({
        "cmd": "noisy",
        "runtime": runtime,
    }) == {"term_id": TERM_ID}
    manager.remove.assert_not_awaited()


async def test_hung_command_detaches_without_closing(
    manager, assessment, runtime, monkeypatch
):
    async def wait_forever(term_id):
        await asyncio.Future()

    manager.wait.side_effect = wait_forever
    monkeypatch.setattr(term_tool, "TERM_TIMEOUT", 0.01)
    result = await asyncio.wait_for(
        term_tool.term.ainvoke({"cmd": "read answer", "runtime": runtime}), 1
    )
    assert result == {"term_id": TERM_ID}
    manager.remove.assert_not_awaited()
    manager.contents.assert_not_awaited()


async def test_cancellation_before_id_is_returned_releases_session(
    manager, assessment, runtime
):
    waiting = asyncio.Event()

    async def wait_forever(term_id):
        waiting.set()
        await asyncio.Future()

    manager.wait.side_effect = wait_forever
    task = asyncio.create_task(
        term_tool.term.ainvoke({"cmd": "read answer", "runtime": runtime})
    )
    await asyncio.wait_for(waiting.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    manager.remove.assert_awaited_once_with(TERM_ID)


async def test_failed_read_releases_unreported_session(
    manager, assessment, runtime
):
    manager.contents.side_effect = OSError("read failed")
    with pytest.raises(ToolException, match="read failed"):
        await term_tool.term.ainvoke({"cmd": "command", "runtime": runtime})
    manager.remove.assert_awaited_once_with(TERM_ID)


async def test_denied_command_never_starts(manager, assessment, runtime):
    assessment.return_value = SimpleNamespace(is_safe=False, reason="denied")
    assert "[UNSAFE]" in await term_tool.term.ainvoke({
        "cmd": "command",
        "runtime": runtime,
    })
    manager.create.assert_not_awaited()


async def test_term_read_passes_visible_wait_and_returns_state(manager):
    manager.read.return_value = {
        "text": "Continue?",
        "exit_code": None,
        "rows": 24,
        "cols": 80,
        "cursor": [0, 9],
        "reason": "matched",
    }
    result = await term_tool.term_read.ainvoke({
        "term_id": TERM_ID,
        "until": "Continue?",
        "timeout": 1,
    })
    assert result == manager.read.return_value
    manager.read.assert_awaited_once_with(
        TERM_ID, offset=0, lines=None, until="Continue?", timeout=1
    )


async def test_utf8_input_and_named_keys(manager):
    await term_tool.term_send.ainvoke({"term_id": TERM_ID, "text": "naïve"})
    await term_tool.term_send.ainvoke({"term_id": TERM_ID, "key": "enter"})
    manager.send_bytes.assert_awaited_once_with(TERM_ID, "naïve".encode())
    manager.send_key.assert_awaited_once_with(TERM_ID, "enter")


@pytest.mark.parametrize("args", [{}, {"text": "x", "key": "enter"}])
async def test_send_requires_one_input(args, manager):
    with pytest.raises(ToolException, match="exactly one"):
        await term_tool.term_send.ainvoke({"term_id": TERM_ID, **args})
    manager.send_bytes.assert_not_awaited()
    manager.send_key.assert_not_awaited()


def test_key_encodings_for_pty_and_pipes():
    for key in get_args(TerminalKey):
        assert key_payload(key, enter=b"\r")
    assert key_payload("enter", enter=b"\r") == b"\r"
    assert key_payload("enter", enter=b"\n") == b"\n"
    assert key_payload("ctrl-c", enter=b"\r") == b"\x03"
    assert key_payload("up", enter=b"\r") == b"\x1b[A"
    assert key_payload("up", enter=b"\r", application_cursor=True) == b"\x1bOA"


async def test_mouse_resize_close_routes_to_session(manager):
    cell = {"term_id": TERM_ID, "row": 2, "col": 4}
    await term_tool.term_click.ainvoke(cell)
    await term_tool.term_scroll.ainvoke({**cell, "delta": -3})
    await term_tool.term_resize.ainvoke({
        "term_id": TERM_ID,
        "rows": 40,
        "cols": 120,
    })
    await term_tool.term_close.ainvoke({"term_id": TERM_ID})
    manager.click.assert_awaited_once_with(TERM_ID, 2, 4)
    manager.scroll.assert_awaited_once_with(TERM_ID, 2, 4, -3)
    manager.resize.assert_awaited_once_with(TERM_ID, 40, 120)
    manager.remove.assert_awaited_once_with(TERM_ID)


@pytest.mark.parametrize(
    ("action", "args"),
    [
        (term_tool.term_click, {"row": -1, "col": 0}),
        (term_tool.term_scroll, {"row": 0, "col": 0, "delta": -101}),
        (term_tool.term_resize, {"rows": 0, "cols": 40}),
        (term_tool.term_read, {"timeout": 10 * term_tool.TERM_TIMEOUT + 1}),
        (term_tool.term_read, {"lines": -1}),
        (term_tool.term_send, {"key": "unsupported"}),
    ],
)
async def test_invalid_tool_args_rejected(action, args, manager):
    with pytest.raises(ValidationError):
        await action.ainvoke({"term_id": TERM_ID, **args})


async def test_scroll_rejects_zero_wheel_steps(manager):
    with pytest.raises(ToolException, match="nonzero"):
        await term_tool.term_scroll.ainvoke({
            "term_id": TERM_ID,
            "row": 0,
            "col": 0,
            "delta": 0,
        })
    manager.scroll.assert_not_awaited()


@pytest.fixture(params=["process", "ghostty"])
def backend(request, monkeypatch, terminal_sandbox):
    backend = request.param
    if backend == "ghostty":
        monkeypatch.setenv("URSA_TERM_BACKEND", "auto")
        if not term_tool.term_manager.supports_screen():
            pytest.skip("requires the native Ghostty backend")
    monkeypatch.setenv("URSA_TERM_BACKEND", backend)
    return backend


async def test_launch_passes_the_whole_shell_command_to_the_sandbox(
    backend, tmp_path, monkeypatch, assessment, runtime
):
    def select(cwd, *, tty=None):
        assert cwd == tmp_path
        assert bool(tty) == (backend == "ghostty")
        return SimpleNamespace(
            argv_prefix=[
                sys.executable,
                "-c",
                "import sys; print(sys.argv[-1])",
            ]
        )

    monkeypatch.setattr(BaseSandbox, "_get_sandbox", staticmethod(select))
    cmd = 'echo "two words" | cat'
    result = await term_tool.term.ainvoke({"cmd": cmd, "runtime": runtime})
    assert result.strip() == cmd


async def test_sandbox_failure_blocks_launch(manager, assessment, runtime):
    manager.create.side_effect = SandboxError("Could not start sandbox")
    with pytest.raises(ToolException, match="Could not start sandbox"):
        await term_tool.term.ainvoke({"cmd": "echo hello", "runtime": runtime})


async def test_prompt_detaches_then_completes_via_tools(
    backend, tmp_path, monkeypatch, assessment, runtime
):
    (tmp_path / "prompt.py").write_text(
        "answer = input('READY> ')\nprint('RESULT=' + answer)\n"
    )
    with monkeypatch.context() as launch_settings:
        launch_settings.setattr(term_tool, "TERM_TIMEOUT", 0.01)
        started = await term_tool.term.ainvoke({
            "cmd": "python -u prompt.py",
            "runtime": runtime,
        })
    args = {"term_id": started["term_id"]}
    try:
        prompt = await term_tool.term_read.ainvoke({
            **args,
            "until": "READY>",
            "timeout": 5,
        })
        assert prompt["reason"] == "matched"
        assert "READY>" in prompt["text"]
        await term_tool.term_send.ainvoke({**args, "text": "yes"})
        await term_tool.term_send.ainvoke({**args, "key": "enter"})
        final = await term_tool.term_read.ainvoke({
            **args,
            "until": "this will never appear",
            "timeout": 5,
        })
        assert final["reason"] == "exited"
        assert final["exit_code"] == 0
        assert "RESULT=yes" in final["text"]
    finally:
        await term_tool.term_close.ainvoke(args)


async def test_send_to_child_ignoring_stdin_reports_delivery_uncertainty(
    backend,
    tmp_path,
    monkeypatch,
    assessment,
    runtime,
):
    monkeypatch.setattr(term_tool, "TERM_TIMEOUT", 0.1)
    (tmp_path / "blocked.py").write_text(
        "import sys, time\n"
        "if sys.stdin.isatty():\n"
        "    import tty\n"
        "    tty.setraw(0)\n"
        "print('READY', flush=True)\n"
        "time.sleep(30)\n"
    )
    args = await term_tool.term.ainvoke({
        "cmd": "python -u blocked.py",
        "runtime": runtime,
    })
    try:
        ready = await term_tool.term_read.ainvoke({
            **args,
            "until": "READY",
            "timeout": 5,
        })
        assert ready["reason"] == "matched"
        with pytest.raises(
            ToolException, match="may already have been delivered or buffered"
        ):
            await asyncio.wait_for(
                term_tool.term_send.ainvoke({
                    **args,
                    "text": "x" * (1024 * 1024),
                }),
                2,
            )
    finally:
        await term_tool.term_close.ainvoke(args)


async def test_only_detached_launch_attaches_session_metadata(
    manager, assessment, runtime, monkeypatch
):
    args = {"cmd": "command", "runtime": runtime}
    call = {"name": "term", "type": "tool_call", "id": "launch", "args": args}
    session = {"term_id": TERM_ID}
    manager.contents.return_value = json.dumps(session)
    printed = await term_tool.term.ainvoke(call)
    assert printed.artifact is None
    assert printed.content == json.dumps(session)
    assert await term_tool.term.ainvoke(args) == printed.content

    monkeypatch.setattr(term_tool, "TERM_MAX_BYTES", 1)
    detached = await term_tool.term.ainvoke(call)
    assert detached.content == printed.content
    assert detached.artifact == session
    assert await term_tool.term.ainvoke(args) == session
