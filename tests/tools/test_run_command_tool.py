import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain.chat_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore

from tests.event_fixtures import (
    FIXED_MONOTONIC_TIMESTAMP_NS,
)
from tests.event_fixtures import (
    fixed_monotonic_timestamp as fixed_monotonic_timestamp,
)
from tests.tools.utils import (
    ainvoke_with_event_recorder,
    ainvoke_with_parent_run,
    invoke_with_event_recorder,
    invoke_with_parent_run,
    make_runtime,
)
from ursa.sandbox.base import (
    _run_process_group,
    validate_network_sandbox_configuration,
)
from ursa.sandbox.mac import MacSandbox
from ursa.tools.run_command_tool import (
    SafetyAssessment,
    _arun_command,
    _fit_streams_to_budget,
    assess_command_safety,
    assess_command_safety_sync,
    run_command,
)


@pytest.fixture(autouse=True)
def isolate_command_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests exercise command handling independently of host sandbox
    # availability; sandbox backends have their own behavior.
    monkeypatch.setenv("URSA_SBX", "0")
    monkeypatch.delenv("URSA_SAFETY_LEVEL", raising=False)
    monkeypatch.delenv("URSA_NETWORK_ACCESS", raising=False)
    monkeypatch.delenv("URSA_ACCESS_NETWORK", raising=False)


def test_no_network_policy_rejects_disabled_sandbox(monkeypatch):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setenv("URSA_SBX", "0")

    with pytest.raises(RuntimeError, match="incompatible with URSA_SBX=0"):
        validate_network_sandbox_configuration()


def test_no_network_policy_rejects_yolo(monkeypatch):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setenv("URSA_SBX", "1")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "yolo")

    with pytest.raises(
        RuntimeError, match="incompatible with URSA_SAFETY_LEVEL=yolo"
    ):
        validate_network_sandbox_configuration()


def _unexpected_call(*args, **kwargs):
    raise AssertionError(f"Unexpected call with {args!r} {kwargs!r}")


def _patch_safety_result(
    monkeypatch,
    chat_model: BaseChatModel,
    *,
    is_safe: bool,
    reason: str = "Evaluated in test",
):
    captured = {}

    def fake_with_structured_output(self, schema):
        captured["schema"] = schema

        def invoke(prompt):
            captured["prompt"] = prompt
            return {"is_safe": is_safe, "reason": reason}

        async def ainvoke(prompt):
            captured["prompt"] = prompt
            return {"is_safe": is_safe, "reason": reason}

        return SimpleNamespace(invoke=invoke, ainvoke=ainvoke)

    monkeypatch.setattr(
        chat_model.__class__,
        "with_structured_output",
        fake_with_structured_output,
    )
    return captured


@pytest.mark.parametrize("setting, expected", [(None, 600000), ("7200", 7200)])
async def test_run_command_invokes_subprocess_in_workspace(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel, setting, expected
):
    monkeypatch.delenv("URSA_COMMAND_TIMEOUT_SECONDS", raising=False)
    if setting is not None:
        monkeypatch.setenv("URSA_COMMAND_TIMEOUT_SECONDS", setting)
    recorded = {}
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    def fake_run(*args, **kwargs):
        recorded["thread"] = threading.get_ident()
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return SimpleNamespace(stdout="output", stderr="", returncode=0)

    monkeypatch.setattr("ursa.sandbox.base._run_process_group", fake_run)

    caller_thread = threading.get_ident()

    result, recorder = await ainvoke_with_event_recorder(
        _arun_command,
        "echo hi",
        runtime=make_runtime(
            tmp_path,
            llm=chat_model,
            thread_id="run-thread",
            tool_call_id="run-call",
        ),
    )
    events = recorder.events

    assert result == "STDOUT:\noutput\nSTDERR:\n"
    assert Path(recorded["kwargs"]["cwd"]) == tmp_path
    assert recorded["kwargs"]["shell"] is True
    assert recorded["kwargs"]["timeout"] == expected
    assert recorded["thread"] != caller_thread
    assert recorded["kwargs"]["encoding"] == "utf-8"
    assert recorded["kwargs"]["errors"] == "replace"
    assert events[0] == (
        "ursa_agent_progress",
        {
            "tool": "run_command",
            "tool_call_id": "run-call",
            "stage": "safety_check",
            "message": "Command passed safety check",
            "monotonic_timestamp_ns": FIXED_MONOTONIC_TIMESTAMP_NS,
            "query": "echo hi",
            "safe": True,
            "reason": "Evaluated in test",
        },
    )
    assert events[1] == (
        "ursa_agent_progress",
        {
            "tool": "run_command",
            "tool_call_id": "run-call",
            "stage": "execute",
            "message": "Running command",
            "monotonic_timestamp_ns": FIXED_MONOTONIC_TIMESTAMP_NS,
            "phase": "start",
            "query": "echo hi",
        },
    )
    event_name, payload = events[2]
    assert event_name == "ursa_agent_progress"
    assert payload["tool"] == "run_command"
    assert payload["tool_call_id"] == "run-call"
    assert payload["stage"] == "execute"
    assert payload["message"] == "Command finished"
    assert payload["monotonic_timestamp_ns"] == FIXED_MONOTONIC_TIMESTAMP_NS
    assert payload["phase"] == "end"
    assert payload["query"] == "echo hi"
    assert payload["returncode"] == 0
    assert payload["stdout_chars"] == len("output")
    assert payload["stderr_chars"] == 0
    assert payload["stdout_truncated"] is False
    assert payload["stderr_truncated"] is False
    assert payload["artifacts"] == [
        {
            "content": "output",
            "mime_type": "text/plain",
            "metadata": {"title": "stdout"},
        }
    ]
    assert isinstance(payload["elapsed_ms"], float)


def test_run_command_replaces_invalid_utf8_output(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "yolo")
    emit_invalid_utf8 = tmp_path / "emit_invalid_utf8.py"
    emit_invalid_utf8.write_text(
        "import sys\n"
        "sys.stdout.buffer.write(bytes([183]))\n"
        "sys.stderr.buffer.write(bytes([183]))\n"
    )

    result, recorder = invoke_with_event_recorder(
        run_command.func,
        subprocess.list2cmdline([sys.executable, str(emit_invalid_utf8)]),
        runtime=make_runtime(
            tmp_path,
            llm=chat_model,
            tool_call_id="invalid-utf8",
            thread_id="run-thread",
        ),
    )

    assert result == "STDOUT:\n�\nSTDERR:\n�"
    completed = recorder.events[-1][1]
    assert completed["phase"] == "end"
    assert completed["returncode"] == 0
    assert [artifact["content"] for artifact in completed["artifacts"]] == [
        "�",
        "�",
    ]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("safety_level", ["yolo", "none", " YOLO ", " NonE "])
async def test_run_command_bypasses_safety_check_when_disabled(
    monkeypatch,
    tmp_path: Path,
    chat_model: BaseChatModel,
    safety_level: str,
    use_async: bool,
):
    recorded = {}
    monkeypatch.setenv("URSA_SAFETY_LEVEL", safety_level)
    store = InMemoryStore()
    for method in ("invoke_structured", "ainvoke_structured"):
        monkeypatch.setattr(
            f"ursa.tools.run_command_tool.{method}", _unexpected_call
        )
    for method in ("search", "asearch"):
        monkeypatch.setattr(InMemoryStore, method, _unexpected_call)

    def fake_run(*args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return SimpleNamespace(stdout="trusted output", stderr="", returncode=0)

    monkeypatch.setattr("ursa.sandbox.base._run_process_group", fake_run)

    runtime = make_runtime(
        tmp_path,
        llm=chat_model,
        store=store,
        thread_id="run-thread",
        tool_call_id="bypassed",
    )
    if use_async:
        result, recorder = await ainvoke_with_event_recorder(
            _arun_command, "echo trusted", runtime=runtime
        )
    else:
        result, recorder = invoke_with_event_recorder(
            run_command.func, "echo trusted", runtime=runtime
        )

    normalized_level = safety_level.strip().lower()
    assert result == "STDOUT:\ntrusted output\nSTDERR:\n"
    assert recorded["args"] == ("echo trusted",)
    assert recorder.events[0] == (
        "ursa_agent_progress",
        {
            "tool": "run_command",
            "tool_call_id": "bypassed",
            "stage": "safety_check",
            "message": "Command safety check bypassed",
            "monotonic_timestamp_ns": FIXED_MONOTONIC_TIMESTAMP_NS,
            "query": "echo trusted",
            "safe": True,
            "reason": f"URSA_SAFETY_LEVEL={normalized_level}",
        },
    )


async def test_run_command_truncates_output(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    long_stdout = "a" * 200
    long_stderr = "b" * 200
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    monkeypatch.setattr(
        "ursa.sandbox.base._run_process_group",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=long_stdout, stderr=long_stderr
        ),
    )

    result = await ainvoke_with_parent_run(
        lambda config: _arun_command(
            "noop",
            runtime=make_runtime(
                tmp_path,
                llm=chat_model,
                limit=64,
                tool_call_id="truncate",
                thread_id="run-thread",
                config=config,
            ),
        )
    )

    stdout_part, stderr_part = result.split("STDERR:\n", maxsplit=1)
    stdout_body = stdout_part.replace("STDOUT:\n", "", 1).rstrip("\n")
    stderr_body = stderr_part

    assert "... [snipped" in stdout_body
    assert "... [snipped" in stderr_body
    assert len(stdout_body) < len(long_stdout)
    assert len(stderr_body) < len(long_stderr)


@pytest.mark.parametrize("setting", ["0", "-1", "invalid", "1.5", ""])
async def test_run_command_rejects_invalid_timeout(
    monkeypatch, tmp_path, chat_model, setting
):
    monkeypatch.setenv("URSA_COMMAND_TIMEOUT_SECONDS", setting)
    monkeypatch.setattr(
        "ursa.sandbox.base._run_process_group",
        _unexpected_call,
    )
    result = await _arun_command(
        "echo hi", make_runtime(tmp_path, llm=chat_model)
    )
    assert "Invalid URSA_COMMAND_TIMEOUT_SECONDS" in result


async def test_run_command_reports_timeout(monkeypatch, tmp_path, chat_model):
    monkeypatch.setenv("URSA_COMMAND_TIMEOUT_SECONDS", "300")
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    def expire(query, **kwargs):
        raise subprocess.TimeoutExpired(query, kwargs["timeout"])

    monkeypatch.setattr("ursa.sandbox.base._run_process_group", expire)
    result = await ainvoke_with_parent_run(
        lambda config: _arun_command(
            "sleep 999",
            make_runtime(tmp_path, llm=chat_model, config=config),
        )
    )
    assert "Command timed out after 300 seconds" in result


async def test_run_command_handles_keyboard_interrupt(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    def raise_interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr("ursa.sandbox.base._run_process_group", raise_interrupt)

    result = await ainvoke_with_parent_run(
        lambda config: _arun_command(
            "sleep 1",
            runtime=make_runtime(
                tmp_path,
                llm=chat_model,
                tool_call_id="interrupt",
                thread_id="run-thread",
                config=config,
            ),
        )
    )

    assert "KeyboardInterrupt:" in result


async def test_run_command_returns_message_for_unicode_input(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    runtime = make_runtime(
        tmp_path,
        llm=chat_model,
        thread_id="run-thread",
        tool_call_id="unicode",
    )
    monkeypatch.setattr(
        "ursa.sandbox.base._run_process_group",
        _unexpected_call,
    )

    result = await _arun_command("ls café", runtime)
    assert (
        run_command.invoke({"query": "ls café", "runtime": runtime}) == result
    )

    assert result.startswith("Invalid query:")
    assert "U+00E9" in result
    assert "corrected ASCII string" in result


async def test_explicit_safety_level_skips_the_model(
    monkeypatch, tmp_path, chat_model
):
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "default")
    monkeypatch.setattr(
        type(chat_model),
        "with_structured_output",
        _unexpected_call,
    )
    runtime = make_runtime(tmp_path, llm=chat_model)
    sync = assess_command_safety_sync("echo hi", runtime, level="NONE")
    assert sync.is_safe and sync.reason == "URSA_SAFETY_LEVEL=none"
    assert await assess_command_safety("echo hi", runtime, level="NONE") == sync


@pytest.mark.parametrize("use_async", [False, True], ids=["invoke", "ainvoke"])
@pytest.mark.parametrize(
    "response", [None, {"is_safe": True}, RuntimeError("model unavailable")]
)
async def test_unusable_model_review_blocks_execution(
    monkeypatch, tmp_path, chat_model, use_async, response
):
    def review(prompt):
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(
        type(chat_model),
        "with_structured_output",
        lambda self, schema: RunnableLambda(review),
    )
    args = {
        "query": "echo ran > marker",
        "runtime": make_runtime(tmp_path, llm=chat_model),
    }
    result = (
        await run_command.ainvoke(args)
        if use_async
        else run_command.invoke(args)
    )
    assert result.startswith("[UNSAFE]") and "Command blocked." in result
    assert not (tmp_path / "marker").exists()


async def test_run_command_blocks_commands_that_fail_safety_check(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    # Force the default safety prompt level so safe_codes appear in the prompt
    # regardless of the caller's URSA_SAFETY_LEVEL environment variable.
    monkeypatch.delenv("URSA_SAFETY_LEVEL", raising=False)
    captured = _patch_safety_result(
        monkeypatch, chat_model, is_safe=False, reason="Not safe in test"
    )
    monkeypatch.setattr(
        "ursa.sandbox.base._run_process_group",
        _unexpected_call,
    )

    store = InMemoryStore()
    store.put(("workspace", "file_edit"), "script.py", {})
    store.put(("workspace", "safe_codes"), "python", {})
    store.put(("workspace", "safe_codes"), "julia", {})

    search_calls = []
    original_asearch = InMemoryStore.asearch

    async def tracked_asearch(self, namespace_prefix, /, **kwargs):
        if self is store:
            search_calls.append((namespace_prefix, kwargs.get("limit")))
        return await original_asearch(self, namespace_prefix, **kwargs)

    monkeypatch.setattr(
        InMemoryStore,
        "search",
        _unexpected_call,
    )
    monkeypatch.setattr(InMemoryStore, "asearch", tracked_asearch)

    result, recorder = await ainvoke_with_event_recorder(
        _arun_command,
        "rm -rf important_files",
        runtime=make_runtime(
            tmp_path,
            llm=chat_model,
            store=store,
            tool_call_id="unsafe",
            thread_id="run-thread",
        ),
    )

    assert result.startswith(
        "[UNSAFE] That command `rm -rf important_files` was deemed unsafe"
    )
    assert captured["schema"] is SafetyAssessment
    assert "python" in captured["prompt"]
    assert "julia" in captured["prompt"]
    assert "script.py" in captured["prompt"]
    assert search_calls == [
        (("workspace", "file_edit"), 1000),
        (("workspace", "safe_codes"), 1000),
    ]
    assert recorder.events == [
        (
            "ursa_agent_progress",
            {
                "tool": "run_command",
                "tool_call_id": "unsafe",
                "stage": "safety_check",
                "message": "Command deemed unsafe",
                "monotonic_timestamp_ns": FIXED_MONOTONIC_TIMESTAMP_NS,
                "query": "rm -rf important_files",
                "safe": False,
                "reason": "Not safe in test",
            },
        )
    ]


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group behavior")
def test_no_sandbox_timeout_kills_command_process_group(monkeypatch, tmp_path):
    calls = {}

    class Process:
        pid = 4321
        returncode = -9

        def communicate(self, timeout):
            calls["timeout"] = timeout
            raise subprocess.TimeoutExpired("loop", timeout)

        def wait(self):
            calls["waited"] = True

    def popen(*args, **kwargs):
        calls["popen"] = (args, kwargs)
        return Process()

    monkeypatch.setattr("ursa.sandbox.base.subprocess.Popen", popen)
    monkeypatch.setattr(
        "ursa.sandbox.base.os.killpg",
        lambda pid, sig: calls.update(killpg=(pid, sig)),
    )

    with pytest.raises(subprocess.TimeoutExpired):
        _run_process_group(
            "python loop.py",
            text=True,
            shell=True,
            capture_output=True,
            timeout=5,
            cwd=tmp_path,
        )

    assert calls["popen"][1]["start_new_session"] is True
    assert calls["killpg"] == (4321, signal.SIGKILL)
    assert calls["waited"] is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group behavior")
def test_no_sandbox_process_group_returns_completed_process(
    monkeypatch, tmp_path
):
    class Process:
        pid = 4321
        returncode = 0

        def communicate(self, timeout):
            assert timeout == 5
            return "hello", ""

    monkeypatch.setattr(
        "ursa.sandbox.base.subprocess.Popen", lambda *a, **k: Process()
    )
    result = _run_process_group(
        "printf hello",
        text=True,
        shell=True,
        capture_output=True,
        timeout=5,
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert result.stdout == "hello"
    assert result.stderr == ""


@pytest.mark.skipif(os.name != "nt", reason="Windows subprocess behavior")
def test_no_sandbox_windows_uses_subprocess_run(monkeypatch, tmp_path):
    captured = {}
    expected = SimpleNamespace(stdout="ok", stderr="", returncode=0)

    def run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return expected

    monkeypatch.setattr("ursa.sandbox.base.subprocess.run", run)
    result = _run_process_group(
        "echo hello",
        text=True,
        shell=True,
        capture_output=True,
        timeout=5,
        cwd=tmp_path,
    )

    assert result is expected
    assert captured["command"] == "echo hello"
    assert captured["kwargs"]["check"] is False
    assert captured["kwargs"]["timeout"] == 5


def test_mac_sandbox_uses_process_group_runner(monkeypatch, tmp_path):
    captured = {}
    expected = SimpleNamespace(stdout="ok", stderr="", returncode=0)

    def run_group(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return expected

    monkeypatch.setattr(MacSandbox, "sbx_path", "/usr/bin/sandbox-exec")
    monkeypatch.setattr("ursa.sandbox.base._run_process_group", run_group)
    sandbox = MacSandbox(
        cwd=tmp_path,
        extra_writable_paths=[],
        timeout=7,
    )

    result = sandbox.execute("python loop.py")

    assert result is expected
    assert captured["command"][-3:] == [sandbox.shell, "-c", "python loop.py"]
    assert captured["kwargs"] == {
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "shell": False,
        "capture_output": True,
        "timeout": 7,
        "cwd": str(tmp_path.resolve()),
    }


async def test_run_command_replaces_undecodable_output(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)
    (tmp_path / "data.bin").write_bytes(b"ok\xba\xffend")

    result = await ainvoke_with_parent_run(
        lambda config: _arun_command(
            "cat data.bin",
            runtime=make_runtime(
                tmp_path,
                llm=chat_model,
                tool_call_id="binary",
                thread_id="run-thread",
                config=config,
            ),
        )
    )

    assert result.startswith("STDOUT:\nok��end")


async def test_run_command_reports_subprocess_errors(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    def raise_error(*args, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr("ursa.sandbox.base._run_process_group", raise_error)

    result = await ainvoke_with_parent_run(
        lambda config: _arun_command(
            "ls",
            runtime=make_runtime(
                tmp_path,
                llm=chat_model,
                tool_call_id="oserror",
                thread_id="run-thread",
                config=config,
            ),
        )
    )

    assert "OSError: boom" in result


@pytest.mark.parametrize(
    "tool_name, argument", [("term", "cmd"), ("run_command", "query")]
)
def test_execution_agent_runs_command_with_sync_sqlite_and_model(
    tmp_path, monkeypatch, tool_name, argument
):
    """Exercise the synchronous graph, ToolRuntime injection and safety review."""
    from langchain_core.language_models.fake_chat_models import (
        GenericFakeChatModel,
    )
    from langchain_core.messages import AIMessage

    from ursa.agents import ExecutionAgent

    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    if tool_name == "run_command":
        # Exercise the fallback without requiring a Windows MXC installation.
        monkeypatch.setattr(
            "ursa.agents.execution_agent.get_supported_term_tools", lambda: []
        )

    safety_prompts = []

    class Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def with_structured_output(self, schema, **kwargs):
            def invoke(prompt, config=None):
                if schema is SafetyAssessment:
                    safety_prompts.append(prompt)
                    return {"is_safe": True, "reason": "test"}
                return {"is_complete": True, "reason": "complete"}

            return SimpleNamespace(invoke=invoke)

    model = Model(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": {argument: "echo sync-ok"},
                        "id": "sync-command",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Finished."),
            AIMessage(content="Summary."),
        ])
    )
    agent = ExecutionAgent(
        llm=model, workspace=tmp_path, safe_codes=["sync-test-program"]
    )
    try:
        result = agent.invoke("Run the command.")
    finally:
        agent.close()
    assert len(safety_prompts) == 1
    assert "sync-test-program" in safety_prompts[0]
    message = next(
        message for message in result["messages"] if message.type == "tool"
    )
    assert message.name == tool_name
    assert message.status == "success"
    if tool_name == "term":
        assert message.content.strip() == "sync-ok"
    else:
        assert message.content == "STDOUT:\nsync-ok\n\nSTDERR:\n"


def _run(command: str, tmp_path: Path, chat_model: BaseChatModel, **kwargs):
    return invoke_with_parent_run(
        lambda config: run_command.func(
            command,
            runtime=make_runtime(
                tmp_path, llm=chat_model, config=config, **kwargs
            ),
        )
    )


def _python(code: str) -> str:
    return f'"{sys.executable}" -c "{code}"'


def test_run_command_reports_a_nonzero_exit_status(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)

    failed = _run(_python("raise SystemExit(3)"), tmp_path, chat_model)
    passed = _run(_python("raise SystemExit(0)"), tmp_path, chat_model)

    assert failed == "STDOUT:\n\nSTDERR:\n\nEXIT CODE: 3"
    assert passed == "STDOUT:\n\nSTDERR:\n"


def test_run_command_keeps_a_short_error_next_to_a_long_stdout(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)
    error = "ValueError: learning rate must be positive"
    script = (
        "import sys; print('ok ' * 20000); "
        f"sys.stderr.write('{error}'); sys.exit(1)"
    )

    result = _run(_python(script), tmp_path, chat_model, limit=2000)

    stdout_body = result.split("STDOUT:\n", 1)[1].split("\nSTDERR:\n", 1)[0]
    assert "... [snipped" in stdout_body
    assert result.endswith(f"\nSTDERR:\n{error}\nEXIT CODE: 1")


def test_run_command_counts_the_exit_status_against_the_limit(
    monkeypatch, tmp_path: Path, chat_model: BaseChatModel
):
    _patch_safety_result(monkeypatch, chat_model, is_safe=True)
    script = "import sys; sys.stdout.write('A' * 983); sys.exit(3)"

    result = _run(_python(script), tmp_path, chat_model, limit=1000)

    assert result.count("A") == 983 - len("\nEXIT CODE: 3")


@pytest.mark.parametrize(
    "stdout_chars, stderr_chars, kept",
    [
        (5000, 40, (943, 40)),
        (40, 5000, (40, 943)),
        (5000, 5000, (491, 492)),
        (600, 700, (491, 492)),
    ],
)
def test_fit_streams_keeps_up_to_half_the_budget_for_the_shorter_stream(
    stdout_chars, stderr_chars, kept
):
    stdout, stderr = _fit_streams_to_budget(
        "A" * stdout_chars, "B" * stderr_chars, 1000
    )

    assert (stdout.count("A"), stderr.count("B")) == kept
