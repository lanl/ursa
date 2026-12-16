"""Simulate Windows shell discovery and subprocesses on any host."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ursa.tools.terminal import process


@pytest.fixture
def windows(monkeypatch):
    env = {}
    # Change only this module's platform, leaving pathlib and asyncio on the host.
    monkeypatch.setattr(process, "os", SimpleNamespace(name="nt", environ=env))
    return env


def test_shell_search_order(windows, tmp_path, monkeypatch):
    windows["LOCALAPPDATA"] = str(tmp_path)
    installed = tmp_path / "Programs/Git/bin/bash.exe"
    installed.parent.mkdir(parents=True)
    installed.touch()
    available = {"bash": "path-bash.exe", "pwsh": "pwsh.exe"}
    monkeypatch.setattr(process.shutil, "which", available.get)

    assert process._shell() == (str(installed), "-c")
    installed.unlink()
    assert process._shell() == ("path-bash.exe", "-c")
    del available["bash"]
    assert process._shell() == ("pwsh.exe", "-Command")
    available.clear()
    assert process._shell() == ("powershell.exe", "-Command")


class Child:
    pid = 1472

    def __init__(self):
        self.stdin = Mock(spec=asyncio.StreamWriter)
        self.stdout = asyncio.StreamReader()
        self.returncode = None
        self.exited = asyncio.Event()
        self.kill = Mock(side_effect=self.exit)
        self._transport = Mock()

    async def wait(self):
        await self.exited.wait()
        return self.returncode

    def exit(self, code=1, *, eof=True):
        self.returncode = code
        self.exited.set()
        if eof:
            self.stdout.feed_eof()


@pytest.fixture
async def session(windows, monkeypatch, tmp_path):
    monkeypatch.setattr(process.shutil, "which", lambda name: None)
    sandbox = SimpleNamespace(argv_prefix=["wrapper.exe", "--"])
    monkeypatch.setattr(
        process.BaseSandbox, "_get_sandbox", lambda cwd: sandbox
    )
    child = Child()
    spawn = AsyncMock(return_value=child)
    monkeypatch.setattr(process.asyncio, "create_subprocess_exec", spawn)
    term = process.ProcessTerm("terminal")
    await term.start('"C:/Program Files/Python/python.exe"', tmp_path)
    return term, child, spawn


async def test_launch_uses_sandbox_and_windows_pipes(session, tmp_path):
    term, child, spawn = session
    command = '"C:/Program Files/Python/python.exe" -i'
    args, options = spawn.await_args
    assert args == ("wrapper.exe", "--", "powershell.exe", "-Command", command)
    assert options == {
        "cwd": tmp_path,
        "env": {"PYTHONUNBUFFERED": "1"},
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.STDOUT,
    }
    await term.send_key("enter")
    child.stdin.write.assert_called_once_with(b"\n")
    child.stdout.feed_data(b"response\r\n")
    child.exit(7)
    assert await term.wait() == 7 and term.contents() == "response\r\n"
    await term.close()
    spawn.assert_awaited_once()


@pytest.mark.parametrize("outcome", ["success", "missing", "timeout"])
async def test_close_terminates_the_process_tree(session, outcome):
    term, child, spawn = session
    killer = Mock(wait=AsyncMock(side_effect=child.exit))
    if outcome == "timeout":
        stopped = asyncio.Event()
        killer.wait.side_effect = stopped.wait
        killer.kill.side_effect = stopped.set
    spawn.side_effect = [
        FileNotFoundError() if outcome == "missing" else killer
    ]

    await asyncio.wait_for(term.close(), timeout=5)
    assert spawn.await_args.args == (
        "taskkill",
        "/T",
        "/F",
        "/PID",
        str(child.pid),
    )
    assert child.kill.called == (outcome != "success")
    assert killer.kill.called == (outcome == "timeout")
    if outcome == "timeout":
        assert killer.wait.await_count == 2
    child.stdin.close.assert_called_once()
    assert child.exited.is_set() and term.completion.done()


@pytest.mark.parametrize("has_transport", [True, False])
async def test_close_releases_output_pipe_inherited_by_descendant(
    session, has_transport
):
    term, child, spawn = session
    # An alternate event loop may hide asyncio's private transport.
    if not has_transport:
        del child._transport
    child.exit(0, eof=False)
    await asyncio.wait_for(term.close(), timeout=5)
    spawn.assert_awaited_once()
    if has_transport:
        child._transport.close.assert_called_once()
    assert term.completion.cancelled()
