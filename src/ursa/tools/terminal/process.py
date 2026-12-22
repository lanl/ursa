"""Pipe-backed terminal for platforms without a Ghostty PTY."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import subprocess
from contextlib import suppress
from pathlib import Path

from ursa.sandbox import BaseSandbox

from .base import TERM_MAX_BYTES, TERM_ROWS, TermSession
from .posix import kill_group, reap_group

_CAPTURE_BYTES = 1024 * 1024


def _shell() -> tuple[str, str]:
    if os.name == "nt":
        for directory in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            root = os.environ.get(directory)
            if root:
                for path in ("Git/bin/bash.exe", "Programs/Git/bin/bash.exe"):
                    if (bash := Path(root, path)).is_file():
                        return str(bash), "-c"
        if bash := shutil.which("bash"):
            return bash, "-c"
        return shutil.which("pwsh") or "powershell.exe", "-Command"
    return shutil.which("bash") or "/bin/bash", "-c"


class ProcessTerm(TermSession):
    def __init__(self, term_id: str):
        super().__init__(term_id)
        self._output = bytearray()
        self._windows: asyncio.subprocess.Process | None = None
        self._read_transport: asyncio.ReadTransport | None = None
        self._child_exit: asyncio.Task[int]

    async def start(self, command: str, cwd: Path) -> None:
        # Python needs explicit interactive mode when connected to pipes.
        try:
            words = shlex.split(command, posix=os.name != "nt")
        except ValueError:
            words = []
        if len(words) == 1 and re.fullmatch(
            r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?",
            Path(words[0].strip('"')).name,
            re.IGNORECASE,
        ):
            command += " -i"
        shell, flag = _shell()
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        sandbox = await asyncio.to_thread(BaseSandbox._get_sandbox, cwd)
        argv = [*sandbox.argv_prefix, shell, flag, command]
        if os.name == "nt":
            self._windows = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert self._windows.stdin and self._windows.stdout
            self._stdin, reader = self._windows.stdin, self._windows.stdout
            self._child_exit = asyncio.create_task(self._windows.wait())
        else:
            reader = await self._start_posix(argv, cwd, env)

        self.completion = asyncio.create_task(self._capture(reader))
        self.completion.add_done_callback(self.finished)

    async def _start_posix(
        self, argv: list[str], cwd: Path, env: dict[str, str]
    ) -> asyncio.StreamReader:
        # asyncio subprocesses reap the leader before we can stop its group.
        child = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._pid = child.pid

        async def wait_for_group():
            child.returncode = await reap_group(child.pid)
            return child.returncode

        self._child_exit = asyncio.create_task(wait_for_group())
        assert child.stdout is not None and child.stdin is not None
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        try:
            self._read_transport, _ = await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), child.stdout
            )
            transport, protocol = await loop.connect_write_pipe(
                asyncio.streams.FlowControlMixin, child.stdin
            )
            self._stdin = asyncio.StreamWriter(transport, protocol, None, loop)
        except BaseException:
            self._kill_group()
            await self._child_exit
            if self._read_transport:
                self._read_transport.close()
            child.stdout.close()
            child.stdin.close()
            raise
        return reader

    def _kill_group(self) -> None:
        if not self._child_exit.done():
            kill_group(self._pid)

    async def _capture(self, stream: asyncio.StreamReader) -> int:
        while chunk := await stream.read(65536):
            self._output.extend(chunk)
            del self._output[:-_CAPTURE_BYTES]
            self.notify()
        return await asyncio.shield(self._child_exit)

    def contents(self) -> str:
        return self._output.decode(errors="replace")

    def screen(self) -> tuple[str, None, None, None]:
        text = self._output[-TERM_MAX_BYTES:].decode(errors="replace")
        return (
            "".join(text.splitlines(keepends=True)[-TERM_ROWS:]),
            None,
            None,
            None,
        )

    async def send_bytes(self, data: bytes) -> None:
        if self.closed or self._child_exit.done():
            raise RuntimeError("terminal session is not running")
        self._stdin.write(data)
        await self._stdin.drain()

    async def close(self) -> None:
        self.closed = True
        self.notify()
        if self._windows is None:
            self._kill_group()
        elif self._windows.returncode is None:
            await _kill_windows_tree(self._windows)
        self._stdin.close()

        # Completion also waits for EOF. A detached descendant can hold the
        # output pipe open indefinitely after the direct child has exited.
        _, pending = await asyncio.wait(
            (self.completion, self._child_exit), timeout=2
        )
        if pending:
            self.completion.cancel()
            transport = self._read_transport or getattr(
                self._windows, "_transport", None
            )
            if transport is not None:
                transport.close()
            await asyncio.gather(self.completion, return_exceptions=True)
        self._output.clear()


async def _kill_windows_tree(child: asyncio.subprocess.Process) -> None:
    # Descendant processes may still own the output pipe.
    with suppress(OSError):
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/T",
            "/F",
            "/PID",
            str(child.pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(2):
                await killer.wait()
        except TimeoutError:
            killer.kill()
            await killer.wait()
    if child.returncode is None:
        with suppress(ProcessLookupError):
            child.kill()
