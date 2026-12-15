"""Pipe-backed terminal for platforms without a Ghostty PTY."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import signal
import subprocess
from collections import deque
from contextlib import suppress
from pathlib import Path

from ursa.sandbox import BaseSandbox

from .base import TERM_MAX_BYTES, TERM_ROWS, TermSession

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
        self._chunks: deque[bytes] = deque()
        self._size = 0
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
            from .posix import reap_group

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
                self._stdin = asyncio.StreamWriter(
                    transport, protocol, None, loop
                )
            except BaseException:
                if not self._child_exit.done():
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                await self._child_exit
                if self._read_transport:
                    self._read_transport.close()
                child.stdout.close()
                child.stdin.close()
                raise

        self.completion = asyncio.create_task(self._capture(reader))
        self.completion.add_done_callback(self.finished)

    async def _capture(self, stream: asyncio.StreamReader) -> int:
        while chunk := await stream.read(65536):
            self._chunks.append(chunk)
            self._size += len(chunk)
            while self._size > _CAPTURE_BYTES:
                excess = self._size - _CAPTURE_BYTES
                oldest = self._chunks.popleft()
                self._size -= min(excess, len(oldest))
                if len(oldest) > excess:
                    self._chunks.appendleft(oldest[excess:])
            self.notify()
        return await asyncio.shield(self._child_exit)

    def contents(self) -> str:
        return b"".join(self._chunks).decode(errors="replace")

    def screen(self) -> tuple[str, None, None, None]:
        tail: list[bytes] = []
        remaining = TERM_MAX_BYTES
        for chunk in reversed(self._chunks):
            tail.append(chunk[-remaining:])
            remaining -= len(tail[-1])
            if not remaining:
                break
        text = b"".join(reversed(tail)).decode(errors="replace")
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
        if self._windows is not None and self._windows.returncode is None:
            # Descendant processes may still own the output pipe.
            with suppress(OSError):
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/T",
                    "/F",
                    "/PID",
                    str(self._windows.pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    async with asyncio.timeout(2):
                        await killer.wait()
                except TimeoutError:
                    killer.kill()
                    await killer.wait()
            if self._windows.returncode is None:
                with suppress(ProcessLookupError):
                    self._windows.kill()
        elif self._windows is None and not self._child_exit.done():
            with suppress(ProcessLookupError):
                os.killpg(self._pid, signal.SIGKILL)
        self._stdin.close()
        try:
            async with asyncio.timeout(2):
                # Capture failures are reported by read/wait. Closing must
                # still reclaim the actual subprocess and unregister the ID.
                await asyncio.gather(
                    asyncio.shield(self.completion),
                    asyncio.shield(self._child_exit),
                    return_exceptions=True,
                )
        except TimeoutError:
            # An independently detached child can keep the write end open.
            # Release our read end even if EOF can never arrive.
            self.completion.cancel()
            transport = self._read_transport or getattr(
                self._windows, "_transport", None
            )
            if transport:
                transport.close()
            with suppress(asyncio.CancelledError):
                await self.completion
        finally:
            self._chunks.clear()
