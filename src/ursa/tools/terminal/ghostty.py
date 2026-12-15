"""A Unix PTY with Ghostty as the sole owner of screen and scrollback."""

from __future__ import annotations

import asyncio
import errno
import os
import pty
import shutil
import signal
import termios
from contextlib import suppress
from pathlib import Path

from pyghostty import Terminal
from pyghostty._ffi import check, ffi, lib
from pyghostty.core import init_sized, read_buf

from ursa.sandbox import BaseSandbox, LinuxBwrapSandbox

from .base import TERM_COLS, TERM_ROWS, TermSession
from .keys import TerminalKey, key_payload
from .posix import reap_group


class GhosttyTerm(TermSession):
    def __init__(self, term_id: str):
        super().__init__(term_id)
        self.vt = Terminal(cols=TERM_COLS, rows=TERM_ROWS, scrollback=2000)
        self.fd: int | None = None
        self.pid = 0
        self._output_done = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._writable: asyncio.Future[None] | None = None
        self._read_error: Exception | None = None
        self._replies = bytearray()
        self._reply_task: asyncio.Task[None] | None = None
        self.vt.on_reply(self._replies.extend)

    async def start(self, command: str, cwd: Path) -> None:
        shell = shutil.which("bash") or "/bin/bash"
        env = {**os.environ, "TERM": "xterm-256color"}
        fd, slave = pty.openpty()
        try:
            sandbox = await asyncio.to_thread(
                BaseSandbox._get_sandbox, cwd, tty=os.ttyname(slave)
            )
            argv = [*sandbox.argv_prefix, shell, "-c", command]
            termios.tcsetwinsize(slave, (TERM_ROWS, TERM_COLS))
            pid = os.fork()
            if pid == 0:
                try:
                    os.close(fd)
                    if isinstance(sandbox, LinuxBwrapSandbox):
                        # The shell inside bwrap's new session claims this PTY.
                        # Its supervisor must not receive foreground signals.
                        os.setsid()
                        for stream in (0, 1, 2):
                            os.dup2(slave, stream)
                        if slave > 2:
                            os.close(slave)
                    else:
                        os.login_tty(slave)
                    os.chdir(cwd)
                    os.execve(argv[0], argv, env)
                finally:
                    os._exit(127)
        except BaseException:
            os.close(fd)
            raise
        finally:
            os.close(slave)
        self.pid, self.fd = pid, fd
        self._child_exit = asyncio.create_task(reap_group(pid))
        self.completion = asyncio.create_task(self._wait_child())
        self.completion.add_done_callback(self.finished)
        try:
            os.set_blocking(fd, False)
            asyncio.get_running_loop().add_reader(fd, self._read_ready)
        except BaseException:
            await self.close()
            raise

    def _read_ready(self) -> None:
        assert self.fd is not None
        try:
            chunk = os.read(self.fd, 65536)
            if chunk:
                self.vt.feed(chunk)
                if self._replies:
                    if self._reply_task is None:
                        self._reply_task = asyncio.create_task(
                            self._flush_replies()
                        )
                    elif len(self._replies) > 65536:
                        # Apply backpressure to a program flooding terminal queries.
                        asyncio.get_running_loop().remove_reader(self.fd)
                self.notify()
                return
        except BlockingIOError:
            return
        except Exception as exc:
            if not (isinstance(exc, OSError) and exc.errno == errno.EIO):
                self._read_error = exc
        self._end_output()

    async def _flush_replies(self) -> None:
        """Return Ghostty's device and cursor reports to their requesting app."""
        try:
            while self._replies and self.fd is not None and not self.closed:
                replies = bytes(self._replies)
                self._replies.clear()
                await self.send_bytes(replies)
                if self.fd is not None:
                    asyncio.get_running_loop().add_reader(
                        self.fd, self._read_ready
                    )
        except (OSError, RuntimeError):
            # The child may exit between sending the query and reading its reply.
            pass
        finally:
            self._reply_task = None

    def _end_output(self) -> None:
        fd = self.fd
        if fd is not None:
            loop = asyncio.get_running_loop()
            loop.remove_reader(fd)
            loop.remove_writer(fd)
            self._wake_writer()
            os.close(fd)
            self.fd = None
        self._output_done.set()

    async def _wait_child(self) -> int:
        code = await self._child_exit
        await self._output_done.wait()
        if self._read_error:
            raise RuntimeError(
                "failed to read Ghostty terminal output"
            ) from self._read_error
        return code

    def _wake_writer(self) -> None:
        if self._writable is not None and not self._writable.done():
            self._writable.set_result(None)

    async def send_bytes(self, data: bytes) -> None:
        async with self._write_lock:
            view = memoryview(data)
            while view:
                if self.closed or self.fd is None:
                    raise RuntimeError("terminal session is not running")
                fd = self.fd
                try:
                    size = os.write(fd, view)
                    if not size:
                        raise RuntimeError("terminal session is not running")
                    view = view[size:]
                except BlockingIOError:
                    loop = asyncio.get_running_loop()
                    self._writable = loop.create_future()
                    loop.add_writer(fd, self._wake_writer)
                    try:
                        await self._writable
                    finally:
                        if self.fd == fd:
                            loop.remove_writer(fd)
                        self._writable = None

    def contents(self) -> str:
        return self.vt.contents()

    def screen(self) -> tuple[str, tuple[int, int], int, int]:
        col, row = self.vt.cursor
        cols, rows = self.vt.size
        return self.vt.text(), (row, col), rows, cols

    def styled_screen(self) -> str:
        # pyghostty exposes only plain selection text. The same native
        # formatter can emit SGR styling without inspecting individual cells.
        cols, rows = self.vt.size
        assert self.vt._t is not None
        selection = init_sized("GhosttySelection")
        selection.start = self.vt.ref(0, 0)[0]
        selection.end = self.vt.ref(cols - 1, rows - 1)[0]
        opts = init_sized("GhosttyFormatterTerminalOptions")
        opts.emit = lib.GHOSTTY_FORMATTER_FORMAT_VT
        opts.selection = selection
        opts.trim = True
        formatter = ffi.new("GhosttyFormatter*")
        check(
            lib.ghostty_formatter_terminal_new(
                ffi.NULL, formatter, self.vt._t[0], opts[0]
            ),
            "styled screen",
        )
        try:
            return read_buf(
                lambda buf, size, n: lib.ghostty_formatter_format_buf(
                    formatter[0], buf, size, n
                )
            )
        finally:
            lib.ghostty_formatter_free(formatter[0])

    def key_bytes(self, key: TerminalKey) -> bytes:
        return key_payload(key, enter=b"\r", application_cursor=self.vt.mode(1))

    def resize(self, rows: int, cols: int) -> None:
        if not (1 <= rows <= 512 and 1 <= cols <= 1024):
            raise ValueError(
                "terminal size must fit within 512 rows and 1024 columns"
            )
        if self.fd is not None:
            termios.tcsetwinsize(self.fd, (rows, cols))
        self.vt.resize(cols, rows)
        self.notify()

    async def click(self, row: int, col: int) -> None:
        payload = self._mouse_bytes(
            row, col, lib.GHOSTTY_MOUSE_BUTTON_LEFT, click=True
        )
        if payload:
            await self.send_bytes(payload)

    async def scroll(self, row: int, col: int, delta: int) -> None:
        if not 0 < abs(delta) <= 100:
            raise ValueError("wheel delta must be nonzero and at most 100")
        button = (
            lib.GHOSTTY_MOUSE_BUTTON_FIVE
            if delta > 0
            else lib.GHOSTTY_MOUSE_BUTTON_FOUR
        )
        payload = self._mouse_bytes(row, col, button)
        if payload:
            await self.send_bytes(payload * abs(delta))

    def _mouse_bytes(
        self, row: int, col: int, button: int, *, click: bool = False
    ) -> bytes:
        if self.fd is None:
            raise RuntimeError("terminal session is not running")
        cols, rows = self.vt.size
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError("mouse position is outside the terminal")
        assert self.vt._t is not None
        encoder = ffi.new("GhosttyMouseEncoder*")
        check(lib.ghostty_mouse_encoder_new(ffi.NULL, encoder), "mouse encoder")
        try:
            lib.ghostty_mouse_encoder_setopt_from_terminal(
                encoder[0], self.vt._t[0]
            )
            size = init_sized("GhosttyMouseEncoderSize")
            size.screen_width, size.screen_height = cols * 8, rows * 16
            size.cell_width, size.cell_height = 8, 16
            lib.ghostty_mouse_encoder_setopt(
                encoder[0], lib.GHOSTTY_MOUSE_ENCODER_OPT_SIZE, size
            )
            event = ffi.new("GhosttyMouseEvent*")
            check(lib.ghostty_mouse_event_new(ffi.NULL, event), "mouse event")
            try:
                position = ffi.new(
                    "GhosttyMousePosition*",
                    {"x": col * 8 + 4, "y": row * 16 + 8},
                )
                lib.ghostty_mouse_event_set_position(event[0], position[0])
                lib.ghostty_mouse_event_set_button(event[0], button)
                actions = [lib.GHOSTTY_MOUSE_ACTION_PRESS]
                if click:
                    actions.append(lib.GHOSTTY_MOUSE_ACTION_RELEASE)
                data = bytearray()
                for action in actions:
                    lib.ghostty_mouse_event_set_action(event[0], action)
                    # A mouse report is at most a handful of decimal coordinates.
                    buf, count = ffi.new("uint8_t[128]"), ffi.new("size_t*")
                    check(
                        lib.ghostty_mouse_encoder_encode(
                            encoder[0], event[0], buf, len(buf), count
                        ),
                        "mouse encode",
                    )
                    data.extend(ffi.buffer(buf, count[0])[:])
                return bytes(data)
            finally:
                lib.ghostty_mouse_event_free(event[0])
        finally:
            lib.ghostty_mouse_encoder_free(encoder[0])

    async def close(self) -> None:
        self.closed = True
        self.notify()
        if not self._child_exit.done():
            # An interactive shell may give its foreground program a separate
            # process group. Signal that group before closing the controlling PTY.
            if self.fd is not None:
                with suppress(OSError):
                    foreground = os.tcgetpgrp(self.fd)
                    if foreground > 0 and foreground != self.pid:
                        os.killpg(foreground, signal.SIGKILL)
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                # forkpty's child may not have established its group yet.
                with suppress(ProcessLookupError):
                    os.kill(self.pid, signal.SIGKILL)
        self._end_output()
        try:
            # Capture errors are delivered by wait/read. Cleanup still succeeds.
            await asyncio.gather(self.completion, return_exceptions=True)
        finally:
            self.vt.close()
