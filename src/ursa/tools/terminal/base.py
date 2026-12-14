"""Session lifecycle and reads shared by the PTY and pipe-backed terminals."""

from __future__ import annotations

import asyncio
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypedDict

from .keys import TerminalKey, key_payload

TERM_TIMEOUT = float(os.getenv("URSA_TERM_TIMEOUT", "10"))
if not math.isfinite(TERM_TIMEOUT) or TERM_TIMEOUT <= 0:
    raise ValueError("URSA_TERM_TIMEOUT must be finite and positive")
TERM_MAX_BYTES = int(os.getenv("URSA_TERM_MAX_BYTES", "20000"))
TERM_MAX_LINES = int(os.getenv("URSA_TERM_MAX_LINES", "200"))
if TERM_MAX_BYTES <= 0 or TERM_MAX_LINES <= 0:
    raise ValueError("Terminal output limits must be positive")
TERM_MAX_SESSIONS = 16
TERM_ROWS, TERM_COLS = 40, 120


class TerminalRead(TypedDict):
    text: str
    cursor: tuple[int, int] | None
    rows: int | None
    cols: int | None
    exit_code: int | None
    reason: str


class TermSession(ABC):
    """All session operations run on the terminal manager's event loop."""

    def __init__(self, term_id: str):
        self.term_id = term_id
        self.changed = asyncio.Event()
        self.closed = False
        self.completion: asyncio.Task[int]

    @abstractmethod
    async def start(self, command: str, cwd: Path) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def send_bytes(self, data: bytes) -> None: ...

    @abstractmethod
    def contents(self) -> str: ...

    @abstractmethod
    def screen(
        self,
    ) -> tuple[str, tuple[int, int] | None, int | None, int | None]: ...

    def styled_screen(self) -> str:
        return self.screen()[0]

    def key_bytes(self, key: TerminalKey) -> bytes:
        return key_payload(key, enter=b"\n")

    async def send_key(self, key: TerminalKey) -> None:
        await self.send_bytes(self.key_bytes(key))

    async def click(self, row: int, col: int) -> None:
        raise NotImplementedError("Mouse input requires a Ghostty terminal")

    async def scroll(self, row: int, col: int, delta: int) -> None:
        raise NotImplementedError("Mouse input requires a Ghostty terminal")

    def resize(self, rows: int, cols: int) -> None:
        raise NotImplementedError("Resize requires a Ghostty terminal")

    def notify(self) -> None:
        # Broadcast to every current reader. Screen checks and waiter registration
        # run on this same loop, so output cannot arrive between those steps.
        self.changed.set()
        self.changed.clear()

    def finished(self, task: asyncio.Task[int]) -> None:
        if not task.cancelled():
            task.exception()
        self.notify()

    async def wait(self) -> int:
        return await asyncio.shield(self.completion)

    async def read(
        self,
        *,
        offset: int = 0,
        lines: int | None = None,
        until: str | None = None,
        timeout: float | None = None,
    ) -> TerminalRead:
        if offset < 0 or (lines is not None and lines <= 0):
            raise ValueError(
                "offset must be nonnegative and lines must be positive"
            )
        if until is not None and (not until or offset or lines is not None):
            raise ValueError(
                "until requires a nonempty literal and the current screen"
            )
        if timeout is not None and (
            until is None or not 0 <= timeout <= 10 * TERM_TIMEOUT
        ):
            raise ValueError(
                "timeout requires until and must be within the terminal wait limit"
            )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + (
            5 * TERM_TIMEOUT if timeout is None else timeout
        )
        while True:
            if self.closed:
                raise KeyError(self.term_id)
            text, cursor, rows, cols = self.screen()
            exit_code = (
                self.completion.result() if self.completion.done() else None
            )
            if until is not None and until in text:
                reason = "matched"
            elif exit_code is not None:
                reason = "exited"
            elif until is None:
                reason = "read"
            elif loop.time() >= deadline:
                reason = "timeout"
            else:
                try:
                    async with asyncio.timeout_at(deadline):
                        await self.changed.wait()
                except TimeoutError:
                    pass
                continue
            break

        if offset or lines is not None:
            history = self.contents().splitlines()
            end = max(0, len(history) - offset)
            start = max(0, end - min(lines or TERM_ROWS, TERM_MAX_LINES))
            text = (
                "\n".join(history[start:end])
                .encode()[-TERM_MAX_BYTES:]
                .decode(errors="ignore")
            )
        return TerminalRead(
            text=text,
            cursor=cursor,
            rows=rows,
            cols=cols,
            exit_code=exit_code,
            reason=reason,
        )
