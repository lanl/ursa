"""A persistent owner loop for terminal sessions shared across agent turns."""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import secrets
import threading
from pathlib import Path

from .base import TERM_MAX_SESSIONS, TerminalRead, TermSession
from .keys import TerminalKey
from .process import ProcessTerm


def _backend() -> type[TermSession]:
    name = os.environ.get("URSA_TERM_BACKEND", "auto").strip().lower()
    if name not in {"auto", "ghostty", "process"}:
        raise ValueError(
            "URSA_TERM_BACKEND must be one of: auto, ghostty, process"
        )
    if name != "process":
        try:
            from .ghostty import GhosttyTerm
        except (ImportError, OSError) as exc:
            if name == "ghostty":
                raise RuntimeError(
                    "Ghostty requires pyghostty and a Unix PTY"
                ) from exc
        else:
            return GhosttyTerm
    return ProcessTerm


class TermManager:
    def __init__(self):
        self._sessions: dict[str, TermSession] = {}
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        # All lifecycle mutations occur on the owner loop under this lock.
        self._lifecycle = asyncio.Lock()
        self._closing: asyncio.Task[None] | None = None

    @staticmethod
    def supports_screen() -> bool:
        return _backend() is not ProcessTerm

    @staticmethod
    def backend_status() -> str:
        try:
            name = _backend().__name__.removesuffix("Term")
        except (ValueError, RuntimeError) as exc:
            return f"Unavailable ({exc})"
        forced = (
            os.environ.get("URSA_TERM_BACKEND", "auto").strip().lower()
            != "auto"
        )
        return f"{name} (forced)" if forced else name

    def _submit(self, coroutine):
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(
                    target=self._loop.run_forever,
                    name="ursa-terminals",
                    daemon=True,
                ).start()
            loop = self._loop
        return asyncio.run_coroutine_threadsafe(coroutine, loop)

    def run_sync(self, coroutine):
        """Run a synchronous caller's tool operation on the persistent loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop is self._loop:
            coroutine.close()
            raise RuntimeError(
                "Cannot wait synchronously on the terminal owner loop"
            )
        future = self._submit(coroutine)
        try:
            return future.result()
        except BaseException:
            # A synchronous interrupt must interrupt a waiting/launching tool
            # even when no following agent turn ever uses the terminal manager.
            future.cancel()
            raise

    def ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._sessions)

    async def create(self, command: str, *, cwd: Path) -> TermSession:
        creation = self._submit(self._create(command, cwd))
        try:
            return await asyncio.shield(asyncio.wrap_future(creation))
        except asyncio.CancelledError:
            # The caller never received its ID. Reclaim any completed launch.
            def reclaim(future):
                if not future.cancelled() and future.exception() is None:
                    self._submit(
                        self._remove(future.result().term_id, missing_ok=True)
                    )

            creation.add_done_callback(reclaim)
            raise

    async def _create(self, command: str, cwd: Path) -> TermSession:
        if self._closing is not None:
            raise RuntimeError("Terminal manager is closing sessions")
        async with self._lifecycle:
            if len(self._sessions) >= TERM_MAX_SESSIONS:
                raise RuntimeError(
                    f"At most {TERM_MAX_SESSIONS} terminal sessions; close a session first"
                )
            while (term_id := secrets.token_hex(4)) in self._sessions:
                pass
            session = _backend()(term_id)
            await session.start(command, cwd)
            with self._lock:
                self._sessions[term_id] = session
            return session

    async def _operate(self, term_id, operation):
        session = self._sessions[term_id]
        if session.closed:
            raise KeyError(term_id)
        result = operation(session)
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def _call(self, term_id, operation):
        return await asyncio.wrap_future(
            self._submit(self._operate(term_id, operation))
        )

    async def contents(self, term_id: str) -> str:
        return await self._call(term_id, lambda s: s.contents())

    async def read(
        self,
        term_id: str,
        *,
        offset: int = 0,
        lines: int | None = None,
        until: str | None = None,
        timeout: float | None = None,
    ) -> TerminalRead:
        return await self._call(
            term_id,
            lambda s: s.read(
                offset=offset, lines=lines, until=until, timeout=timeout
            ),
        )

    async def styled_screen(self, term_id: str) -> str:
        return await self._call(term_id, lambda s: s.styled_screen())

    async def wait(self, term_id: str) -> int:
        return await self._call(term_id, lambda s: s.wait())

    async def send_bytes(self, term_id: str, data: bytes) -> None:
        await self._call(term_id, lambda s: s.send_bytes(data))

    async def send_key(self, term_id: str, key: TerminalKey) -> None:
        await self._call(term_id, lambda s: s.send_key(key))

    async def click(self, term_id: str, row: int, col: int) -> None:
        await self._call(term_id, lambda s: s.click(row, col))

    async def scroll(
        self, term_id: str, row: int, col: int, delta: int
    ) -> None:
        await self._call(term_id, lambda s: s.scroll(row, col, delta))

    async def resize(self, term_id: str, rows: int, cols: int) -> None:
        await self._call(term_id, lambda s: s.resize(rows, cols))

    async def remove(self, term_id: str) -> None:
        await asyncio.shield(
            asyncio.wrap_future(self._submit(self._remove(term_id)))
        )

    async def _remove(self, term_id: str, *, missing_ok: bool = False) -> None:
        async with self._lifecycle:
            if missing_ok and term_id not in self._sessions:
                return
            await self._close(term_id)

    async def _close(self, term_id: str) -> None:
        session = self._sessions[term_id]
        await session.close()
        with self._lock:
            del self._sessions[term_id]

    async def _close_all(self) -> None:
        if self._closing is not None:
            await asyncio.shield(self._closing)
            return
        self._closing = asyncio.current_task()
        try:
            async with self._lifecycle:
                ids = self.ids()
                results = await asyncio.gather(
                    *(self._close(term_id) for term_id in ids),
                    return_exceptions=True,
                )
        finally:
            self._closing = None
        for term_id, result in zip(ids, results, strict=True):
            if isinstance(result, BaseException):
                logging.error(
                    "Failed to close terminal %s", term_id, exc_info=result
                )

    async def close_all(self) -> None:
        """Close every session, logging individual failures for retry at exit."""
        if self._loop is not None:
            await asyncio.shield(
                asyncio.wrap_future(self._submit(self._close_all()))
            )

    def _at_exit(self) -> None:
        if self._loop is not None:
            self._submit(self._close_all()).result(timeout=5)


term_manager = TermManager()
atexit.register(term_manager._at_exit)
