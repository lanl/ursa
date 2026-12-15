# ruff: noqa: TID251

"""Compact session summary linking terminal calls to the terminal browser."""

from collections.abc import Mapping
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.message import Message
from textual.widgets import Static

from ursa.cli.tui.event_cards.base import EventCard


class TermCard(EventCard):
    class ViewRequested(Message):
        def __init__(
            self, term_id: str | None, transcript: list[str] | None = None
        ) -> None:
            super().__init__()
            self.term_id = term_id
            self.transcript = transcript

    def __init__(self, term_id: str | None) -> None:
        super().__init__(f"term:{term_id or 'foreground'}", "Terminal")
        self.term_id = term_id
        self.transcript: list[str] | None = [] if term_id is None else None
        self.command = ""
        self._calls: set[object] = set()
        self._failures: set[object] = set()
        self._anonymous: dict[str, object] = {}
        self._last_error = ""

    @property
    def call_count(self) -> int:
        return len(self._calls)

    @property
    def error_count(self) -> int:
        return len(self._failures)

    def compose(self) -> ComposeResult:
        yield Static(classes="term-card-title", markup=False)
        yield Static(classes="term-card-command hidden", markup=False)
        yield Static(classes="term-card-error hidden", markup=False)
        yield Static("Click to view", classes="event-expand-hint")

    def record_call(self, tool: str, payload: Mapping[str, Any]) -> None:
        phase = payload.get("phase")
        run_id = payload.get("_run_id") or payload.get("tool_call_id")
        if run_id is None:
            # Pair start/end even for events without a callback run ID.
            run_id = self._anonymous.setdefault(tool, object())
            if phase != "start":
                self._anonymous.pop(tool)

        if tool == "term" and isinstance(cmd := payload.get("cmd"), str):
            self.command = cmd
        failed = phase == "error" or payload.get("status") == "error"
        if failed:
            self._failures.add(run_id)
            self._last_error = str(
                payload.get("error")
                or payload.get("result")
                or f"{tool} failed"
            )
        if self.transcript is not None and run_id not in self._calls:
            output = self._last_error if failed else payload.get("result", "")
            self.transcript.append(f"$ {self.command}\n{output}")
        self._calls.add(run_id)
        self.refresh_content()

    def refresh_content(self) -> None:
        if not self.is_mounted:
            return
        count = self.call_count
        title = f"Terminal {self.term_id}" if self.term_id else "Terminal"
        title += f" · {count} {'call' if count == 1 else 'calls'}"
        if self.error_count:
            title += f" · {self.error_count} failed"
        self.query_one(".term-card-title", Static).update(title)
        for selector, value in (
            (".term-card-command", self.command),
            (".term-card-error", self._last_error),
        ):
            line = self.query_one(selector, Static)
            line.set_class(not value, "hidden")
            line.update(" ".join(value.splitlines()))

    def set_expanded(self, expanded: bool) -> None:
        """Session details open in the browser."""

    def _update_expand_hint(self) -> None:
        """The browser link remains visible at every detail level."""

    def on_click(self, event: events.Click) -> None:
        event.stop()
        event.prevent_default()
        self.post_message(self.ViewRequested(self.term_id, self.transcript))
