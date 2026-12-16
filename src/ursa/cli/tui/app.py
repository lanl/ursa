# ruff: noqa: TID251

"""Textual front end for URSA's human-in-the-loop runner."""

from __future__ import annotations

import asyncio
import colorsys
import logging
import os
import re
import sys
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from enum import Enum
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, SecretStr
from rich.console import Console
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.logging import TextualHandler
from textual.widget import Widget
from textual.widgets import Static, TextArea

from ursa.cli.callbacks import AgentLogEventHandler
from ursa.cli.config import config_file_value
from ursa.cli.tui.agent_info import load_agent_details
from ursa.cli.tui.event_cards import (
    AgentToolCard,
    CoordinationCard,
    EventCard,
    TermCard,
)
from ursa.cli.tui.event_cards.card_store import CardStore
from ursa.cli.tui.event_cards.card_stream import CardStream
from ursa.cli.tui.event_cards.card_viewport import CardViewport
from ursa.cli.tui.event_handler import TextualEventHandler
from ursa.cli.tui.helpers import (
    COMMAND_CHOICES,
    TokenUsage,
    _route_prompt,
)
from ursa.cli.tui.message_store import MessageStore
from ursa.cli.tui.themes import AVAILABLE_THEMES
from ursa.cli.tui.turn import Turn
from ursa.cli.tui.widgets import (
    AgentsScreen,
    HierarchyMessageCard,
    HierarchyTreeRow,
    HotlistScreen,
    InformationScreen,
    MessageCard,
    MessagesScreen,
    ModelScreen,
    ModelSelection,
    PromptArea,
    QueuedMessage,
    TermsScreen,
    ThemeScreen,
    ToolMessage,
    WelcomeBanner,
)
from ursa.runtime import AgentRuntime
from ursa.security import group_agents_dir
from ursa.util import crossplatform
from ursa.util import mcp as ursa_mcp
from ursa.util.model_context import (
    model_context_window,
    summarization_threshold,
)
from ursa.util.secrets import unlock_keychain
from ursa.util.tqdm_lock import install_thread_only_tqdm_lock


def _config_yaml_value(value: Any) -> Any:
    """Convert resolved config values to safe, YAML-serializable values."""
    if isinstance(value, SecretStr):
        return str(value)
    if isinstance(value, BaseModel):
        return _config_yaml_value(
            value.model_dump(mode="python", context={"include_defaults": True})
        )
    if is_dataclass(value) and not isinstance(value, type):
        return _config_yaml_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _config_yaml_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_config_yaml_value(item) for item in value]
    if isinstance(value, (Path, Enum)):
        return str(value.value if isinstance(value, Enum) else value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {
            key: _config_yaml_value(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


class ConversationScroll(VerticalScroll):
    """Conversation viewport that reports user-initiated anchor releases."""

    def __init__(
        self,
        *children: Widget,
        on_release: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        self._on_release = on_release
        super().__init__(*children, **kwargs)

    def release_anchor(self) -> None:
        super().release_anchor()
        self._on_release()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        viewport = getattr(self.app, "card_viewport", None)
        if viewport is not None:
            viewport.scrolled(old_value, new_value)

    def _page_at_edge(self, direction: int) -> bool:
        viewport = getattr(self.app, "card_viewport", None)
        if viewport is None:
            return False
        if (direction < 0 and self.scroll_y == 0 and viewport.has_older) or (
            direction > 0
            and self.scroll_y >= self.max_scroll_y
            and viewport.has_newer
        ):
            self.release_anchor()
            viewport.schedule_page(direction)
            return True
        return False

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        at_top = self.scroll_y == 0
        super()._on_mouse_scroll_up(event)
        viewport = getattr(self.app, "card_viewport", None)
        if (
            at_top
            and not (event.ctrl or event.shift)
            and viewport is not None
            and viewport.has_older
        ):
            self.release_anchor()
            viewport.schedule_page(-1)
            event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        viewport = getattr(self.app, "card_viewport", None)
        if (
            self.scroll_y == 0
            and not (event.ctrl or event.shift)
            and viewport is not None
            and viewport.has_older
        ):
            self.release_anchor()
            viewport.schedule_page(-1)
            event.stop()

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        at_bottom = self.scroll_y >= self.max_scroll_y
        super()._on_mouse_scroll_down(event)
        viewport = getattr(self.app, "card_viewport", None)
        if (
            at_bottom
            and not (event.ctrl or event.shift)
            and viewport is not None
            and viewport.has_newer
        ):
            self.release_anchor()
            viewport.schedule_page(1)
            event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        viewport = getattr(self.app, "card_viewport", None)
        if (
            self.scroll_y >= self.max_scroll_y
            and not (event.ctrl or event.shift)
            and viewport is not None
            and viewport.has_newer
        ):
            self.release_anchor()
            viewport.schedule_page(1)
            event.stop()

    def action_scroll_up(self) -> None:
        if not self._page_at_edge(-1):
            super().action_scroll_up()

    def action_scroll_down(self) -> None:
        if not self._page_at_edge(1):
            super().action_scroll_down()

    def action_page_up(self) -> None:
        if not self._page_at_edge(-1):
            super().action_page_up()

    def action_page_down(self) -> None:
        if not self._page_at_edge(1):
            super().action_page_down()

    def action_scroll_home(self) -> None:
        viewport = getattr(self.app, "card_viewport", None)
        if viewport is not None and viewport.records:
            self.run_worker(viewport.home(), group="card-viewport")
        else:
            super().action_scroll_home()

    def action_scroll_end(self) -> None:
        viewport = getattr(self.app, "card_viewport", None)
        if viewport is not None and viewport.records:
            self.run_worker(viewport.end(), group="card-viewport")
        else:
            super().action_scroll_end()


class UrsaTextualApp(App[None]):
    """Full-screen URSA chat application."""

    TITLE = "URSA"
    SUB_TITLE = "Textual Agent Runtime"
    BINDINGS: ClassVar = [
        Binding(
            "ctrl+c",
            "cancel_agent",
            "Cancel the active agent",
            show=False,
        ),
        Binding(
            "super+c,ctrl+shift+c",
            "copy_text",
            "Copy selected text",
            show=True,
            priority=True,
        ),
        Binding(
            "ctrl+d",
            "hard_quit",
            "Abruptly quit URSA",
            show=False,
            priority=True,
        ),
        Binding(
            "ctrl+o", "toggle_card_details", "Toggle card details", show=True
        ),
        Binding(
            "ctrl+l", "clear_conversation", "Clear conversation", show=True
        ),
        Binding("ctrl+q", "quit", "Quit gracefully", show=True, priority=True),
        Binding(
            "alt+up",
            "previous_turn_marker",
            "Previous turn marker",
            show=False,
            priority=True,
        ),
        Binding(
            "alt+down",
            "next_turn_marker",
            "Next turn marker",
            show=False,
            priority=True,
        ),
    ]
    CSS_PATH = Path(__file__).with_name("app.tcss")

    def __init__(self, runtime: AgentRuntime) -> None:
        super().__init__()
        self.kitty_keyboard_expected = crossplatform.expects_kitty_keyboard()
        for theme in AVAILABLE_THEMES:
            self.register_theme(theme)
        self.theme = AVAILABLE_THEMES[0].name
        self.runtime = runtime
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.card_details_expanded = False
        self.current_turn: Turn | None = None
        self.current_stream: CardStream | None = None
        self.card_store: CardStore | None = None
        self.card_viewport: CardViewport | None = None
        self._turn_streams: dict[int, CardStream] = {}
        self._live_turns: set[int] = set()
        self._hotlist_open = False
        self._hotlist_origin: tuple[str, tuple[int, int]] | None = None
        self._ui_thread_id: int | None = None
        self._turn_navigation_marker: Widget | None = None
        self._active_agent_name: str | None = None
        self._quit_after_turn = False
        self._active_agent_runs = 0
        self._active_agent_path: str | None = None
        self._view_agent_path: str | None = None
        self._agent_turns: dict[str, Turn] = {}
        # A new progress Turn is mounted for each delegated run. Keep usage
        # separately so the status hierarchy represents the agent's whole
        # lifetime rather than only its most recent Turn.
        self._agent_token_usage: dict[str, TokenUsage] = {}
        self._agent_last_activity: dict[str, str] = {}
        database = (
            group_agents_dir(runtime.group)
            / runtime.agent_name
            / "db"
            / "checkpointer.db"
            if runtime.agent_name
            else Path(runtime.workspace) / "graph_store.sqlite"
        )
        self.message_store = MessageStore(
            database, getattr(runtime.config, "thread_id", None) or "ursa"
        )
        self._agent_colors: dict[str, str] = {}
        self._agent_turn_lock = asyncio.Lock()
        self._message_mode = False
        self._conversation_anchor_started = False
        self._conversation_anchor_transition = False
        self._conversation_anchor_generation = 0

    def compose(self) -> ComposeResult:
        yield ConversationScroll(
            WelcomeBanner(self.runtime),
            id="conversation",
            on_release=self._cancel_conversation_anchor_transition,
        )
        yield VerticalScroll(id="queued-messages", classes="hidden")
        yield PromptArea()
        yield Static(id="status")

    async def on_mount(self) -> None:
        self._ui_thread_id = threading.get_ident()
        database = getattr(self.runtime, "card_database_path", None)
        if database is None:
            database = self.message_store.path
            if (
                Path(database).parent.resolve()
                == Path(self.runtime.workspace).resolve()
            ):
                database = (
                    Path(self.runtime.workspace) / ".ursa" / "tui-cards.sqlite"
                )
        self.card_store = await asyncio.to_thread(
            CardStore,
            database,
            getattr(self.runtime.config, "thread_id", None) or "ursa",
        )
        self.card_viewport = CardViewport(self, self.card_store)
        state = await asyncio.to_thread(self.card_store.state)
        self.card_viewport.floor = state.get("floor", 0)
        self.card_viewport.expansion_generation = state.get(
            "expansion_generation", 0
        )
        self.card_details_expanded = state.get("expanded", False)
        if state.get("theme") in {theme.name for theme in AVAILABLE_THEMES}:
            self.theme = state["theme"]
        for name in (
            "total_tokens",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
        ):
            setattr(self, name, state.get(name, 0))
        if not state.get("follow_tail", True) and state.get("position"):
            self.card_viewport.follow_tail = False
            self._conversation_anchor_started = True
            await self.card_viewport.refresh(after=state["position"] - 1)
        else:
            await self.card_viewport.refresh()
        self.query_one(PromptArea).prompt_history = await asyncio.to_thread(
            self.card_store.prompts
        )
        self.set_interval(0.25, self._expire_card_groups)
        self._update_status("ready")
        self.query_one(PromptArea).focus()

    async def _expire_card_groups(self) -> None:
        if self._exit or self.card_viewport is None:
            return
        streams = set(self._turn_streams.values())
        for stream in streams:
            if not stream.finished and stream.groups:
                await stream.expire()

    def copy_to_clipboard(self, text: str) -> None:
        """Copy text using a platform clipboard tool, falling back to OSC52."""
        self._clipboard = text
        if not crossplatform.copy_to_clipboard(text):
            super().copy_to_clipboard(text)

    def action_copy_text(self) -> None:
        """Copy from the focused editor or the current screen selection."""
        focused = self.focused
        if isinstance(focused, TextArea) and focused.selected_text:
            focused.action_copy()
        else:
            self.screen.action_copy_text()

    def on_resize(self) -> None:
        self.call_after_refresh(self._resize_prompt, self.query_one(PromptArea))
        self.call_after_refresh(self._anchor_conversation_if_overflowing)
        if self.card_viewport is not None and self.current_turn is None:
            self.card_viewport.request_refresh()

    async def on_unmount(self) -> None:
        """Release runtime resources on every graceful Textual shutdown."""
        if self.card_viewport is not None:
            self.card_viewport.closed = True
        try:
            await self.runtime.aclose()
        finally:
            if self.card_store is not None:
                try:
                    await self._save_card_state()
                finally:
                    await asyncio.to_thread(self.card_store.close)
                    self.card_store = None

    async def _save_card_state(self) -> None:
        if self.card_store is not None and self.card_viewport is not None:
            await asyncio.to_thread(
                self.card_store.save_state,
                expanded=self.card_details_expanded,
                total_tokens=self.total_tokens,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                cached_tokens=self.cached_tokens,
                theme=self.theme,
                follow_tail=self.card_viewport.follow_tail,
                position=self.card_viewport.resume_position,
                expansion_generation=self.card_viewport.expansion_generation,
            )

    @property
    def is_ui_thread(self) -> bool:
        return threading.get_ident() == self._ui_thread_id

    @property
    def preferred_newline_key(self) -> str:
        """Return the newline chord most likely to work in this terminal."""
        return "shift+enter" if self.kitty_keyboard_expected else "ctrl+j"

    def _update_status(self, state: str) -> None:
        items = [
            self.runtime.config.llm_model.pretty_repr(short=True),
            f"{self.total_tokens:,} tokens",
        ]
        if agent_name := self.runtime.config.agent_name:
            items.append(f"agent {agent_name}")
        if self._active_agent_path:
            items.append(self._active_agent_path)
        items.append(state)
        # The agent worker's tail can run while teardown is pruning the
        # tree; a bare query here crashes the worker and surfaces as
        # WorkerFailed at run_test exit.
        status = self.query("#status")
        if not status:
            return
        status.first(Static).update(Text("  •  ".join(items)))

    def add_tokens(self, usage: TokenUsage) -> None:
        self.total_tokens += usage.total_tokens
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cached_tokens += usage.cached_tokens
        self._update_status("working")

    async def add_turn_event(
        self,
        turn: Turn,
        data: Mapping[str, Any],
    ) -> None:
        """Add an event without disturbing a user who has scrolled up."""
        await turn.event(data)
        self.call_after_refresh(self._anchor_conversation_if_overflowing)

    async def _turn_for_agent(
        self,
        agent_path: str | None,
        fallback: Turn | None = None,
    ) -> Turn:
        """Return the live progress turn for one hierarchy member."""
        if not agent_path:
            if fallback is None:
                raise RuntimeError("An agent path or fallback turn is required")
            return fallback
        async with self._agent_turn_lock:
            if fallback is not None and fallback.agent_path in {
                None,
                agent_path,
            }:
                self._associate_turn_with_agent(fallback, agent_path)
                if self._active_agent_path is None:
                    self._active_agent_path = agent_path
                self._apply_agent_turn_visibility()
                return fallback
            if existing := self._agent_turns.get(agent_path):
                return existing
            return await self._mount_agent_activity(agent_path)

    async def add_agent_event(
        self,
        fallback: Turn,
        agent_path: str | None,
        data: Mapping[str, Any],
    ) -> None:
        turn = await self._turn_for_agent(agent_path, fallback)
        self._record_turn_activity(
            turn,
            agent_path or turn.agent_path,
            self._event_activity(data),
        )
        if stream := self._turn_streams.get(id(fallback)):
            await stream.event(dict(data))
        await self.add_turn_event(turn, data)

    async def update_agent_activity(
        self,
        fallback: Turn,
        agent_path: str | None,
        message: str,
    ) -> None:
        turn = await self._turn_for_agent(agent_path, fallback)
        self._record_turn_activity(turn, agent_path or turn.agent_path, message)
        turn.update_activity(message)
        if stream := self._turn_streams.get(id(fallback)):
            stream.update_activity(message)

    async def add_agent_tokens(
        self,
        fallback: Turn,
        agent_path: str | None,
        usage: TokenUsage,
    ) -> None:
        turn = await self._turn_for_agent(agent_path, fallback)
        turn.add_tokens(usage)
        if stream := self._turn_streams.get(id(fallback)):
            stream.add_tokens(usage.total_tokens)
        if path := agent_path or turn.agent_path:
            self._associate_turn_with_agent(turn, path)
        self.add_tokens(usage)

    def _associate_turn_with_agent(self, turn: Turn, agent_path: str) -> None:
        """Bind a turn to a path and transfer any previously unowned usage."""
        turn.agent_path = agent_path
        self._agent_turns[agent_path] = turn
        usage = turn.take_unattributed_token_usage()
        if usage != TokenUsage():
            self._agent_token_usage[agent_path] = (
                self._agent_token_usage.get(agent_path, TokenUsage()) + usage
            )
        self._record_agent_activity(agent_path, turn.last_activity)

    async def start_agent_activity(
        self,
        agent_path: str,
        *,
        message_id: str | None = None,
    ) -> Turn:
        async with self._agent_turn_lock:
            existing = self._agent_turns.get(agent_path)
            if (
                existing is not None
                and existing.progress_only
                and not existing.activity_finished
                and existing.delegated_message_id is None
            ):
                existing.delegated_message_id = message_id
                existing.update_activity("Working…")
                return existing
            return await self._mount_agent_activity(agent_path, message_id)

    async def _mount_agent_activity(
        self, agent_path: str, message_id: str | None = None
    ) -> Turn:
        """Mount a new progress turn while the caller holds the turn lock."""
        turn = Turn(
            "",
            self.runtime.workspace,
            agent_path=agent_path,
            progress_only=True,
        )
        turn.delegated_message_id = message_id
        self._agent_turns[agent_path] = turn
        conversation = self.query_one("#conversation", VerticalScroll)
        await conversation.mount(turn)
        self._live_turns.add(id(turn))
        turn.set_card_details_expanded(self.card_details_expanded)
        self._apply_agent_turn_visibility()
        return turn

    async def finish_agent_activity(
        self,
        fallback: Turn,
        agent_path: str,
        *,
        succeeded: bool,
        turn: Turn | None = None,
    ) -> None:
        if turn is None:
            turn = await self._turn_for_agent(agent_path, fallback)
        if not succeeded:
            self._record_agent_activity(agent_path, "Failed")
        turn.finish_activity(succeeded=succeeded)

    def _record_agent_activity(
        self, agent_path: str | None, activity: str | None
    ) -> None:
        """Retain the compact latest action displayed in `/status`."""
        if agent_path and activity and activity.strip():
            self._agent_last_activity[agent_path] = activity.strip()

    def _record_turn_activity(
        self,
        turn: Turn,
        agent_path: str | None,
        activity: str | None,
    ) -> None:
        """Retain activity on the turn until its hierarchy path is known."""
        if activity and activity.strip():
            turn.last_activity = activity.strip()
            self._record_agent_activity(agent_path, turn.last_activity)

    @staticmethod
    def _event_activity(data: Mapping[str, Any]) -> str | None:
        """Normalize heterogeneous callbacks into one activity vocabulary."""

        def clean(value: Any) -> str:
            return " ".join(str(value).split())

        if tool := clean(data.get("tool") or ""):
            tool = tool.replace("_", " ")
            phase = clean(data.get("phase") or "start").casefold()
            verb = {
                "start": "Running",
                "working": "Running",
                "end": "Finished",
                "error": "Failed",
            }.get(phase, phase.title())
            return f"{verb} {tool}"
        for key in (
            "reasoning_content",
            "reasoning_summary",
            "reasoning",
            "thinking",
        ):
            value = data.get(key)
            if value:
                return f"Thinking: {clean(value)}"
        if message := clean(data.get("message") or ""):
            return message
        if stage := clean(data.get("stage") or ""):
            return stage.replace("_", " ").capitalize()
        return None

    def _apply_agent_turn_visibility(self) -> None:
        selected = self._view_agent_path or self._active_agent_path
        if selected is None and self._active_agent_runs:
            # A newly launched hierarchy is rooted at ``root`` even before
            # the runtime has published its active path. Keep detailed child
            # progress hidden behind the root's agent-tool cards until the
            # user explicitly selects that child with `/subagents`.
            selected = "root"
        if selected is None:
            return
        for turn in self.query(Turn):
            if turn.agent_path is not None:
                turn.set_class(turn.agent_path != selected, "hidden")

    def _anchor_conversation_if_overflowing(self) -> None:
        """Smoothly reach the bottom, then follow subsequent content."""
        conversation = self.query_one("#conversation", VerticalScroll)
        if (
            not self._conversation_anchor_started
            and conversation.max_scroll_y > 0
        ):
            self._conversation_anchor_started = True
            self._conversation_anchor_transition = True
            self._conversation_anchor_generation += 1
            generation = self._conversation_anchor_generation
            # Start the animation now rather than after the next refresh:
            # a user scroll landing in that gap could not stop an animation
            # that had not begun, and the late-starting animation then
            # overrode the user's position.
            conversation.scroll_end(
                animate=True,
                duration=0.15,
                immediate=True,
                on_complete=lambda: self._finish_conversation_anchor(
                    generation
                ),
            )

    def _cancel_conversation_anchor_transition(self) -> None:
        """Invalidate a pending anchor when scrolling interrupts it."""
        if self._conversation_anchor_transition:
            self._conversation_anchor_transition = False
            self._conversation_anchor_generation += 1
        if self.card_viewport is not None:
            self.card_viewport.follow_tail = False

    def _finish_conversation_anchor(self, generation: int) -> None:
        """Anchor only if the initiating transition is still current."""
        if generation != self._conversation_anchor_generation:
            return
        self._conversation_anchor_transition = False
        self.query_one("#conversation", VerticalScroll).anchor()

    def _reset_conversation_auto_follow(
        self, conversation: VerticalScroll
    ) -> None:
        """Invalidate pending work and allow a fresh anchor transition."""
        self._conversation_anchor_generation += 1
        self._conversation_anchor_transition = False
        self._conversation_anchor_started = False
        conversation.anchor(False)

    @on(PromptArea.Submitted)
    async def submit_prompt(self, event: PromptArea.Submitted) -> None:
        prompt_widget = self.query_one(PromptArea)
        prompt_widget.load_text("")
        if self._message_mode:
            if self._active_agent_path is None:
                self._active_agent_path = self.runtime.active_agent_path
            await self._start_agent_message(event.text)
            return
        if self._active_agent_path and not event.text.startswith("#"):
            await self._start_agent_message(event.text)
            return
        await self._start_agent_turn(event.text)

    async def _mount_turn(self, prompt: str) -> Turn:
        await self._archive_live_turns()
        turn = Turn(prompt, self.runtime.workspace)
        stream = await self._start_card_stream(prompt)
        if stream is not None:
            self._turn_streams[id(turn)] = stream
            self.current_stream = stream
            turn.turn_id = stream.turn_id
        await self._mount_existing_turn(turn)
        return turn

    async def _start_card_stream(self, prompt: str) -> CardStream | None:
        if self.card_store is None:
            return None
        stream = CardStream(self.card_store, self.runtime.workspace, prompt)
        await stream.start()
        return stream

    async def _archive_live_turns(self) -> None:
        """Replace completed live turns with their durable card projection."""
        if self._active_agent_runs or self.card_viewport is None:
            return
        live_turns = [
            turn for turn in self.query(Turn) if id(turn) in self._live_turns
        ]
        live_ids = {id(turn) for turn in live_turns}
        for turn in live_turns:
            await turn.remove()
        for agent_path, turn in list(self._agent_turns.items()):
            if id(turn) in live_ids:
                self._agent_turns.pop(agent_path)
        self._live_turns.clear()
        self._turn_streams.clear()
        self.current_turn = None
        self.current_stream = None
        await self.card_viewport.refresh()

    async def _mount_existing_turn(self, turn: Turn) -> None:
        conversation = self.query_one("#conversation", VerticalScroll)
        self._reset_conversation_auto_follow(conversation)
        await conversation.mount(turn)
        self._live_turns.add(id(turn))
        self.call_after_refresh(self._anchor_conversation_if_overflowing)
        turn.set_card_details_expanded(self.card_details_expanded)
        if turn.agent_path is not None:
            self._associate_turn_with_agent(turn, turn.agent_path)
        self._apply_agent_turn_visibility()
        self.current_turn = turn
        self._turn_navigation_marker = turn.query_one(".events")
        self._update_status("working")

    async def _queue_message(self, prompt: str) -> tuple[Turn, QueuedMessage]:
        turn = Turn(
            prompt,
            self.runtime.workspace,
            agent_path=self._active_agent_path,
        )
        queued = QueuedMessage(prompt, self._active_agent_path)
        stream = await self._start_card_stream(prompt)
        if stream is not None:
            self._turn_streams[id(turn)] = stream
            self.current_stream = stream
            turn.turn_id = stream.turn_id
        container = self.query_one("#queued-messages", VerticalScroll)
        container.remove_class("hidden")
        await container.mount(queued)
        return turn, queued

    async def _promote_queued_message(
        self, turn: Turn, queued: QueuedMessage
    ) -> None:
        async with self._agent_turn_lock:
            if self._exit or turn.is_mounted:
                return
            container = self.query_one("#queued-messages", VerticalScroll)
            if queued.is_mounted:
                await queued.remove()
            if not list(container.children):
                container.add_class("hidden")
            await self._mount_existing_turn(turn)

    async def _start_agent_turn(self, prompt: str) -> None:
        turn = await self._mount_turn(prompt)
        prompt_widget = self.query_one(PromptArea)
        self._active_agent_path = None
        self._view_agent_path = "root"
        self._apply_agent_turn_visibility()
        self._message_mode = True
        prompt_widget.placeholder = "Message active agent… Enter queues"
        prompt_widget.focus()
        self._active_agent_runs += 1
        self.run_worker(
            self._run_agent(turn, prompt), exclusive=False, group="agent"
        )

    async def _start_agent_message(self, prompt: str) -> None:
        turn, queued = await self._queue_message(prompt)
        self._active_agent_runs += 1
        self._message_mode = True
        self.query_one(PromptArea).focus()
        self.run_worker(
            self._run_agent(turn, prompt, queued=queued),
            exclusive=False,
            group="agent",
        )

    async def _run_agent(
        self,
        turn: Turn,
        prompt: str,
        *,
        queued: QueuedMessage | None = None,
    ) -> None:
        if queued is None:
            name, prompt = self._route_prompt(prompt)
            self._active_agent_name = name
        handler = TextualEventHandler(self, turn)
        succeeded = True

        try:
            if queued is None:
                response = await self.runtime.run_agent(
                    name, prompt, callbacks=[handler]
                )
            else:

                async def on_start(_message: Any = None) -> None:
                    await self._promote_queued_message(turn, queued)

                if not self._active_agent_path:
                    self._active_agent_path = (
                        await self.runtime.wait_for_active_agent()
                    )
                turn.agent_path = self._active_agent_path
                queued.set_target(self._active_agent_path)
                response = await self.runtime.run_active_agent(
                    self._active_agent_path,
                    prompt,
                    callbacks=[handler],
                    on_start=on_start,
                )
        except Exception as exc:
            succeeded = False
            if stream := self._turn_streams.get(id(turn)):
                await stream.add_exception(
                    exc, "".join(traceback.format_exception(exc))
                )
            if queued is None or turn.is_mounted:
                await turn.add_exception(
                    exc, "".join(traceback.format_exception(exc))
                )
            response = f"**Agent failed:** `{type(exc).__name__}: {exc}`"
        finally:
            if queued is None and self._active_agent_name == name:
                self._active_agent_name = None
        if queued is None and (active_path := self.runtime.active_agent_path):
            self._active_agent_path = active_path
            self._associate_turn_with_agent(turn, active_path)
        await self._finish_agent_run(
            turn,
            response,
            succeeded=succeeded,
            queued=queued,
        )

    async def _finish_agent_run(
        self,
        turn: Turn,
        response: str | None,
        *,
        succeeded: bool,
        queued: QueuedMessage | None = None,
    ) -> None:
        self._active_agent_runs = max(0, self._active_agent_runs - 1)
        stream = self._turn_streams.get(id(turn))
        if stream is not None and not stream.finished:
            await stream.finish(response or "", succeeded=succeeded)
        if self._exit:
            return
        if not turn.is_mounted:
            if queued is not None and queued.is_mounted:
                queued.mark_failed(response or "Message was delivered.")
            self._settle_prompt_after_run()
            return
        if not succeeded and turn.agent_path:
            self._record_agent_activity(turn.agent_path, "Failed")
        turn.finish_activity(succeeded=succeeded)
        if response is not None:
            # A wait tool can consume follow-ups during the original run.
            # Keep its reply after those accepted inputs in the conversation.
            async with self._agent_turn_lock:
                response_turn = turn
                if turn.agent_path is not None:
                    for candidate in self.query(Turn):
                        if (
                            candidate.agent_path == turn.agent_path
                            and not candidate.progress_only
                        ):
                            response_turn = candidate
                await response_turn.add_response(response)
                self.call_after_refresh(
                    self._anchor_conversation_if_overflowing
                )
                self._turn_navigation_marker = list(
                    response_turn.query(MessageCard)
                )[-1]
        self._settle_prompt_after_run()

    def _settle_prompt_after_run(self) -> None:
        prompt_widget = self.query_one(PromptArea)
        prompt_widget.disabled = False
        prompt_widget.focus()
        if not self._active_agent_runs:
            self._message_mode = False
            prompt_widget.placeholder = "Ask URSA…"
        self._update_status("working" if self._active_agent_runs else "ready")
        if self._quit_after_turn and not self._active_agent_runs:
            self.exit()

    def _route_prompt(self, prompt: str) -> tuple[str, str]:
        return _route_prompt(self.runtime, prompt)

    def action_cancel_agent(self) -> None:
        """Terminate the active managed process at its last state boundary."""
        name = self._active_agent_name
        kill_agent = getattr(self.runtime, "kill_agent", None)
        if not self._active_agent_runs or name is None:
            return
        if not callable(kill_agent):
            self.notify(
                "Active-turn cancellation is not supported by this runtime. "
                "Press Ctrl+D to quit URSA.",
                title="Turn is still running",
                severity="warning",
            )
            return

        async def cancel() -> None:
            await kill_agent(name)
            self.notify(
                f"Stopped {name} at its last committed state.",
                title="Agent stopped",
                severity="warning",
            )

        self.run_worker(cancel(), group="agent-control", exclusive=True)

    def action_hard_quit(self) -> None:
        """Abruptly terminate URSA without waiting for active work."""
        self.exit(130)

    def action_quit(self) -> None:
        """Quit after the active turn, or immediately when idle."""
        if self._active_agent_runs:
            self._quit_after_turn = True
            self.notify(
                "URSA will quit when the active turn finishes. "
                "Press Ctrl+D to quit immediately.",
                title="Waiting for active turn",
                severity="information",
            )
            return
        self.exit()

    @on(TextArea.Changed, "#prompt")
    def prompt_changed(self, event: TextArea.Changed) -> None:
        """Resize for all edits without treating programmatic edits as macros."""
        prompt = event.text_area
        self.call_after_refresh(self._resize_prompt, prompt)

    @on(PromptArea.MacroTyped)
    def macro_typed(self, event: PromptArea.MacroTyped) -> None:
        """Open a picker only for a macro character typed by the user."""
        if self._hotlist_open:
            return
        row, column = event.location
        if event.trigger == "/" and (row, column) != (0, 0):
            return
        self._hotlist_origin = (event.trigger, event.location)
        self._hotlist_open = True
        self.call_after_refresh(self._open_hotlist, event.trigger)

    def _resize_prompt(self, prompt: TextArea) -> None:
        """Fit the prompt to its visual lines within 30% of the terminal."""
        max_content_height = ceil(self.size.height * 0.3)
        content_height = min(
            max_content_height, max(1, prompt.virtual_size.height)
        )
        prompt.styles.height = content_height + 2

    def _open_hotlist(self, trigger: str) -> None:
        candidates = self._hotlist_candidates(trigger)
        title = {
            "#": "Agents",
            "@": "Workspace paths",
            "/": "Commands",
        }[trigger]
        self.push_screen(
            HotlistScreen(title, candidates),
            callback=lambda choice: self._insert_hotlist_choice(
                trigger, choice
            ),
        )

    def _insert_hotlist_choice(self, trigger: str, choice: str | None) -> None:
        prompt = self.query_one(PromptArea)
        origin = self._hotlist_origin
        if trigger == "/":
            self._hotlist_open = False
            self._hotlist_origin = None
            if choice:
                if origin is not None:
                    _, start = origin
                    prompt.replace("", start, (start[0], start[1] + 1))
                self.call_after_refresh(
                    self._show_command, choice.split(" — ", 1)[0]
                )
            else:
                prompt.focus()
            return
        if trigger == "#":
            self._insert_agent_choice(choice)
            return
        if choice and origin is not None:
            _, start = origin
            prompt.replace(
                f"{trigger}{choice} ",
                start,
                (start[0], start[1] + 1),
            )
        self._hotlist_open = False
        self._hotlist_origin = None
        prompt.focus()

    @staticmethod
    def _cursor_offset(text: str, location: tuple[int, int]) -> int:
        row, column = location
        lines = text.split("\n")
        return sum(len(line) + 1 for line in lines[:row]) + column

    @staticmethod
    def _offset_location(text: str, offset: int) -> tuple[int, int]:
        before = text[:offset]
        return before.count("\n"), len(before.rsplit("\n", 1)[-1])

    def _insert_agent_choice(self, choice: str | None) -> None:
        prompt = self.query_one(PromptArea)
        origin = self._hotlist_origin

        if choice is not None and origin is not None:
            _, trigger_location = origin
            original_text = prompt.text
            trigger_offset = self._cursor_offset(
                original_text, trigger_location
            )
            text_without_trigger = (
                original_text[:trigger_offset]
                + original_text[trigger_offset + 1 :]
            )
            existing = re.match(r"^#[^\s]+[ \t]*", text_without_trigger)
            prefix_end = existing.end() if existing else 0
            body = text_without_trigger[prefix_end:]
            body_offset = max(0, trigger_offset - prefix_end)
            prefix = f"#{choice} "
            result = prefix + body
            result_location = self._offset_location(
                result, len(prefix) + body_offset
            )
            end = (
                len(prompt.document.lines) - 1,
                len(prompt.document.lines[-1]),
            )
            prompt.replace(
                result,
                (0, 0),
                end,
                maintain_selection_offset=False,
            )
            prompt.move_cursor(result_location)

        self._hotlist_origin = None
        self._hotlist_open = False
        prompt.focus()

    def _hotlist_candidates(self, trigger: str) -> list[str]:
        if trigger == "#":
            return sorted(self.runtime.agents)
        if trigger == "/":
            return [
                f"{name} — {description}"
                for name, description in COMMAND_CHOICES.items()
                if not (self._active_agent_runs and name == "models")
            ]
        workspace = Path(self.runtime.workspace)
        ignored = {".git", ".venv", ".ursa", "__pycache__", "node_modules"}
        # TODO: Traverse asynchronously and remove the arbitrary result cap;
        # large workspaces currently block the UI and stop at 2,000 paths.
        paths: Iterable[Path] = (
            workspace.rglob("*") if workspace.exists() else ()
        )
        candidates: list[str] = []
        for path in paths:
            if ignored.intersection(path.parts):
                continue
            relative = str(path.relative_to(workspace))
            if path.is_dir():
                candidates.append(f"{relative}{os.sep}")
            elif path.is_file():
                candidates.append(relative)
            if len(candidates) == 2000:
                break
        return sorted(candidates)

    async def _show_command(self, command: str) -> None:
        if command == "exit":
            self.action_quit()
            return
        if command == "terms":
            await self._open_terms()
            return
        if command == "models" and self._active_agent_runs:
            self.notify(
                "Models cannot be changed while a turn is active.",
                title="Turn is still running",
                severity="warning",
            )
            self.query_one(PromptArea).focus()
            return

        def focus_prompt(_result: Any) -> None:
            self.query_one(PromptArea).focus()

        callback = focus_prompt
        if command == "agents":
            self.run_worker(
                self._show_agents(), group="agent-descriptions", exclusive=True
            )
            return
        elif command == "coordination":
            screen = MessagesScreen(
                self.message_store,
                self._agent_color,
                self._subagent_status_rows,
                self._select_subagent_path,
            )
        elif command == "subagents":
            paths = self.runtime.subagent_paths()
            if not paths:
                self.notify(
                    "No active agent hierarchy is available yet.",
                    title="Subagents",
                    severity="information",
                )
                self.query_one(PromptArea).focus()
                return
            active = self._active_agent_path or self.runtime.active_agent_path
            choices = [
                f"{path} — {'active' if path == active else 'available'}"
                for path in paths
            ]
            screen = HotlistScreen("Subagents", choices)
            callback = self._select_subagent
        elif command == "models":
            screen = ModelScreen(
                self.runtime.config.inference_providers,
                self.runtime.config.llm_model,
                self.runtime.config.emb_model,
            )
            callback = self._select_model
        elif command == "theme":
            choices = [
                self.theme,
                *(
                    theme.name
                    for theme in AVAILABLE_THEMES
                    if theme.name != self.theme
                ),
            ]
            screen = ThemeScreen(choices, initial_theme=self.theme)
            callback = self._select_theme
        else:
            content = {
                "status": self._status_markdown,
                "keymap": self._keymap_markdown,
            }.get(command)
            if content is None:
                self.query_one(PromptArea).focus()
                return
            screen = InformationScreen(
                command.capitalize(),
                content(),
                status_content=(
                    self._status_markdown if command == "status" else None
                ),
                config_yaml=(
                    self._resolved_config_yaml()
                    if command == "status"
                    else None
                ),
            )
        self.push_screen(screen, callback=callback)

    async def _show_agents(self) -> None:
        try:
            details = await asyncio.to_thread(load_agent_details, self.runtime)
        except Exception as exc:  # noqa: BLE001
            self.notify(
                str(exc),
                title="Unable to load agents",
                severity="error",
                markup=False,
            )
            return
        if self._exit:
            return
        await self.push_screen(
            AgentsScreen(details, self.runtime),
            callback=self._focus_prompt,
        )

    def _focus_prompt(self, _result: None) -> None:
        self.query_one(PromptArea).focus()

    @on(TermCard.ViewRequested)
    async def open_card_terminal(self, event: TermCard.ViewRequested) -> None:
        await self._open_terms(event.term_id, transcript=event.transcript)

    async def _open_terms(
        self, term_id: str | None = None, *, transcript: list[str] | None = None
    ) -> None:
        from ursa.tools.terminal import term_manager

        await self.push_screen(
            TermsScreen(
                term_manager, initial_id=term_id, transcript=transcript
            ),
            callback=self._focus_prompt,
        )

    def _select_subagent(self, choice: str | None) -> None:
        if choice:
            self._select_subagent_path(choice.split(" — ", 1)[0])
        self.query_one(PromptArea).focus()

    def _select_subagent_path(self, path: str) -> None:
        self._active_agent_path = path
        self._view_agent_path = path
        self._apply_agent_turn_visibility()
        self.run_worker(
            partial(self._turn_for_agent, path),
            exclusive=True,
            group="agent-view",
        )
        self._update_status(
            "message active agent"
            if self._message_mode
            else ("working" if self._active_agent_runs else "ready")
        )

    async def record_hierarchy_message(
        self,
        sender: str,
        recipients: Iterable[str],
        message: str,
    ) -> None:
        """Append one routed message to the session-wide hierarchy log."""
        targets = tuple(dict.fromkeys(str(target) for target in recipients))
        if not targets:
            return
        sender = str(sender)
        self._agent_color(sender)
        for target in targets:
            self._agent_color(target)
        await self.message_store.append(sender, targets, str(message))

    def _agent_color(self, agent_path: str) -> str:
        """Assign a stable, visually distinct color within this TUI session."""
        if color := self._agent_colors.get(agent_path):
            return color
        index = len(self._agent_colors)
        hue = (index * 0.618033988749895) % 1.0
        red, green, blue = colorsys.hls_to_rgb(hue, 0.65, 0.72)
        color = f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"
        self._agent_colors[agent_path] = color
        return color

    def _resolved_config_yaml(self) -> str:
        """Serialize the active, already-resolved runtime configuration."""
        values = config_file_value(self.runtime.config, include_defaults=True)
        model = getattr(self.runtime, "initialized_model", None)
        if not hasattr(self.runtime, "initialized_model"):
            model = getattr(self.runtime, "model", None)
        fallbacks = [("global", values)]
        fallbacks.extend((values.get("agent_config") or {}).items())
        comments = ["# Effective thresholds for the selected model."]
        for name, config in fallbacks:
            if "tokens_before_summarize" not in config:
                continue
            fallback = config["tokens_before_summarize"]
            if model is not None:
                config["tokens_before_summarize"] = summarization_threshold(
                    model, fallback
                )
            comments.append(
                f"# Configured fallback ({name}): {fallback} tokens."
            )
        return (
            "\n".join(comments)
            + "\n"
            + yaml.safe_dump(
                _config_yaml_value(values),
                sort_keys=False,
                allow_unicode=True,
            )
        )

    def _select_theme(self, theme: str | None) -> None:
        if theme is not None:
            self.theme = theme
        self.query_one(PromptArea).focus()

    def _select_model(self, selection: ModelSelection | None) -> None:
        if selection is None:
            self.query_one(PromptArea).focus()
            return

        async def apply() -> None:
            prompt = self.query_one(PromptArea)
            previous_chat = self.runtime.config.llm_model
            previous_embedding = self.runtime.config.emb_model
            prompt.disabled = True
            self._update_status("switching model")
            try:
                await self.runtime.reconfigure_models(
                    selection.chat,
                    selection.embedding,
                )
            except Exception as exc:  # noqa: BLE001
                self.notify(
                    str(exc),
                    title="Model not changed",
                    severity="error",
                    timeout=10,
                    markup=False,
                )
            else:
                for banner in self.query(WelcomeBanner):
                    banner.refresh_config()
                conversation = self.query_one("#conversation", VerticalScroll)
                if previous_chat != self.runtime.config.llm_model:
                    await conversation.mount(
                        ToolMessage(
                            f"Changed the chat model to {self.runtime.config.llm_model.pretty_repr()}"
                        )
                    )
                if previous_embedding != self.runtime.config.emb_model:
                    embedding = self.runtime.config.emb_model
                    description = (
                        embedding.pretty_repr() if embedding else "none"
                    )
                    await conversation.mount(
                        ToolMessage(
                            f"Changed the embedding model to {description}"
                        )
                    )
                self.call_after_refresh(
                    self._anchor_conversation_if_overflowing
                )
            finally:
                prompt.disabled = False
                prompt.focus()
                self._update_status("ready")

        self.run_worker(apply(), group="model", exclusive=True)

    def _status_markdown(self) -> str:
        from ursa.tools.terminal import term_manager

        emb_model_cfg = self.runtime.config.emb_model
        model = getattr(self.runtime, "initialized_model", None)
        if not hasattr(self.runtime, "initialized_model"):
            model = getattr(self.runtime, "model", None)
        window = model_context_window(model) if model is not None else None
        fallback = self.runtime.config.tokens_before_summarize
        threshold = (
            summarization_threshold(model, fallback)
            if model is not None
            else fallback
        )
        rows = [
            (
                "Input tokens",
                f"{max(self.input_tokens - self.cached_tokens, 0):,}",
            ),
            ("Output tokens", f"{self.output_tokens:,}"),
            ("Cached tokens", f"{self.cached_tokens:,}"),
            ("Total tokens (all agents)", f"{self.total_tokens:,}"),
            ("Theme", self.theme),
            ("Terminal backend", term_manager.backend_status()),
            ("Workspace", str(Path(self.runtime.workspace).resolve())),
            ("Group", str(getattr(self.runtime, "group", None) or "default")),
            ("LLM model", self.runtime.config.llm_model.model),
            ("LLM Endpoint", self.runtime.config.llm_model.endpoint_repr()),
            (
                "Context window",
                f"{window:,} tokens" if window is not None else "Unknown",
            ),
            (
                "Context source",
                "Ollama num_ctx"
                if getattr(model, "num_ctx", None) is not None
                else getattr(
                    model,
                    "_ursa_context_source",
                    "LangChain profile" if window is not None else "Unknown",
                ),
            ),
            (
                "Summarization threshold"
                if window is not None
                else "Default summarization threshold",
                f"{threshold:,} tokens (70%)"
                if window is not None
                else f"{threshold:,} tokens (fallback; agents may override)",
            ),
            (
                "Embedding model",
                emb_model_cfg.model if emb_model_cfg else "None",
            ),
            (
                "Embedding Endpoint",
                emb_model_cfg.endpoint_repr() if emb_model_cfg else "None",
            ),
        ]
        if agent_name := getattr(self.runtime, "agent_name", None):
            rows.insert(3, ("Agent", str(agent_name)))
        model_table = "\n".join([
            "| Setting | Value |",
            "|---|---|",
            *(f"| {key} | `{value}` |" for key, value in rows),
        ])
        servers = self.runtime.config.mcp_servers
        if not servers:
            return model_table + "\n\n## MCP servers\n\nNone configured."
        server_rows = []
        for name, server in servers.items():
            location = (
                server.command
                if isinstance(server, ursa_mcp.StdioServerParameters)
                else server.url
            )
            server_rows.append(
                f"| `{name}` | {ursa_mcp.transport(server)} | `{location}` |"
            )
        return (
            model_table
            + "\n\n## MCP servers\n\n"
            + "\n".join([
                "| Name | Transport | Location |",
                "|---|---|---|",
                *server_rows,
            ])
        )

    def _subagent_status_rows(self) -> tuple[HierarchyTreeRow, ...]:
        """Return the host hierarchy with UI-owned live activity details."""
        statuses = self.runtime.hierarchy_status()
        rows = []
        for status in statuses:
            turn = self._agent_turns.get(status.path)
            usage = self._agent_token_usage.get(status.path)
            if usage is None and turn is not None:
                usage = getattr(
                    turn,
                    "token_usage_breakdown",
                    TokenUsage(total_tokens=turn.token_usage),
                )
            usage = usage or TokenUsage()
            rows.append(
                HierarchyTreeRow(
                    path=status.path,
                    parent=status.parent,
                    state=status.state,
                    tokens=usage.total_tokens,
                    input_tokens=usage.uncached_input_tokens,
                    output_tokens=usage.output_tokens,
                    cached_tokens=usage.cached_tokens,
                    pending_messages=status.pending_messages,
                    last_action=self._agent_last_activity.get(
                        status.path, "No activity yet"
                    ),
                    active=status.path == self._active_agent_path,
                )
            )
        return tuple(rows)

    @staticmethod
    def _effective_bindings(owner: type[Any]) -> list[Binding]:
        """Collect Textual bindings with subclass definitions taking priority."""
        bindings: dict[str, Binding] = {}
        for base in reversed(owner.__mro__):
            declared = base.__dict__.get("BINDINGS", ())
            for binding in Binding.make_bindings(declared):
                bindings[binding.key] = binding
        return list(bindings.values())

    def _keymap_markdown(self) -> str:
        sections = (
            ("Application", type(self)),
            ("Prompt editor", PromptArea),
            ("Picker", HotlistScreen),
            ("Message log", MessagesScreen),
            ("Message card", HierarchyMessageCard),
            ("Coordination card", CoordinationCard),
            ("Agent action card", AgentToolCard),
            ("Information screen", InformationScreen),
        )
        priority_keys = {
            binding.key
            for binding in self._effective_bindings(type(self))
            if binding.priority
        }
        compatibility = (
            "> **Terminal support:** Kitty keyboard support expected for "
            "this terminal."
            if self.kitty_keyboard_expected is True
            else "> **Terminal support:** Kitty keyboard support not "
            "identified; some modified keys may not work."
        )
        output = [
            compatibility,
            "",
        ]
        for title, owner in sections:
            actions: dict[tuple[str, str], list[str]] = {}
            for binding in self._effective_bindings(owner):
                if binding.system or not binding.description:
                    continue
                if owner is not type(self) and binding.key in priority_keys:
                    continue
                identity = (binding.action, binding.description)
                actions.setdefault(identity, []).append(
                    self.get_key_display(binding)
                )
            output.extend([
                f"## {title}",
                "",
                "| Key | Action |",
                "|---|---|",
                *(
                    f"| `{' / '.join(keys)}` | {description} |"
                    for (_, description), keys in actions.items()
                ),
                "",
            ])
        return "\n".join(output).rstrip()

    def action_toggle_card_details(self) -> None:
        self.card_details_expanded = not self.card_details_expanded
        if self.card_viewport is not None:
            self.card_viewport.expansion_generation += 1
        for card in self.query(EventCard):
            expansion_changed = card.expansion_changed
            card.expansion_changed = None
            card.set_expanded(self.card_details_expanded)
            card.expansion_changed = expansion_changed
        for turn in self.query(Turn):
            turn.set_card_details_expanded(self.card_details_expanded)
        if self.card_viewport is not None:
            self.call_after_refresh(self.card_viewport._measure)

    def _turn_markers(self) -> list[Widget]:
        markers: list[Widget] = []
        for turn in self.query(Turn):
            messages = list(turn.query(MessageCard))
            if not messages:
                continue
            activity = turn.query_one(".events")
            markers.extend((messages[0], activity))
            markers.extend(messages[1:])
            markers.append(turn.query_one(".turn-end-marker"))
        return markers

    def _navigate_turn_markers(self, offset: int) -> None:
        markers = self._turn_markers()
        if not markers:
            return
        try:
            index = markers.index(self._turn_navigation_marker)
        except ValueError:
            index = len(markers) if offset < 0 else -1
        if index + offset < 0 and self.card_viewport is not None:
            if self.card_viewport.has_older:
                self.card_viewport.conversation.run_worker(
                    self._page_turn_markers(-1), group="card-viewport"
                )
                return
        if index + offset >= len(markers) and self.card_viewport is not None:
            if self.card_viewport.has_newer:
                self.card_viewport.conversation.run_worker(
                    self._page_turn_markers(1), group="card-viewport"
                )
                return
        target_index = max(0, min(len(markers) - 1, index + offset))
        target = markers[target_index]
        self._turn_navigation_marker = target
        conversation = self.query_one("#conversation", VerticalScroll)
        if target_index == len(markers) - 1:
            conversation.anchor()
            return
        target_y = target.virtual_region.y
        ancestor = target.parent
        while ancestor is not None and ancestor is not conversation:
            target_y += ancestor.virtual_region.y
            ancestor = ancestor.parent
        conversation.scroll_to(
            y=max(0, target_y),
            animate=False,
            immediate=True,
            force=True,
            release_anchor=True,
        )

    def action_previous_turn_marker(self) -> None:
        self._navigate_turn_markers(-1)

    async def _page_turn_markers(self, direction: int) -> None:
        if self.card_viewport is None:
            return
        previous = self._turn_navigation_marker
        await self.card_viewport.page(direction)
        if previous in self._turn_markers():
            self._turn_navigation_marker = previous
        self._navigate_turn_markers(direction)

    def action_next_turn_marker(self) -> None:
        self._navigate_turn_markers(1)

    async def action_clear_conversation(self) -> None:
        if self._active_agent_runs:
            self.notify(
                "Clearing the conversation is not allowed while a turn is "
                "active. Press Ctrl+D to abruptly quit URSA.",
                title="Turn is still running",
                severity="warning",
            )
            return
        conversation = self.query_one("#conversation", VerticalScroll)
        self._reset_conversation_auto_follow(conversation)
        if self.card_viewport is not None:
            await self.card_viewport.clear()
        await conversation.remove_children()
        await conversation.mount(WelcomeBanner(self.runtime))
        queued = self.query_one("#queued-messages", VerticalScroll)
        await queued.remove_children()
        queued.add_class("hidden")
        self._turn_streams.clear()
        self._live_turns.clear()
        self.current_turn = None
        self.current_stream = None
        conversation.scroll_home(animate=False)
        self._turn_navigation_marker = None


@contextmanager
def _tui_logging() -> Iterator[None]:
    """Keep standard logging from writing behind Textual's live screen."""
    root = logging.getLogger()
    terminal_handlers = [
        handler
        for handler in root.handlers
        if isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        and any(
            getattr(handler, "stream", None) is stream
            for stream in (sys.stdout, sys.stderr)
        )
    ]
    for handler in terminal_handlers:
        root.removeHandler(handler)
    textual_handler = TextualHandler(stderr=False, stdout=False)
    if terminal_handlers and terminal_handlers[0].formatter is not None:
        textual_handler.setFormatter(terminal_handlers[0].formatter)
    root.addHandler(textual_handler)
    try:
        yield
    finally:
        root.removeHandler(textual_handler)
        for handler in terminal_handlers:
            root.addHandler(handler)


def run_textual(runtime: AgentRuntime) -> None:
    """Launch the experimental full-screen interface."""
    # Must run before Textual redirects ``sys.stderr`` to a proxy whose
    # ``fileno()`` is invalid; otherwise tqdm's default multiprocessing lock
    # triggers ``bad value(s) in fds_to_keep`` (and a follow-on deadlock) the
    # first time a progress bar is built (e.g. RAG document ingestion).
    install_thread_only_tqdm_lock()
    try:
        if not getattr(runtime, "_ursa_keychain_unlocked", False):
            unlock_keychain(runtime.config)
        with _tui_logging():
            UrsaTextualApp(runtime).run()
    finally:
        asyncio.run(_aclose_runtime(runtime))


async def _aclose_runtime(runtime: AgentRuntime) -> None:
    """Close runtime agents and any detached terminal sessions."""
    try:
        await runtime.aclose()
    finally:
        from ursa.tools.terminal import term_manager

        await term_manager.close_all()


def prompt_agent_once(
    runtime: AgentRuntime, prompt: str, *, stdout: Any = None
) -> str:
    """Run one routed prompt and render its event stream to standard output."""
    install_thread_only_tqdm_lock()
    output = stdout or sys.stdout
    console = Console(file=output)
    handler = AgentLogEventHandler(console=console, workspace=runtime.workspace)
    agent, routed_prompt = _route_prompt(runtime, prompt)

    async def invoke() -> str:
        try:
            return await runtime.run_agent(
                agent, routed_prompt, callbacks=[handler]
            )
        finally:
            await _aclose_runtime(runtime)

    response = asyncio.run(invoke())
    if handler.emitted_any:
        console.print()
    if console.is_terminal:
        console.print(RichMarkdown(response))
    else:
        print(response, file=output)  # noqa: T201
    return response
