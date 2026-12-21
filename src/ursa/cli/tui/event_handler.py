"""LangChain callback translation for the Textual conversation view."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from time import monotonic
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import ToolMessage

from ursa.cli.tui.helpers import (
    FILE_TOOLS,
    _reasoning_trace,
    _token_usage_breakdown,
)
from ursa.cli.tui.message_store import COORDINATION_TOOLS
from ursa.cli.tui.turn import Turn
from ursa.util.events import DEFAULT_EVENT_NAME
from ursa.util.model_metadata import refresh_ollama_context

if TYPE_CHECKING:
    from ursa.cli.tui.app import UrsaTextualApp


class TextualEventHandler(AsyncCallbackHandler):
    """Translate LangChain callbacks into live Textual turn updates."""

    def __init__(self, app: UrsaTextualApp, turn: Turn) -> None:
        self.app = app
        self.turn = turn
        self.tools: dict[Any, tuple[Turn, dict[str, Any]]] = {}
        self.delegated_turns: dict[str, Turn] = {}
        self._command_ids: dict[Any, str] = {}

    async def _on_ui(self, method, *args, **kwargs):
        """Dispatch every callback through the same Textual thread boundary."""
        if self.app.is_ui_thread:
            return await method(*args, **kwargs)
        return self.app.call_from_thread(method, *args, **kwargs)

    async def _event_turn(self, metadata: Any) -> Turn:
        """Delegated events may outlive the user turn that created this handler."""
        if not isinstance(metadata, Mapping):
            return self.turn
        path = metadata.get("ursa_message_recipient")
        thread_id = metadata.get("ursa_thread_id")
        key = metadata.get("ursa_message_id") or thread_id or path
        if key and (turn := self.delegated_turns.get(key)):
            return turn
        if not path:
            return self.turn
        return await self._on_ui(
            self.app._turn_for_agent,
            str(path),
            self.turn,
            thread_id=thread_id,
        )

    async def _emit(self, turn: Turn, data: dict[str, Any]) -> None:
        """Apply callback data on Textual's event-loop thread."""
        data.setdefault("_received_at", monotonic())
        if data.get("tool") == "term" and data.get("phase") != "start":
            # Other terminal launches may still be in flight.
            command = next(
                (
                    pending.get("cmd") or "terminal command"
                    for _owner, pending in reversed(self.tools.values())
                    if pending.get("tool") == "term"
                ),
                None,
            )
            data["message"] = f"Running {command}" if command else "Thinking…"
        await self._on_ui(
            self.app.add_agent_event,
            turn,
            data,
            stream_turn=self.turn,
        )

    async def _update_activity(
        self,
        message: str,
        *,
        metadata: Any = None,
    ) -> None:
        await self._on_ui(
            self.app.update_agent_activity,
            await self._event_turn(metadata),
            message,
            stream_turn=self.turn,
        )

    async def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: Any = None,
        metadata: Any = None,
        **_: Any,
    ) -> None:
        if name == DEFAULT_EVENT_NAME and isinstance(data, dict):
            turn = await self._event_turn(metadata)
            data = dict(data)
            if data.get("tool") == "run_command" and run_id is not None:
                command_id = self._command_ids.get(run_id, str(run_id))
                data["_command_id"] = str(run_id)
                if data.get("tool_call_id") in (None, ""):
                    data["tool_call_id"] = command_id
            tool = str(data.get("tool") or "")
            # The file tools publish their own structured range events while
            # LangChain also emits tool start/end callbacks. The callback is
            # the authoritative timeline event; rendering both produces a
            # second group when the range completes after later activity.
            if tool in FILE_TOOLS:
                phase = str(data.get("phase") or "")
                if phase in {"end", "error"}:
                    result = str(data.get("result") or data.get("error") or "")
                    if phase == "error" or result.casefold().startswith((
                        "failed",
                        "no changes made",
                    )):
                        await self._emit(turn, data)
                    return
                if any(
                    owner is turn and pending.get("tool") == tool
                    for owner, pending in self.tools.values()
                ):
                    return
            await self._emit(turn, data)

    async def on_llm_start(
        self, *_: Any, metadata: Any = None, **__: Any
    ) -> None:
        await self._update_activity("Thinking…", metadata=metadata)

    on_chat_model_start = on_llm_start

    async def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: Any = None,
        metadata: Any = None,
        **_: Any,
    ) -> None:
        # Ordinary answer tokens are intentionally ignored. Providers that
        # publish reasoning summaries place them in explicit reasoning or
        # thinking fields on the chunk.
        if trace := _reasoning_trace(chunk):
            await self._update_activity(f"Thinking: {trace}", metadata=metadata)

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        inputs: dict[str, Any] | None = None,
        tool_call_id: Any = None,
        metadata: Any = None,
        **_: Any,
    ) -> None:
        data = dict(inputs or {})
        if not data and input_str:
            try:
                parsed = json.loads(input_str)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                data = {"input": input_str}
        data["tool"] = serialized.get("name", "tool")
        data["phase"] = "start"
        data["_run_id"] = str(run_id)
        if data["tool"] == "run_command":
            if tool_call_id in (None, ""):
                raise ValueError("run_command callback missing tool_call_id")
            data["tool_call_id"] = str(tool_call_id)
            self._command_ids[run_id] = str(tool_call_id)
            data["_command_id"] = data["_run_id"]
        turn = await self._event_turn(metadata)
        # Coordination inputs can contain large message bodies. They are
        # persisted by the card. Capture the turn because LangChain may omit
        # metadata on end/error events.
        pending = (
            {"tool": data["tool"], "_run_id": data["_run_id"]}
            if data["tool"] in COORDINATION_TOOLS
            else data
        )
        self.tools[run_id] = turn, pending
        await self._emit(turn, data)

    async def _finish_tool(
        self, run_id: Any, metadata: Any
    ) -> tuple[Turn, dict[str, Any]]:
        self._command_ids.pop(run_id, None)
        if pending := self.tools.pop(run_id, None):
            return pending
        return await self._event_turn(metadata), {"tool": "tool"}

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: Any,
        metadata: Any = None,
        **_: Any,
    ) -> None:
        turn, data = await self._finish_tool(run_id, metadata)
        data = {**data, "phase": "end"}
        if isinstance(output, ToolMessage):
            data["result"] = output.content
            data["status"] = output.status
            data["tool_message"] = output
        else:
            data["result"] = output
        if data.get("tool") in FILE_TOOLS and Turn._file_outcome(data) is None:
            return
        await self._emit(turn, data)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: Any,
        metadata: Any = None,
        **_: Any,
    ) -> None:
        turn, data = await self._finish_tool(run_id, metadata)
        await self._emit(
            turn,
            {
                **data,
                "phase": "error",
                "error": str(error),
                "result": str(error),
            },
        )

    async def on_llm_end(
        self, response: Any, *, metadata: Any = None, **_: Any
    ) -> None:
        model = getattr(self.app.runtime, "model", None)
        if model is not None:
            await asyncio.to_thread(refresh_ollama_context, model)
        usage = _token_usage_breakdown(response)
        await self._on_ui(
            self.app.add_agent_tokens,
            await self._event_turn(metadata),
            usage,
            stream_turn=self.turn,
        )

    async def on_agent_message_start(
        self,
        agent_path: str,
        *,
        message_id: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        """Start the progress view for a delegated hierarchy message."""
        turn = await self._on_ui(
            self.app.start_agent_activity,
            agent_path,
            message_id=message_id,
            thread_id=thread_id,
        )
        # Older callers can omit the IDs. Keep the matched turn until the
        # delivery ends, even if the same path is assigned to another agent.
        self.delegated_turns[message_id or thread_id or agent_path] = turn

    async def on_agent_message_end(
        self,
        agent_path: str,
        *,
        succeeded: bool,
        message_id: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        """Finish the progress view for a delegated hierarchy message."""
        turn = self.delegated_turns.pop(
            message_id or thread_id or agent_path, None
        )
        if turn is None:
            return
        await self._on_ui(
            self.app.finish_agent_activity,
            turn,
            succeeded=succeeded,
        )

    async def on_hierarchy_message(
        self,
        sender: str,
        recipients: list[str] | tuple[str, ...],
        message: str,
    ) -> None:
        """Retain one user/agent message in the session-wide log."""
        await self._on_ui(
            self.app.record_hierarchy_message, sender, recipients, message
        )
