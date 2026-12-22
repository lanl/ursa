"""Agent tools for managed terminal sessions."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import wraps
from pathlib import Path
from typing import Annotated

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import Field

from ursa.agents.base import AgentContext
from ursa.sandbox import SandboxError
from ursa.sandbox.base import terminal_sessions_supported
from ursa.tools.run_command_tool import (
    SafetyAssessment,
    assess_command_safety,
    assess_command_safety_sync,
)
from ursa.tools.terminal import (
    TERM_MAX_BYTES,
    TERM_MAX_LINES,
    TERM_TIMEOUT,
    term_manager,
)
from ursa.tools.terminal.base import TerminalRead
from ursa.tools.terminal.keys import TerminalKey

TermId = Annotated[str, Field(pattern=r"^[A-Za-z0-9]{8}$")]
TextArg = Annotated[str, Field(min_length=1)]
LaunchResult = tuple[str | dict[str, str], dict[str, str] | None]
Coordinate = Annotated[int, Field(ge=0, strict=True)]
PositiveInt = Annotated[int, Field(gt=0, strict=True)]
WaitTimeout = Annotated[float, Field(ge=0, le=10 * TERM_TIMEOUT)]


@contextmanager
def _tool_errors(term_id: str | None = None):
    """Report session errors through the agent's retryable tool-error channel."""
    try:
        yield
    except KeyError as error:
        raise ToolException(
            f"Unknown terminal ID {term_id!r}. Use an ID returned by the term tool."
        ) from error
    except (OSError, RuntimeError, ValueError, SandboxError) as error:
        raise ToolException(str(error)) from error


@asynccontextmanager
async def _input_action(term_id: str):
    """Bound the entire write, including a multi-event mouse gesture."""
    with _tool_errors(term_id):
        try:
            async with asyncio.timeout(TERM_TIMEOUT):
                yield
        except TimeoutError as error:
            raise ToolException(
                "Terminal input timed out. Input may already have been delivered or "
                "buffered. Read the session before retrying."
            ) from error


def _launch_inputs(
    cmd: str, runtime: ToolRuntime[AgentContext]
) -> tuple[Path, str]:
    workspace = Path(runtime.context.workspace)
    return workspace, f"Working directory: {str(workspace)!r}\nCommand: {cmd!r}"


def _term(cmd: TextArg, runtime: ToolRuntime[AgentContext]) -> LaunchResult:
    """Run a shell command in the workspace.

    Short commands return their output. Slow commands and large results return
    a term_id for term_read, term_send, and term_close. Launch jobs directly
    without a trailing &. Programs waiting for input keep running.
    """
    workspace, query = _launch_inputs(cmd, runtime)
    decision = assess_command_safety_sync(query, runtime)
    return term_manager.run_sync(_launch(cmd, workspace, decision))


async def _aterm(
    cmd: TextArg, runtime: ToolRuntime[AgentContext]
) -> LaunchResult:
    workspace, query = _launch_inputs(cmd, runtime)
    decision = await assess_command_safety(query, runtime)
    return await _launch(cmd, workspace, decision)


term = StructuredTool.from_function(
    func=_term,
    coroutine=_aterm,
    name="term",
    response_format="content_and_artifact",
)


async def _foreground_output(term_id: str) -> str | None:
    """Return the complete output if it fits both the time and output budgets."""
    try:
        async with asyncio.timeout(TERM_TIMEOUT):
            await term_manager.wait(term_id)
            output = await term_manager.contents(term_id)
    except TimeoutError:
        return None
    if (
        len(output.encode()) >= TERM_MAX_BYTES
        or len(output.splitlines()) >= TERM_MAX_LINES
    ):
        return None
    return output


async def _launch(
    cmd: str, workspace: Path, assessment: SafetyAssessment
) -> LaunchResult:
    if not assessment.is_safe:
        return f"[UNSAFE] Terminal launch blocked. {assessment.reason}", None

    with _tool_errors():
        terminal = await term_manager.create(cmd, cwd=workspace)
    term_id = terminal.term_id
    with _tool_errors(term_id):
        retained = False
        try:
            output = await _foreground_output(term_id)
            if output is not None:
                return output, None
            # Only the artifact identifies a session. Output can itself be JSON.
            session = {"term_id": term_id}
            retained = True
            return session, session
        finally:
            if not retained:
                # Also reclaim failed and cancelled launches.
                with suppress(KeyError):
                    await term_manager.remove(term_id)


def _session_tool(action):
    """Expose the same session operation through both LangChain entry points."""

    @wraps(action)
    def invoke(*args, **kwargs):
        return term_manager.run_sync(action(*args, **kwargs))

    return StructuredTool.from_function(func=invoke, coroutine=action)


@_session_tool
async def term_read(
    term_id: TermId,
    offset: Coordinate = 0,
    lines: PositiveInt | None = None,
    until: TextArg | None = None,
    timeout: WaitTimeout | None = None,
) -> TerminalRead:
    """Read the current screen or output tail, with dimensions, cursor, and exit status.

    For history, skip offset trailing lines and return up to lines preceding them.
    Alternatively, supply until to wait for literal text in the current view.
    The wait returns on match, process exit, or timeout (seconds). The reason
    field identifies which occurred. Close the session after reading its result.
    """
    with _tool_errors(term_id):
        return await term_manager.read(
            term_id, offset=offset, lines=lines, until=until, timeout=timeout
        )


@_session_tool
async def term_send(
    term_id: TermId, text: TextArg | None = None, key: TerminalKey | None = None
) -> str:
    """Send UTF-8 text or one named key. Supply exactly one of text and key."""
    async with _input_action(term_id):
        if text is not None and key is None:
            await term_manager.send_bytes(term_id, text.encode())
        elif key is not None and text is None:
            await term_manager.send_key(term_id, key)
        else:
            raise ToolException("Supply exactly one of text and key.")
    return f"Sent input to terminal {term_id}"


@_session_tool
async def term_click(term_id: TermId, row: Coordinate, col: Coordinate) -> str:
    """Left-click a zero-based cell in a mouse-aware terminal application."""
    async with _input_action(term_id):
        await term_manager.click(term_id, row, col)
    return f"Clicked terminal {term_id} at ({row}, {col})"


@_session_tool
async def term_scroll(
    term_id: TermId,
    row: Coordinate,
    col: Coordinate,
    delta: Annotated[int, Field(ge=-100, le=100, strict=True)],
) -> str:
    """Send vertical wheel steps at a cell. Positive scrolls down, negative up.

    Use term_read with offset and lines to browse captured history.
    """
    if delta == 0:
        raise ToolException("Wheel delta must be nonzero.")
    async with _input_action(term_id):
        await term_manager.scroll(term_id, row, col, delta)
    return f"Scrolled terminal {term_id} by {delta} at ({row}, {col})"


@_session_tool
async def term_resize(
    term_id: TermId, rows: PositiveInt, cols: PositiveInt
) -> str:
    """Resize the terminal and its running application in character cells."""
    with _tool_errors(term_id):
        await term_manager.resize(term_id, rows, cols)
    return f"Resized terminal {term_id} to {rows} rows by {cols} columns"


@_session_tool
async def term_close(term_id: TermId) -> str:
    """Stop a running session and release its ID and captured output."""
    with _tool_errors(term_id):
        await term_manager.remove(term_id)
    return f"Closed terminal {term_id}"


_SESSION_TOOLS = [term, term_read, term_send, term_close]
_SCREEN_TOOLS = [term_click, term_scroll, term_resize]
TERM_TOOLS = [*_SESSION_TOOLS, *_SCREEN_TOOLS]


def get_supported_term_tools() -> list[BaseTool]:
    """Return the tools supported by the selected terminal backend."""
    if not terminal_sessions_supported():
        return []
    return list(
        TERM_TOOLS if term_manager.supports_screen() else _SESSION_TOOLS
    )
