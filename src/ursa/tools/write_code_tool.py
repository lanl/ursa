import difflib
import os
import time
from pathlib import Path

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from ursa.agents.base import AgentContext
from ursa.util.events import ToolEvents
from ursa.util.rendering import event_artifact, file_content_mime_type
from ursa.util.types import (
    AsciiStr,
    AsciiValidationError,
    ascii_validation_message,
    validate_ascii,
)


def _resolve_repo_dir(
    repo_path: AsciiStr,
    workspace_dir: Path,
    action: str,
    filename: AsciiStr,
) -> tuple[Path | None, str | None]:
    repo = Path(repo_path)
    if not repo.is_absolute():
        repo = workspace_dir / repo
    repo = repo.resolve()
    if not repo.exists():
        return (
            None,
            f"Failed to {action} {filename}: Repository path not found.",
        )
    if not repo.is_dir():
        return None, (
            f"Failed to {action} {filename}: Repository path is not a directory."
        )

    return repo, None


def _write_code_file(
    code: str,
    filename: AsciiStr,
    runtime: ToolRuntime[AgentContext],
    repo: Path | None = None,
) -> str:
    workspace_dir = runtime.context.workspace
    events = ToolEvents.from_runtime("write_code", runtime)

    code_file, error = _validate_file_path(filename, workspace_dir, repo)
    if error:
        events.emit(
            "Failed to write file",
            stage="write",
            phase="error",
            filename=filename,
            error=error,
        )
        return f"Failed to write {filename}: {error}"
    if code_file is None:
        events.emit(
            "Failed to write file",
            stage="write",
            phase="error",
            filename=filename,
            error="Invalid file path.",
        )
        return f"Failed to write {filename}: Invalid file path."

    try:
        with events.range(
            "write",
            "Writing file",
            done="File written",
            error="Failed to write file",
            filename=filename,
            path=str(code_file),
        ) as span:
            code_file.parent.mkdir(parents=True, exist_ok=True)
            with open(code_file, "w", encoding="utf-8") as f:
                f.write(code)
            # Persist the content that was written, rather than only a path to
            # a file that may be edited again later in the run.  Environment
            # replay UIs can then show the exact output of this tool call.
            span.update(
                artifact=event_artifact(
                    code,
                    file_content_mime_type(code_file),
                    metadata={
                        "title": "Written code",
                        "path": str(code_file),
                    },
                )
            )
    except OSError as exc:
        return f"Failed to write {filename}: {exc}"
    if (store := runtime.store) is not None:
        store.put(
            ("workspace", "file_edit"),
            str(filename),
            {
                "modified": time.time(),
                "tool_call_id": runtime.tool_call_id,
                "thread_id": runtime.config.get("metadata", {}).get(
                    "thread_id", None
                ),
            },
        )
    return f"File {filename} written successfully."


def _validate_file_path(
    filename: str,
    workspace_dir: Path,
    repo_path: Path | None = None,
    allow_unsafe_writes: bool | None = None,
) -> tuple[Path | None, str | None]:
    """Validate that a filename is within workspace and optionally within a repo.

    Args:
        filename: The requested filename to write to
        workspace_dir: The workspace directory (all files must be under this)
        repo_path: Optional repo directory (if provided, file must be under this)
        allow_unsafe_writes: Permit writes outside workspace directory and repo directory. This is unsafe; users should use a sandbox or container when enabling this option.

    Returns:
        Tuple of (resolved_path, error_message). If error_message is not None,
        the resolution failed.
    """
    # Resolve the file path
    if Path(filename).is_absolute():
        file_path = Path(filename)
    else:
        file_path = workspace_dir / filename

    file_path = file_path.resolve()

    if allow_unsafe_writes is None:
        allow_unsafe_writes = _allow_unsafe_writes_enabled()
    # Validate it's within the workspace
    if not allow_unsafe_writes and not file_path.is_relative_to(
        workspace_dir.resolve()
    ):
        return None, (
            f"File path '{filename}' resolves outside workspace directory. "
            "Files must be written within the workspace."
        )

    # If repo_path is specified, validate it's within the repo
    if not allow_unsafe_writes and repo_path is not None:
        # Resolve repo_path relative to workspace if it's not absolute
        repo_resolved = (
            repo_path if repo_path.is_absolute() else workspace_dir / repo_path
        )
        repo_resolved = repo_resolved.resolve()

        if not file_path.is_relative_to(repo_resolved):
            return None, (
                f"File path '{filename}' resolves outside repository directory. "
                "Files must be written within the repository."
            )

    return file_path, None


def _with_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _allow_unsafe_writes_enabled() -> bool:
    """Return whether unsafe writes are explicitly enabled via environment.

    Set URSA_ALLOW_UNSAFE_WRITES to one of: 1, true, yes, on.
    """
    return os.getenv("URSA_ALLOW_UNSAFE_WRITES", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@tool(description="Write source code to a file")
def write_code(
    code: str,
    filename: str,
    runtime: ToolRuntime[AgentContext],
) -> str:
    """Write source code to a file

    Records successful file edits to the graph's store

    Args:
        code: The source code content to be written to disk.
        filename: Name of the target file (including its extension).

    """
    try:
        filename = validate_ascii(filename)
    except AsciiValidationError as exc:
        return ascii_validation_message("filename", exc)
    return _write_code_file(code, filename, runtime)


@tool(description="Write source code to a file within a repository boundary")
def write_code_with_repo(
    code: str,
    filename: str,
    runtime: ToolRuntime[AgentContext],
    repo_path: AsciiStr,
) -> str:
    """Write source code to a file constrained to a repository path.

    Args:
        code: The source code content to be written to disk.
        filename: Name of the target file (including its extension).
        repo_path: Repo path - file must resolve within this directory.
    """
    try:
        filename = validate_ascii(filename)
    except AsciiValidationError as exc:
        return ascii_validation_message("filename", exc)
    workspace_dir = runtime.context.workspace
    repo, error = _resolve_repo_dir(repo_path, workspace_dir, "write", filename)
    if error:
        return error

    return _write_code_file(code, filename, runtime, repo)


@tool
def edit_code(
    old_code: str,
    new_code: str,
    filename: str,
    runtime: ToolRuntime[AgentContext],
    repo_path: str | None = None,
) -> str:
    """Replace the **first** occurrence of *old_code* with *new_code* in *filename*.

    Args:
        old_code: Code fragment to search for.
        new_code: Replacement fragment.
        filename: Target file inside the workspace.
        repo_path: Optional repo path - if provided, file must be within this repo.

    Returns:
        Success / failure message.
    """
    from ursa.util.parse import read_text_file

    try:
        filename = validate_ascii(filename)
    except AsciiValidationError as exc:
        return ascii_validation_message("filename", exc)
    try:
        repo_path = validate_ascii(repo_path)
    except AsciiValidationError as exc:
        return ascii_validation_message("repo_path", exc)
    workspace_dir = runtime.context.workspace
    events = ToolEvents.from_runtime("edit_code", runtime)

    # Validate file path
    repo = None
    if repo_path:
        repo, error = _resolve_repo_dir(
            repo_path,
            workspace_dir,
            "edit",
            filename,
        )
        if error:
            events.emit(
                "Failed to edit file",
                stage="edit",
                phase="error",
                filename=filename,
                repo_path=repo_path,
                error=error,
            )
            return error

    code_file, error = _validate_file_path(
        filename,
        workspace_dir,
        repo,
    )
    if error:
        events.emit(
            "Failed to edit file",
            stage="edit",
            phase="error",
            filename=filename,
            error=error,
        )
        return f"Failed to edit {filename}: {error}"
    if code_file is None:
        events.emit(
            "Failed to edit file",
            stage="edit",
            phase="error",
            filename=filename,
            error="Invalid file path.",
        )
        return f"Failed to edit {filename}: Invalid file path."

    try:
        raw = read_text_file(code_file, newline="")
    except FileNotFoundError:
        events.emit(
            "Failed to edit file",
            stage="edit",
            phase="error",
            filename=filename,
            path=str(code_file),
            error="File not found.",
        )
        return f"Failed: {filename} not found."
    except ValueError as exc:
        events.emit(
            "Failed to edit file",
            stage="edit",
            phase="error",
            filename=filename,
            path=str(code_file),
            error=str(exc),
        )
        return f"Failed to edit {filename}: {exc}"
    except OSError as exc:
        events.emit(
            "Failed to edit file",
            stage="edit",
            phase="error",
            filename=filename,
            path=str(code_file),
            error=str(exc),
        )
        return f"Failed to edit {filename}: Could not read file: {exc}"

    # Edit on "\n", as the model reads the file, and write its endings back.
    is_crlf = raw.count("\r") == raw.count("\r\n") == raw.count("\n") > 0
    content = _with_lf(raw)
    old_code_clean = _with_lf(old_code)
    new_code_clean = _with_lf(new_code)
    if not old_code_clean:
        events.emit(
            "No changes made",
            stage="edit",
            filename=filename,
            path=str(code_file),
            reason="'old_code' is empty.",
        )
        return f"No changes made to {filename}: 'old_code' is empty."

    if old_code_clean not in content:
        events.emit(
            "No changes made",
            stage="edit",
            filename=filename,
            path=str(code_file),
            reason="'old_code' not found in file.",
        )
        return f"No changes made to {filename}: 'old_code' not found in file."

    updated = content.replace(old_code_clean, new_code_clean, 1)
    diff = "\n".join(
        difflib.unified_diff(
            content.splitlines(),
            updated.splitlines(),
            fromfile=f"{filename} (original)",
            tofile=f"{filename} (modified)",
            lineterm="",
        )
    )

    try:
        with (
            events.range(
                "edit",
                "Editing file",
                done="File updated",
                error="Failed to edit file",
                filename=filename,
                path=str(code_file),
            ) as span,
            open(
                code_file,
                "w",
                encoding="utf-8",
                newline="\r\n" if is_crlf else "\n",
            ) as f,
        ):
            f.write(updated)
            span.update(
                artifact=event_artifact(
                    diff,
                    "text/x-diff",
                    metadata={
                        "title": "Edit diff",
                        "path": str(code_file),
                    },
                )
            )
    except OSError as exc:
        return f"Failed to edit {filename}: {exc}"

    # Record the edit operation
    if (store := runtime.store) is not None:
        store.put(
            ("workspace", "file_edit"),
            str(filename),
            {
                "modified": time.time(),
                "tool_call_id": runtime.tool_call_id,
                "thread_id": runtime.config.get("metadata", {}).get(
                    "thread_id", None
                ),
            },
        )
    return f"File {filename} updated successfully."
