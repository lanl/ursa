# Terminal tools

On supported platforms, ChatAgent runs `term(cmd)` in the workspace.
A short command returns its output.
A slow command or large result returns a `term_id`. The session keeps running
or retains the finished output until you call `term_close`.

Start long jobs directly, without a trailing `&`. On Unix, URSA stops the
process group when its shell exits. To answer a prompt, reuse the returned ID.

```text
term(cmd="python -c \"print('Hello, ' + input('Name? '))\"")  → {"term_id": "ab12cd34"}
term_read(term_id="ab12cd34", until="Name?", timeout=5)
term_send(term_id="ab12cd34", text="Ada")
term_send(term_id="ab12cd34", key="enter")
term_read(term_id="ab12cd34", until="Hello, Ada")
term_close(term_id="ab12cd34")
```

The launch uses the same [sandbox settings](../sandbox.md) as `run_command`.
URSA assesses the initial command. Subsequent input goes directly to the
running application. To inspect a session, click its card or open
[`/terms` in the TUI](../getting-started/tui.md#view-managed-terminals).

## Read and interact

| Call | Behavior |
| --- | --- |
| `term_read(term_id)` | Return the current screen or recent pipe output. |
| `term_read(term_id, lines=20, offset=10)` | Skip the newest 10 lines and return up to 20 earlier lines, leaving the visible screen in place. |
| `term_read(term_id, until="Ready", timeout=5)` | Check the current view for literal text, then wait for a match, exit, or timeout. Use this separately from history paging. |
| `term_send(term_id, text=...)` or `term_send(term_id, key=...)` | Send exact UTF-8 text or one named key. After a write timeout, check the session before retrying because some input may have arrived. |
| `term_close(term_id)` | Stop the session and release its ID and output. |

Reads return `text`, `reason` (`read`, `matched`, `exited`, or `timeout`), and
`exit_code` (`null` while running). Ghostty also reports `rows`, `cols`, and
`cursor` as a zero-based row and column. These three fields are `null` for pipes.

## Backends and limits

URSA uses Ghostty when available on macOS and Linux, and a process with
stdin/stdout pipes elsewhere. Set `URSA_TERM_BACKEND` to `auto` (default),
`ghostty`, or `process` before launch. Check the active backend with `/status`.
For a source installation without Ghostty, run `uv sync --no-install-package pyghostty`.

On Windows, the MXC sandbox supports individual commands only. With sandboxing
enabled (the default), `get_supported_term_tools()` returns an empty list and
ChatAgent uses `run_command`. Setting `URSA_SAFETY_LEVEL=none` keeps MXC enabled.
Windows terminal tools are available through the process backend only when
sandboxing is disabled. This removes filesystem and network isolation and is
incompatible with `URSA_NETWORK_ACCESS=0`. See [sandbox settings](../sandbox.md).

Ghostty supports full-screen programs and three additional tools.

- `term_resize(term_id, rows, cols)` resizes the screen and PTY.
- `term_click(term_id, row, col)` left-clicks a zero-based cell in a mouse-aware app.
- `term_scroll(term_id, row, col, delta)` sends wheel events. Positive values scroll down and negative values scroll up.

| Setting | Default | Effect |
| --- | ---: | --- |
| `URSA_TERM_TIMEOUT` | 10 seconds | Foreground and input deadline. Text waits default to 5 times this value and allow up to 10 times it. |
| `URSA_TERM_MAX_BYTES` | 20,000 | Return an ID when the UTF-8 result reaches this size. |
| `URSA_TERM_MAX_LINES` | 200 | Return an ID when the result reaches this many lines. |

History pages respect both output limits. Ghostty retains up to 2,000 scrollback
lines and the pipe backend retains 1 MiB. Close finished sessions to free one
of the 16 slots. Graceful shutdown closes the rest. On Windows, background
children can outlive their launching shell.

To add terminal tools to another agent, import `get_supported_term_tools`
from `ursa.tools` and pass `extra_tools=get_supported_term_tools()`.
