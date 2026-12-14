# Terminal tools

ChatAgent runs shell commands in managed sessions. Call `term(cmd)` with a shell
command in the agent's workspace. A short command returns its output. A command
that takes longer than the foreground wait returns a session ID and keeps
running. A finished command with a large result also returns an ID so you can
read the output in pages.

Launch long jobs directly, for example `term(cmd="python simulate.py")`.
URSA handles detachment. Appending shell `&` lets the shell exit immediately,
which ends the managed process group on Unix.

For example, a program might print a prompt and wait for input. Once the launch
returns its ID, use the same session for the rest of the interaction.

```text
term(cmd="python prompt.py")                         → {"term_id": "Ab12Cd34"}
term_read(term_id="Ab12Cd34", until="Name?", timeout=5)
term_send(term_id="Ab12Cd34", text="Ada")
term_send(term_id="Ab12Cd34", key="enter")
term_read(term_id="Ab12Cd34", until="Hello, Ada", timeout=5)
term_close(term_id="Ab12Cd34")
```

## Reading and waiting

`term_read(term_id)` returns `text`, `cursor`, `rows`, `cols`, `exit_code`, and
`reason`. Ghostty returns the visible screen with zero-based cursor coordinates
in row, column order. The process backend returns its recent output and uses
`null` for the three screen geometry fields. A running session has a
`null` exit code.

- To read history, pass `lines` and optionally `offset`. For example,
  `lines=20, offset=10` skips the newest ten lines and returns up to twenty
  preceding lines. Each page is bounded by the configured line and byte limits.
  Reading history leaves the running application's view alone.
- To wait for a literal prompt, pass `until` and optionally `timeout` in
  seconds. The tool checks the current view immediately and checks again as
  output arrives. It returns the latest view on a match, process exit, or
  timeout. A prompt already on screen can match. A message an application
  has overwritten can disappear before the next check.
- The `reason` field reports `read`, `matched`, `exited`, or `timeout`.
  `until` uses the current view and cannot be combined with history paging.

## Input and sessions

| Tool | Action |
| --- | --- |
| `term_send(term_id, text=...)` | Send UTF-8 text exactly as supplied. |
| `term_send(term_id, key=...)` | Send a named key such as `enter`. Supply one of `text` and `key` per call. |
| `term_click(term_id, row, col)` | Left-click a zero-based cell in a mouse-aware application. |
| `term_scroll(term_id, row, col, delta)` | Send vertical wheel steps to a mouse-aware application. Positive scrolls down and negative scrolls up. |
| `term_resize(term_id, rows, cols)` | Change the dimensions of both the emulated screen and the underlying PTY. |
| `term_close(term_id)` | Stop the session and release its ID and retained output. |

Writing to a program that has stopped reading input can time out after
`URSA_TERM_TIMEOUT`. Some input may already have reached the program.
Read the session before retrying. On the pipe backend, control keys send bytes
to stdin. Use `term_close` to stop a blocked program on either backend.

Use `/terms` in the Textual interface to inspect a session while the agent
works. Select its ID to see a live view. Terminal input goes through the tools.

## Backends and limits

URSA uses Ghostty on supported macOS and Linux systems with a working
`pyghostty` installation. Elsewhere, including Windows, it uses a process
with stdin/stdout pipes. Both support automatic detach, read, wait, send,
and close. Ghostty additionally supports click, wheel, and resize. Programs
that require a TTY or repaint a full screen should run with Ghostty.

Set `URSA_TERM_BACKEND` to `auto` (default), `ghostty`, or `process` before
starting URSA. Forcing `ghostty` requires a working native library. `/status`
shows the selected backend.

The project installs `pyghostty` automatically on common macOS and Linux
architectures. Its wheels require macOS 13+ or glibc Linux. To omit it from a
source checkout, run `uv sync --no-install-package pyghostty` on a platform
supported by the rest of URSA's dependencies. The backend environment variable
controls runtime selection only.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `URSA_TERM_TIMEOUT` | 10 seconds | Foreground wait before returning the session ID. Text waits default to five times this value and allow at most ten times it. |
| `URSA_TERM_MAX_BYTES` | 20,000 | Return a session ID when the UTF-8 result reaches this size. |
| `URSA_TERM_MAX_LINES` | 200 | Return a session ID when the result reaches this many lines. |

Ghostty retains up to 2,000 scrollback lines. The process backend retains up
to 1 MiB of recent output. Up to 16 sessions can be registered in the URSA
process at once. Close detached sessions after reading their results.
Graceful runtime shutdown closes the remaining sessions. On Windows the
process backend can stop a child process tree while its launching shell is
alive. A background child that outlives that shell can continue independently.

## Agent integration

ChatAgent registers the tools supported by the active backend. ExecutionAgent
uses `run_command` by default. To add interactive terminals to another agent,
pass `get_supported_term_tools()` as extra tools.

```python
from ursa.agents import ExecutionAgent
from ursa.tools import get_supported_term_tools

agent = ExecutionAgent(llm, extra_tools=get_supported_term_tools())
```

The initial terminal command goes through the configured command safety
assessment. Managed terminals launch directly with the URSA process's
permissions. The sandbox settings for `run_command` apply to that tool.
Subsequent terminal input is delivered directly to the running application.
