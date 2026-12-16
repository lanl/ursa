"""Own a child process group until its leader and descendants have stopped."""

from __future__ import annotations

import asyncio
import os
import select
import signal
from contextlib import closing, suppress


def kill_group(pid: int) -> None:
    """Stop a terminal group while the caller still owns its leader's PID."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # The child may still be starting its session. Darwin also reports
        # EPERM when the only remaining group member is a zombie.
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


async def reap_group(pid: int) -> int:
    """Kill background jobs while the unreaped leader still reserves its PID."""
    if hasattr(os, "waitid"):
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while os.waitid(os.P_PID, pid, flags) is None:
            await asyncio.sleep(0.02)
    else:
        # macOS Python 3.11 and 3.12 expose NOTE_EXIT but lack os.waitid.
        with closing(select.kqueue()) as queue:
            event = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            # If the leader has already exited, the registration itself may
            # report ESRCH. It is our unreaped child, so its PID is still owned.
            if not queue.control([event], 1, 0):
                loop = asyncio.get_running_loop()
                ready = asyncio.Event()
                loop.add_reader(queue.fileno(), ready.set)
                try:
                    await ready.wait()
                finally:
                    loop.remove_reader(queue.fileno())
    kill_group(pid)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)
