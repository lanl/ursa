"""Own a child process group until its leader and descendants have stopped."""

from __future__ import annotations

import asyncio
import os
import select
import signal
from contextlib import closing, suppress


async def reap_group(pid: int) -> int:
    """Observe leader exit, kill residual group members, then release its PID."""
    if hasattr(os, "waitid"):
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while os.waitid(os.P_PID, pid, flags) is None:
            await asyncio.sleep(0.02)
    else:
        # Python on macOS exposes NOTE_EXIT through kqueue but lacks waitid.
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
    # Darwin reports EPERM when only the zombie leader remains.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)
