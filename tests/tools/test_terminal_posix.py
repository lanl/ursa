"""Exit status and process-group ownership for the POSIX terminal reaper."""

import asyncio
import errno
import os
import select
import signal
import subprocess
from contextlib import closing

import pytest

from ursa.tools.terminal.posix import reap_group

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="POSIX process groups"
)


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("exit 23", 23), ("kill -TERM $$", -signal.SIGTERM)],
)
async def test_reap_group_kills_members_before_releasing_leader(
    monkeypatch, finish, expected
):
    # Hold the leader until both children are in its group. As their parent
    # we can collect both statuses without leaving an orphan behind.
    with (
        subprocess.Popen(
            ["/bin/sh", "-c", f"read line; {finish}"],
            stdin=subprocess.PIPE,
            process_group=0,
        ) as leader,
        subprocess.Popen(["sleep", "30"], process_group=leader.pid) as member,
    ):
        killpg = os.killpg
        owned_groups = []

        def check_ownership(pgid, sig):
            assert pgid == leader.pid
            os.kill(leader.pid, 0)  # The leader's PID is still reserved.
            owned_groups.append(pgid)
            killpg(pgid, sig)

        monkeypatch.setattr(os, "killpg", check_ownership)
        try:
            assert leader.stdin is not None
            leader.stdin.close()
            leader.returncode = await asyncio.wait_for(
                reap_group(leader.pid), 5
            )
            assert owned_groups == [leader.pid]
            assert leader.returncode == expected
            assert member.wait(timeout=5) == -signal.SIGKILL
            with pytest.raises(ChildProcessError):
                os.waitpid(leader.pid, os.WNOHANG)
        finally:
            member.kill()


async def test_reap_group_accepts_an_already_exited_child_with_no_group():
    # This child shares our process group, so there is no group with its PID.
    with subprocess.Popen(["/bin/sh", "-c", "exit 11"]) as child:
        if hasattr(os, "waitid"):
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        else:  # macOS on Python 3.11/3.12
            with closing(select.kqueue()) as queue:
                watch_exit = select.kevent(
                    child.pid,
                    filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD,
                    fflags=select.KQ_NOTE_EXIT,
                )
                (event,) = queue.control([watch_exit], 1, 5)
                if event.flags & select.KQ_EV_ERROR:
                    assert event.data == errno.ESRCH
        child.returncode = await asyncio.wait_for(reap_group(child.pid), 5)
        assert child.returncode == 11
