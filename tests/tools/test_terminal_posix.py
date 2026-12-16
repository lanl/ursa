"""Exit status and process-group ownership for the POSIX terminal reaper."""

import asyncio
import errno
import os
import select
import signal
import socket
import subprocess
from contextlib import closing
from unittest.mock import Mock, call

import pytest

from ursa.tools.terminal import posix
from ursa.tools.terminal.posix import reap_group

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="POSIX process groups"
)


async def test_waitid_polls_without_releasing_the_group_leader(monkeypatch):
    system = Mock(P_PID=1, WEXITED=2, WNOHANG=4, WNOWAIT=8)
    system.waitid.side_effect = [None, object()]
    system.waitpid.return_value = (123, 7 << 8)
    system.waitstatus_to_exitcode = os.waitstatus_to_exitcode
    monkeypatch.setattr(posix, "os", system)

    assert await reap_group(123) == 7
    poll = call.waitid(
        system.P_PID, 123, system.WEXITED | system.WNOHANG | system.WNOWAIT
    )
    assert system.mock_calls == [
        poll,
        poll,
        call.killpg(123, signal.SIGKILL),
        call.waitpid(123, 0),
    ]


@pytest.mark.parametrize("already_exited", [False, True])
async def test_kqueue_reaps_only_after_exit_notification(
    monkeypatch, already_exited
):
    # Exercise the macOS fallback on hosts without a native kqueue. A real
    # descriptor lets the event loop deliver the deferred notification.
    system = Mock(spec=["killpg", "waitpid", "waitstatus_to_exitcode"])
    system.waitpid.return_value = (123, 7 << 8)
    system.waitstatus_to_exitcode = os.waitstatus_to_exitcode
    monkeypatch.setattr(posix, "os", system)
    events = Mock(KQ_EV_ADD=1, KQ_EV_ONESHOT=2)
    monkeypatch.setattr(posix, "select", events)
    queue = events.kqueue.return_value
    queue.control.return_value = [object()] if already_exited else []
    reader, writer = socket.socketpair()
    with reader, writer:
        queue.fileno.return_value = reader.fileno()
        task = asyncio.create_task(reap_group(123))
        await asyncio.sleep(0)
        if already_exited:
            assert task.done()
            queue.fileno.assert_not_called()
        else:
            system.killpg.assert_not_called()
            system.waitpid.assert_not_called()
            writer.sendall(b"exit")
        assert await asyncio.wait_for(task, 2) == 7
        assert not asyncio.get_running_loop().remove_reader(reader.fileno())

    events.kevent.assert_called_once_with(
        123,
        filter=events.KQ_FILTER_PROC,
        flags=events.KQ_EV_ADD | events.KQ_EV_ONESHOT,
        fflags=events.KQ_NOTE_EXIT,
    )
    queue.control.assert_called_once_with([events.kevent.return_value], 1, 0)
    queue.close.assert_called_once_with()
    assert system.mock_calls == [
        call.killpg(123, signal.SIGKILL),
        call.waitpid(123, 0),
    ]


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
