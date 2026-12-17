"""A path is public only within its hierarchy, even during a wait or teardown."""

import asyncio

import pytest

from tests.runtime.fixtures import runtime_request, set_hierarchy


@pytest.fixture
def runtime(runtime_factory):
    runtime, _ = runtime_factory()
    set_hierarchy(
        runtime,
        {"first": "root", "one": "root/worker", "extra": "root/other"},
    )
    set_hierarchy(runtime, {"second": "root", "two": "root/worker"})
    runtime._active_root_id = "second"
    return runtime


async def begin_wait(runtime, target, *, wait_all=False):
    task = asyncio.create_task(
        runtime_request(
            runtime,
            "first",
            "wait_for",
            target=target,
            timeout_seconds=2,
            wait_all=wait_all,
        )
    )
    await asyncio.sleep(0)
    assert "first" in runtime._wait_dependencies
    return task


async def stop_worker(runtime):
    await runtime_request(runtime, "first", "stop", target="worker")
    await asyncio.gather(*runtime._background_teardown_tasks)


async def test_root_delivery_stays_in_senders_hierarchy(runtime):
    runtime._mark_working("one", 1)
    waiting = await begin_wait(runtime, "worker")
    assert all(row.state == "Ready" for row in runtime.hierarchy_status())

    runtime._mark_working("second", 1)
    assert (
        await runtime_request(
            runtime, "two", "invoke", target="root", message="second team"
        )
        == "Message queued for root."
    )
    assert runtime.hierarchy_status()[0].pending_messages == 1
    assert await runtime_request(
        runtime, "second", "wait_for", target="worker", timeout_seconds=0
    ) == (
        "Received a message while waiting.\nSender: root/worker\nRecipient: root\n"
        "Exact message content:\nsecond team"
    )

    await runtime_request(
        runtime, "one", "invoke", target="root", message="first team"
    )
    assert await waiting == (
        "Received a message while waiting.\nSender: root/worker\nRecipient: root\n"
        "Exact message content:\nfirst team"
    )


@pytest.mark.parametrize("target", ["root/other", "one", "two"])
async def test_only_local_public_addresses_are_routable(runtime, target):
    with pytest.raises(KeyError, match="Unknown agent path"):
        await runtime_request(
            runtime, "second", "invoke", target=target, message="private"
        )
    assert not runtime._background_agent_tasks


async def test_stop_preserves_delivery_to_same_path_in_other_hierarchy(
    runtime, monkeypatch
):
    started = asyncio.Event()
    release = asyncio.Event()

    async def invoke(agent_id, prompt, **kwargs):
        assert agent_id == "two"
        started.set()
        await release.wait()
        return prompt

    monkeypatch.setattr(runtime._manager, "invoke", invoke)
    delivery = asyncio.create_task(
        runtime.run_active_agent("root/worker", "work")
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    await stop_worker(runtime)
    release.set()
    assert await delivery == "work"


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ("worker", "Agent root/worker was stopped."),
        ("other", "Agent root/other finished its work."),
        (
            ["worker", "other"],
            "All agents are ready for this wait: root/worker (stopped), root/other (finished).",
        ),
    ],
)
async def test_stop_only_affects_waits_for_removed_agents(
    runtime, targets, expected
):
    runtime._mark_working("one", 1)
    runtime._mark_working("extra", 1)
    waiting = await begin_wait(runtime, targets, wait_all=True)
    await stop_worker(runtime)
    if "other" in targets:
        assert runtime._wait_dependencies["first"]
        runtime._mark_working("extra", -1)
    assert await waiting == expected
    assert not runtime._wait_dependencies


async def test_wait_does_not_follow_replacement_at_same_path(runtime):
    runtime._mark_working("one", 1)
    waiting = await begin_wait(runtime, "worker")
    await stop_worker(runtime)
    set_hierarchy(
        runtime,
        {"first": "root", "replacement": "root/worker", "extra": "root/other"},
    )
    runtime._mark_working("replacement", 1)
    assert await waiting == "Agent root/worker was stopped."
