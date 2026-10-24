import asyncio
import io
import threading
from types import SimpleNamespace

import pytest
from keyring.errors import KeyringLocked
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static

import ursa.cli.tui.app as app_module
import ursa.util.crossplatform as crossplatform
from tests.cli._app_fakes import FakeHITL, emit_event
from tests.tui.utils import await_event, await_screen, await_workers, eventually
from ursa.cli.config import UrsaConfig
from ursa.cli.tui.app import UrsaTextualApp
from ursa.cli.tui.event_cards import EventCard, ExceptionCard, RunCommandCard
from ursa.cli.tui.turn import Turn
from ursa.cli.tui.widgets import (
    ActivityIndicator,
    AgentsScreen,
    InformationScreen,
    MessageCard,
    ModelScreen,
    PromptArea,
    TermsScreen,
    WelcomeBanner,
)


async def test_agent_descriptions_load_without_blocking_input(tmp_path):
    started = threading.Event()
    release = threading.Event()
    ui_thread = threading.get_ident()
    loader_threads = []

    class SlowAgent:
        @property
        def description(self):
            loader_threads.append(threading.get_ident())
            started.set()
            assert threading.get_ident() != ui_thread
            assert release.wait(10), "Description loading was never released"
            return "Description loaded in the background."

    hitl = FakeHITL(tmp_path)
    hitl.agents = {"chat": SlowAgent()}

    async def get_agent(name):
        return hitl.agents[name]

    hitl.get_agent = get_agent
    app = UrsaTextualApp(hitl)
    async with app.run_test(size=(100, 36)) as pilot:
        try:
            await pilot.press("/", "a", "g", "e", "n", "t", "s", "enter")
            await await_event(pilot, started)
            assert loader_threads and ui_thread not in loader_threads
            await pilot.press("x")
            assert app.query_one(PromptArea).text == "x"
        finally:
            release.set()
        screen = await await_screen(pilot, AgentsScreen)
        assert screen.agents[0].description == (
            "Description loaded in the background."
        )
        await await_workers(app, pilot)


async def test_agent_description_failure_is_reported(tmp_path, monkeypatch):
    class BrokenAgent:
        @property
        def description(self):
            raise ImportError("Agent dependency unavailable")

    hitl = FakeHITL(tmp_path)
    hitl.agents = {"chat": BrokenAgent()}
    app = UrsaTextualApp(hitl)
    notices = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **kwargs: notices.append((message, kwargs)),
    )
    async with app.run_test() as pilot:
        await app._show_command("agents")
        await await_workers(app, pilot)
        assert len(notices) == 1
        message, options = notices[0]
        assert message == "Agent dependency unavailable"
        assert options["severity"] == "error"
        assert options["title"] == "Unable to load agents"
        assert not isinstance(app.screen, AgentsScreen)
        await pilot.press("x")
        assert app.query_one(PromptArea).text == "x"


@pytest.mark.parametrize("cancel_unlock", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_keychain_unlock_precedes_tui_startup(
    monkeypatch, cancel_unlock, configured
):
    calls = []
    expected_username = "hosted" if configured else "__unlock__"

    def read_password(service, username):
        assert service == "ursa"
        assert username == expected_username
        calls.append(username)
        if cancel_unlock:
            raise KeyringLocked("Unlock cancelled")

    async def close():
        calls.append("close")

    monkeypatch.setattr(
        "ursa.util.secrets.get_keyring",
        lambda: SimpleNamespace(get_password=read_password),
    )
    monkeypatch.setattr(
        app_module,
        "UrsaTextualApp",
        lambda hitl: SimpleNamespace(run=lambda: calls.append("run")),
    )
    config = UrsaConfig(
        inference_providers={"hosted": {"api_key": {"keyring": True}}},
        llm_model={"inference_provider": "hosted"},
        mcp_servers={
            "tools": {
                "url": "https://example.test/mcp",
                "headers": {"Authorization": {"keyring": True}},
            }
        },
    ).resolve()
    if not configured:
        config = UrsaConfig()
    hitl = SimpleNamespace(config=config, aclose=close)
    if cancel_unlock:
        with pytest.raises(KeyringLocked, match="Unlock cancelled"):
            app_module.run_textual(hitl)
        assert calls == [expected_username, "close"]
    else:
        app_module.run_textual(hitl)
        assert calls == [expected_username, "run", "close"]


def test_copy_bindings_are_uniform_and_global():
    bindings = {
        binding.key: binding
        for binding in UrsaTextualApp._effective_bindings(UrsaTextualApp)
    }

    assert bindings["ctrl+c"].action != "copy_text"
    for key in ("ctrl+shift+c", "super+c"):
        assert bindings[key].action == "copy_text"
        assert bindings[key].priority


async def test_app_shutdown_closes_all_terminals(tmp_path, monkeypatch):
    closed = False

    class Manager:
        async def close_all(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(app_module, "term_manager", Manager())
    hitl = FakeHITL(tmp_path)
    app = UrsaTextualApp(hitl)

    async with app.run_test():
        pass

    assert closed
    assert hitl.closed


async def test_welcome_banner_starts_at_top_of_conversation(tmp_path):
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.pause()
        conversation = app.query_one("#conversation", VerticalScroll)
        banner = app.query_one(WelcomeBanner)

        assert banner.region.y == conversation.content_region.y

        turn = Turn("short conversation", tmp_path)
        await conversation.mount(turn)
        await turn.add_response("Short response")
        await pilot.pause()

        await eventually(
            pilot, lambda: banner.region.y == conversation.content_region.y
        )
        assert banner.region.y == conversation.content_region.y


async def test_prompt_submission_events_and_history(tmp_path):
    hitl = FakeHITL(tmp_path)

    async def run_agent(name, prompt, callbacks=None):
        hitl.calls.append((name, prompt))
        handler = callbacks[0]
        await emit_event(
            handler,
            tool="read_file",
            stage="read",
            message="Reading file",
            path="src/example.py",
        )
        await handler.on_llm_end(
            SimpleNamespace(
                llm_output={
                    "token_usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 7,
                        "total_tokens": 37,
                        "prompt_tokens_details": {"cached_tokens": 12},
                    }
                }
            )
        )
        return "**Finished**"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("h", "e", "l", "l", "o", "enter")
        await pilot.pause()

        await eventually(pilot, lambda: hitl.calls == [("chat", "hello")])
        assert hitl.calls == [("chat", "hello")]
        messages = list(app.query(MessageCard))
        assert len(messages) == 2
        assert messages[0].styles.background != messages[1].styles.background
        assert messages[1].content == "**Finished**"
        assert len(app.query(EventCard)) == 1
        assert app.total_tokens == 37
        assert app.input_tokens == 30
        assert app.output_tokens == 7
        assert app.cached_tokens == 12
        status = str(app.query_one("#status", Static).content)
        assert "37 tokens" in status
        assert "input" not in status
        assert "output" not in status
        assert "cached" not in status
        turn = app.query_one(Turn)
        assert turn.token_usage == 37
        assert isinstance(list(turn.children)[-3], ActivityIndicator)
        assert isinstance(list(turn.children)[-2], MessageCard)
        assert list(turn.children)[-1].has_class("turn-end-marker")
        roles = list(app.query(".message-role"))
        assert len(roles) == 1
        assert str(roles[0].content) == "URSA"
        for message in app.query(MessageCard):
            markdown = message.query_one(Markdown)
            assert list(markdown.children)[-1].styles.margin.bottom == 0

        prompt = app.query_one(PromptArea)
        await pilot.press("up")
        assert prompt.text == "hello"


async def test_agent_exception_card_expands_to_full_traceback(tmp_path):
    hitl = FakeHITL(tmp_path)

    async def run_agent(_name, _prompt, callbacks=None):
        raise RuntimeError("provider disconnected")

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("h", "e", "l", "l", "o", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        card = app.query_one(ExceptionCard)
        assert card.lines == ["RuntimeError: provider disconnected"]
        assert len(card.details) == 1
        assert "Traceback (most recent call last):" in card.details[0]
        assert "in run_agent" in card.details[0]
        assert 'raise RuntimeError("provider disconnected")' in card.details[0]
        assert card.details[0].endswith("RuntimeError: provider disconnected\n")
        assert not card.expanded

        class Click:
            def stop(self):
                pass

        card.on_click(Click())
        await pilot.pause()
        await eventually(pilot, lambda: card.expanded)
        assert card.expanded
        rich_traceback = card.query_one(".exception-traceback", Static)
        assert not rich_traceback.has_class("hidden")
        assert type(rich_traceback.content).__name__ == "Traceback"
        assert rich_traceback.content.trace.stacks[-1].exc_value == (
            "provider disconnected"
        )


async def test_command_events_from_a_worker_thread_update_the_ui(tmp_path):
    hitl = FakeHITL(tmp_path)

    async def run_agent(_name, _prompt, callbacks=None):
        handler = callbacks[0]

        def emit_command_event():
            asyncio.run(
                emit_event(
                    handler,
                    {
                        "tool": "run_command",
                        "stage": "execute",
                        "phase": "start",
                        "message": "Running command",
                        "query": "pwd",
                        "tool_call_id": "pwd-command",
                    },
                )
            )

        await asyncio.to_thread(emit_command_event)
        return "Command finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("r", "u", "n", "enter")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        card = app.query_one(RunCommandCard)
        assert card.command == "pwd"
        assert len(app.query(MessageCard)) == 2


async def test_turn_spinner_animates_and_shows_reasoning_while_agent_runs(
    tmp_path,
):
    hitl = FakeHITL(tmp_path)
    release_agent = asyncio.Event()

    async def run_agent(_name, _prompt, callbacks=None):
        await callbacks[0].on_llm_new_token(
            "",
            chunk=SimpleNamespace(
                message=SimpleNamespace(
                    additional_kwargs={
                        "reasoning_content": "Inspecting the request"
                    }
                )
            ),
        )
        await release_agent.wait()
        return "Finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("w", "a", "i", "t", "enter")
        await pilot.pause()
        activity = app.query_one(ActivityIndicator)
        spinner = activity.query_one(".activity-spinner", Static)
        label = activity.query_one(".activity-text", Static)
        done_mark = activity.query_one(".activity-done-mark", Static)
        first_frame = str(spinner.content)
        assert first_frame in ActivityIndicator.FRAMES
        assert str(label.content) == "Inspecting the request"

        assert await eventually(
            pilot, lambda: str(spinner.content) != first_frame
        )
        assert str(spinner.content) in ActivityIndicator.FRAMES

        release_agent.set()
        assert await eventually(pilot, lambda: not app.workers)
        assert str(spinner.content) == ""
        assert str(label.content) == ""
        assert str(done_mark.content) == ""
        assert activity.has_class("hidden")
        assert not activity.has_class("done")

        activity.finish(elapsed=31, tokens=1234)
        assert str(label.content) == "Done in 31s and 1,234 tokens"
        assert str(done_mark.content)
        assert not activity.has_class("hidden")
        assert activity.has_class("done")
        assert label.styles.content_align == ("right", "middle")
        activity.finish(elapsed=30, tokens=1234)
        assert str(label.content) == ""
        assert str(done_mark.content) == ""
        assert activity.has_class("hidden")


async def test_ctrl_c_reports_that_running_agent_cannot_be_cancelled(
    tmp_path, monkeypatch
):
    hitl = FakeHITL(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_agent(_name, _prompt, callbacks=None):
        started.set()
        await release.wait()
        return "Finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)
    notifications = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **kwargs: notifications.append((message, kwargs)),
    )

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("w", "a", "i", "t", "enter")
        await started.wait()
        prompt = app.query_one(PromptArea)
        assert not prompt.disabled
        assert app._agent_running

        await pilot.press("ctrl+c")
        assert await eventually(pilot, lambda: len(notifications) == 1)

        assert not prompt.disabled
        assert app._agent_running
        assert any(worker.group == "agent" for worker in app.workers)
        assert "not supported" in notifications[0][0]
        assert "Ctrl+D" in notifications[0][0]
        assert notifications[0][1]["severity"] == "warning"

        release.set()
        await app.workers.wait_for_complete()
        assert await eventually(pilot, lambda: not prompt.disabled)
        assert not app._agent_running


async def test_active_turn_allows_commands_but_blocks_models_and_prompts(
    tmp_path, monkeypatch
):
    hitl = FakeHITL(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_agent(name, prompt, callbacks=None):
        hitl.calls.append((name, prompt))
        started.set()
        await release.wait()
        return "Finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)
    notifications = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **kwargs: notifications.append((message, kwargs)),
    )

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("w", "a", "i", "t", "enter")
        await started.wait()
        prompt = app.query_one(PromptArea)
        assert not prompt.disabled

        commands = app._hotlist_candidates("/")
        assert any(choice.startswith("status ") for choice in commands)
        assert any(choice.startswith("terms ") for choice in commands)
        assert any(choice.startswith("theme ") for choice in commands)
        assert not any(choice.startswith("models ") for choice in commands)

        await app._show_command("status")
        await pilot.pause()
        assert isinstance(app.screen, InformationScreen)
        await pilot.press("escape")
        await pilot.pause()

        await app._show_command("terms")
        await pilot.pause()
        assert isinstance(app.screen, TermsScreen)
        await pilot.press("escape")
        await pilot.pause()

        await app._show_command("models")
        await pilot.pause()
        assert not isinstance(app.screen, ModelScreen)
        assert "cannot be changed" in notifications[-1][0]

        await pilot.press("n", "e", "x", "t", "enter")
        await pilot.pause()
        assert hitl.calls == [("chat", "wait")]
        assert prompt.text == "next"
        assert "another prompt" in notifications[-1][0]

        release.set()
        await app.workers.wait_for_complete()


async def test_clear_conversation_is_refused_during_active_turn(
    tmp_path, monkeypatch
):
    hitl = FakeHITL(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_agent(_name, _prompt, callbacks=None):
        started.set()
        await release.wait()
        return "Finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)
    notifications = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **kwargs: notifications.append((message, kwargs)),
    )

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("w", "a", "i", "t", "enter")
        await started.wait()
        turn = app.query_one(Turn)

        await pilot.press("ctrl+l")
        await pilot.pause()

        await eventually(pilot, lambda: turn.is_mounted)
        assert turn.is_mounted
        assert "not allowed" in notifications[0][0]
        assert "Ctrl+D" in notifications[0][0]
        release.set()
        await pilot.pause()


async def test_quitting_waits_for_active_agent_then_exits(
    tmp_path, monkeypatch
):
    hitl = FakeHITL(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def run_agent(_name, _prompt, callbacks=None):
        started.set()
        await release.wait()
        finished.set()
        return "Finished"

    hitl.run_agent = run_agent
    app = UrsaTextualApp(hitl)
    notifications = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, **kwargs: notifications.append((message, kwargs)),
    )

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("w", "a", "i", "t", "enter")
        await started.wait()
        await pilot.press("ctrl+q")
        await pilot.pause()

        assert not app._exit
        assert notifications
        assert "active turn finishes" in notifications[0][0]
        assert "Ctrl+D" in notifications[0][0]

        release.set()
        await finished.wait()
        await pilot.pause()

    await eventually(pilot, lambda: app._exit)
    assert app._exit


async def test_command_arrows_navigate_turn_markers_and_end_anchor(tmp_path):
    hitl = FakeHITL(tmp_path)
    app = UrsaTextualApp(hitl)

    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.press("o", "n", "e", "enter")
        await pilot.pause()
        await pilot.press("t", "w", "o", "enter")
        await pilot.pause()

        markers = app._turn_markers()
        assert len(markers) == 8
        assert [
            marker.role
            if isinstance(marker, MessageCard)
            else "end"
            if marker.has_class("turn-end-marker")
            else "activity"
            for marker in markers
        ] == [
            "user",
            "activity",
            "assistant",
            "end",
            "user",
            "activity",
            "assistant",
            "end",
        ]

        await pilot.press("alt+down")
        assert app._turn_navigation_marker is markers[7]
        await pilot.press("alt+up")
        assert app._turn_navigation_marker is markers[6]
        await pilot.press("alt+up")
        assert app._turn_navigation_marker is markers[5]
        await pilot.press("alt+up")
        assert app._turn_navigation_marker is markers[4]
        await pilot.press("alt+down")
        assert app._turn_navigation_marker is markers[5]


async def test_turn_navigation_changes_real_scroll_position(tmp_path):
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test(size=(80, 20)) as pilot:
        for index in range(6):
            await pilot.press(*str(index), "enter")
            await pilot.pause()
        conversation = app.query_one("#conversation", VerticalScroll)
        bottom = conversation.scroll_y
        assert bottom > 0

        await pilot.press("alt+down")
        await pilot.pause()
        await eventually(
            pilot,
            lambda: app._turn_navigation_marker is app._turn_markers()[-1],
        )
        assert app._turn_navigation_marker is app._turn_markers()[-1]
        assert conversation.scroll_y == conversation.max_scroll_y
        assert conversation.is_anchored

        # Several markers from the latest turns may already be visible at the
        # maximum scroll offset. Cross into an earlier turn before asserting
        # that the viewport moved.
        await pilot.press(*(["alt+up"] * 20))
        await pilot.pause()
        assert conversation.scroll_y < bottom


async def test_new_cards_follow_bottom_without_moving_scrolled_view(tmp_path):
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test(size=(80, 20)) as pilot:
        conversation = app.query_one("#conversation", VerticalScroll)
        turn = Turn("test", tmp_path)
        await conversation.mount(turn)

        for index in range(12):
            await app.add_turn_event(
                turn,
                {
                    "type": "custom",
                    "tool": f"tool-{index}",
                    "phase": "start",
                },
            )
            await pilot.pause()

        assert await eventually(
            pilot,
            lambda: conversation.scroll_y == conversation.max_scroll_y,
        )

        conversation.scroll_to(
            y=max(0, conversation.scroll_y - 3),
            animate=False,
            immediate=True,
        )
        await pilot.pause()
        scrolled_position = conversation.scroll_y
        assert scrolled_position < conversation.max_scroll_y

        await app.add_turn_event(
            turn,
            {
                "type": "custom",
                "tool": "one-more-tool",
                "phase": "start",
            },
        )
        await pilot.pause()

        assert conversation.scroll_y == pytest.approx(scrolled_position)


async def test_user_scroll_cancels_initial_anchor_transition(tmp_path):
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test(size=(80, 20)) as pilot:
        conversation = app.query_one("#conversation", VerticalScroll)
        turn = Turn("test", tmp_path)
        await conversation.mount(turn)

        for index in range(12):
            await app.add_turn_event(
                turn,
                {
                    "type": "custom",
                    "tool": f"tool-{index}",
                    "phase": "start",
                },
            )
            await pilot.pause()
            if conversation.max_scroll_y > 0:
                break

        # Start a fresh transition synchronously now that overflow is known.
        # On slower CI hosts the original 150 ms animation can otherwise
        # finish during ``pilot.pause`` before the test gets to observe it.
        app._reset_conversation_auto_follow(conversation)
        app._anchor_conversation_if_overflowing()
        assert app._conversation_anchor_transition
        conversation.scroll_home(animate=False, immediate=True)
        await eventually(
            pilot,
            lambda: not conversation.is_anchored,
            description="the user scroll to cancel conversation anchoring",
        )

        assert not conversation.is_anchored
        scrolled_position = conversation.scroll_y
        await app.add_turn_event(
            turn,
            {
                "type": "custom",
                "tool": "after-interruption",
                "phase": "start",
            },
        )
        await pilot.pause()

        assert conversation.scroll_y == pytest.approx(scrolled_position)
        assert conversation.scroll_y < conversation.max_scroll_y

        await app.submit_prompt(PromptArea.Submitted("next prompt"))
        await app.workers.wait_for_complete()
        await eventually(
            pilot,
            lambda: conversation.is_anchored,
            description="the next prompt to restore conversation anchoring",
        )

        assert conversation.is_anchored
        assert conversation.scroll_y == conversation.max_scroll_y


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("#plan\tinspect this", ("plan", "inspect this")),
        ("#plan\ninspect this\ncarefully", ("plan", "inspect this\ncarefully")),
        ("#plan", ("plan", "")),
        ("#missing inspect this", ("chat", "#missing inspect this")),
    ],
)
def test_hash_agent_routing_accepts_whitespace_and_multiline_prompts(
    tmp_path, prompt, expected
):
    app = UrsaTextualApp(FakeHITL(tmp_path))

    assert app._route_prompt(prompt) == expected


def test_copy_to_clipboard_prefers_platform_tool_when_available(
    tmp_path, monkeypatch
):
    app = UrsaTextualApp(FakeHITL(tmp_path))
    fallback = []
    monkeypatch.setattr(crossplatform, "copy_to_clipboard", lambda text: True)
    monkeypatch.setattr(
        app_module.App,
        "copy_to_clipboard",
        lambda self, text: fallback.append(text),
    )

    app.copy_to_clipboard("hello")

    assert fallback == []
    assert app.clipboard == "hello"


def test_copy_to_clipboard_uses_osc52_when_platform_copy_unavailable(
    tmp_path, monkeypatch
):
    app = UrsaTextualApp(FakeHITL(tmp_path))
    fallback = []
    monkeypatch.setattr(crossplatform, "copy_to_clipboard", lambda text: False)
    monkeypatch.setattr(
        app_module.App,
        "copy_to_clipboard",
        lambda self, text: fallback.append(text),
    )

    app.copy_to_clipboard("hello")

    assert fallback == ["hello"]
    assert app.clipboard == "hello"


def test_one_shot_routes_hash_agent_and_writes_response(tmp_path):
    class OneShotHITL(FakeHITL):
        async def run_agent(self, name, prompt, callbacks=None):
            self.calls.append((name, prompt))
            return "One-shot result"

        async def aclose(self):
            assert "One-shot result" in output.getvalue()
            await super().aclose()

    hitl = OneShotHITL(tmp_path)
    output = io.StringIO()

    result = app_module.run_textual_once(
        hitl, "#plan inspect this", stdout=output
    )

    assert result == "One-shot result"
    assert hitl.calls == [("plan", "inspect this")]
    assert hitl.closed
    assert "One-shot result" in output.getvalue()


async def test_update_status_survives_absent_status_widget(tmp_path):
    # The agent worker's tail calls _update_status; when teardown has
    # already pruned the status widget, the bare query crashed the
    # worker and surfaced as WorkerFailed at run_test exit, after every
    # test assertion had passed (the recurring Windows CI signature).
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test(size=(100, 36)) as pilot:
        await app.query_one("#status").remove()
        await pilot.pause()

        app._update_status("ready")
