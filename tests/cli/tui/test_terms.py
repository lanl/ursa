"""Tests for the session picker and the single, live terminal pane."""

import asyncio

from rich.text import Text  # noqa: TID251
from textual.containers import ScrollableContainer, VerticalScroll
from textual.widgets import OptionList, Static

from tests.cli._app_fakes import FakeHITL
from tests.tui.utils import await_screen, eventually
from ursa.cli.tui.app import UrsaTextualApp
from ursa.cli.tui.event_cards import TermCard
from ursa.cli.tui.event_handler import TextualEventHandler
from ursa.cli.tui.turn import Turn
from ursa.cli.tui.widgets import PromptArea, TermsScreen


class Terminals:
    def __init__(self, **screens: str):
        self.screens = screens
        self.calls: list[str] = []

    def ids(self):
        return tuple(self.screens)

    async def styled_screen(self, term_id: str):
        self.calls.append(term_id)
        return self.screens[term_id]


async def test_slash_terms_shows_only_selected_live_screen(
    tmp_path, monkeypatch
):
    terminals = Terminals(first="first frame", newest="\x1b[7mselected\x1b[0m")
    monkeypatch.setattr("ursa.tools.terminal.term_manager", terminals)
    app = UrsaTextualApp(FakeHITL(tmp_path))

    async with app.run_test() as pilot:
        await pilot.press("/", "t", "e", "r", "m", "s", "enter")
        screen = await await_screen(pilot, TermsScreen)
        picker = screen.query_one(OptionList)
        pane = screen.query_one("#terminal-screen", Static)
        await eventually(pilot, lambda: str(pane.content) == "selected")
        assert isinstance(pane.content, Text)
        assert pane.content.get_style_at_offset(app.console, 0).reverse
        assert set(terminals.calls) == {"newest"}

        picker.focus()
        await pilot.press("up")
        await eventually(pilot, lambda: str(pane.content) == "first frame")
        previous_calls = len(terminals.calls)
        terminals.screens["first"] = "new frame"
        await eventually(pilot, lambda: str(pane.content) == "new frame")
        assert set(terminals.calls[previous_calls:]) == {"first"}

        await pilot.press("escape")
        assert app.focused is app.query_one(PromptArea)
        closed_calls = len(terminals.calls)
        await pilot.pause(0.3)
        assert len(terminals.calls) == closed_calls


async def test_picker_handles_sessions_appearing_and_disappearing(tmp_path):
    terminals = Terminals()
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test() as pilot:
        await app.push_screen(TermsScreen(terminals))
        picker = app.screen.query_one(OptionList)
        pane = app.screen.query_one("#terminal-screen", Static)
        assert str(pane.content) == "No managed terminal sessions."

        terminals.screens["first"] = "First"
        await eventually(pilot, lambda: str(pane.content) == "First")
        terminals.screens["second"] = "Second"
        await eventually(pilot, lambda: picker.option_count == 2)
        assert picker.highlighted_option.id == "first"

        del terminals.screens["first"]
        await eventually(pilot, lambda: str(pane.content) == "Second")
        terminals.screens.clear()
        await eventually(pilot, lambda: picker.option_count == 0)
        assert str(pane.content) == "No managed terminal sessions."


async def test_live_pane_follows_bottom_until_user_scrolls_up(tmp_path):
    rows = "\n".join(f"line {n}" for n in range(60))
    terminals = Terminals(first=rows, second=rows)
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(TermsScreen(terminals))
        pane = app.screen.query_one("#terminal-screen", Static)
        viewport = app.screen.query_one(
            "#terminal-viewport", ScrollableContainer
        )

        def at_bottom():
            return viewport.max_scroll_y > 0 and viewport.is_vertical_scroll_end

        await eventually(pilot, at_bottom)
        old_end = viewport.max_scroll_y
        terminals.screens["second"] += "\nanother line"
        await eventually(
            pilot, lambda: viewport.max_scroll_y > old_end and at_bottom()
        )

        viewport.focus()
        await pilot.press("home")
        await eventually(pilot, lambda: viewport.scroll_y == 0)
        terminals.screens["second"] += "\nwhile reading"
        await eventually(
            pilot, lambda: str(pane.content).endswith("while reading")
        )
        assert viewport.scroll_y == 0

        await pilot.press("end")
        await eventually(pilot, at_bottom)
        old_end = viewport.max_scroll_y
        terminals.screens["second"] += "\nback to live"
        await eventually(
            pilot, lambda: viewport.max_scroll_y > old_end and at_bottom()
        )

        await pilot.press("home")
        await eventually(pilot, lambda: viewport.scroll_y == 0)
        app.screen.query_one(OptionList).focus()
        await pilot.press("up")
        await eventually(
            pilot, lambda: str(pane.content) == rows and at_bottom()
        )


async def test_foreground_transcript_updates_and_can_switch_to_live_session(
    tmp_path,
):
    commands = ["$ first\n" + "\n".join(f"row {i}" for i in range(60))]
    terminals = Terminals(live="Live output")
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(TermsScreen(terminals, transcript=commands))
        picker = app.screen.query_one(OptionList)
        pane = app.screen.query_one("#terminal-screen", Static)
        viewport = app.screen.query_one(
            "#terminal-viewport", ScrollableContainer
        )
        assert str(picker.highlighted_option.prompt) == "Turn commands"
        await eventually(
            pilot,
            lambda: str(pane.content) == commands[0]
            and viewport.is_vertical_scroll_end,
        )
        assert not terminals.calls

        viewport.focus()
        await pilot.press("home")
        await eventually(pilot, lambda: viewport.scroll_y == 0)
        commands.append("$ second\nSecond output")
        await eventually(
            pilot, lambda: str(pane.content).endswith(commands[-1])
        )
        assert viewport.scroll_y == 0

        picker.focus()
        await pilot.press("down")
        await eventually(pilot, lambda: str(pane.content) == "Live output")
        commands.append("$ third\nThird output")
        await pilot.press("up")
        await eventually(
            pilot, lambda: str(pane.content).endswith(commands[-1])
        )
        assert set(terminals.calls) == {"live"}


async def test_requested_session_is_selected_immediately(tmp_path, monkeypatch):
    terminals = Terminals(older="Older", newest="Newest")
    monkeypatch.setattr("ursa.tools.terminal.term_manager", terminals)
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test() as pilot:
        chat = app.screen
        await app._open_terms("older")
        picker = app.screen.query_one(OptionList)
        assert picker.highlighted_option.id == "older"
        pane = app.screen.query_one("#terminal-screen", Static)
        await eventually(pilot, lambda: str(pane.content) == "Older")
        del terminals.screens["older"]
        await eventually(pilot, lambda: app.screen is chat)
        assert set(terminals.calls) == {"older"}


async def test_stale_session_returns_to_chat(tmp_path, monkeypatch):
    terminals = Terminals(unrelated="Other")
    monkeypatch.setattr("ursa.tools.terminal.term_manager", terminals)
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test() as pilot:
        messages = []
        monkeypatch.setattr(
            app, "notify", lambda text, **kwargs: messages.append(text)
        )
        chat = app.screen
        await app._open_terms("missing")
        await eventually(pilot, lambda: app.screen is chat)
        assert messages == ["Terminal missing is closed."]
        assert not terminals.calls


async def test_slow_read_ends_when_browser_closes(tmp_path):
    started, stopped = asyncio.Event(), asyncio.Event()

    class SlowTerminal(Terminals):
        async def styled_screen(self, term_id: str):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test() as pilot:
        await app.push_screen(TermsScreen(SlowTerminal(term="")))
        await eventually(pilot, started.is_set)
        await pilot.press("q")
        await eventually(pilot, stopped.is_set)


async def test_term_card_click_opens_its_session(tmp_path, monkeypatch):
    terminals = Terminals(aaaa1111="first frame", bbbb2222="newest frame")
    monkeypatch.setattr("ursa.tools.terminal.term_manager", terminals)
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test(size=(100, 32)) as pilot:
        turn = Turn("run a terminal", tmp_path)
        await app.query_one("#conversation", VerticalScroll).mount(turn)
        handler = TextualEventHandler(app, turn)
        await handler.on_tool_start(
            {"name": "term"}, "", run_id="launch", inputs={"cmd": "top"}
        )
        await handler.on_tool_end({"term_id": "aaaa1111"}, run_id="launch")
        card = turn.query_one(TermCard)
        turn.set_card_details_expanded(True)
        await pilot.pause()
        hint = card.query_one(".event-expand-hint", Static)
        assert str(hint.content) == "Click to view"
        assert not card.expanded
        assert not terminals.calls
        await pilot.click(hint, offset=(1, 0))
        screen = await await_screen(pilot, TermsScreen)
        pane = screen.query_one("#terminal-screen", Static)
        await eventually(pilot, lambda: str(pane.content) == "first frame")
        assert screen.query_one(OptionList).highlighted_option.id == "aaaa1111"
        assert set(terminals.calls) == {"aaaa1111"}
        await pilot.press("escape")
        assert app.focused is app.query_one(PromptArea)


async def test_completed_launches_open_a_shared_transcript(
    tmp_path, monkeypatch
):
    terminals = Terminals(aaaa1111="other live session")
    monkeypatch.setattr("ursa.tools.terminal.term_manager", terminals)
    app = UrsaTextualApp(FakeHITL(tmp_path))
    async with app.run_test(size=(100, 32)) as pilot:
        turn = Turn("simulate the pendulum", tmp_path)
        await app.query_one("#conversation", VerticalScroll).mount(turn)
        handler = TextualEventHandler(app, turn)
        for cmd, output in [
            ("which julia", "/opt/homebrew/bin/julia"),
            ("pwd", "Workspace: /tmp/simulation"),
        ]:
            await handler.on_tool_start(
                {"name": "term"}, "", run_id=cmd, inputs={"cmd": cmd}
            )
            await handler.on_tool_end(output, run_id=cmd)
        card = turn.query_one(TermCard)
        assert len(turn.cards) == 1
        hint = card.query_one(".event-expand-hint", Static)
        assert str(hint.content) == "Click to view"
        await pilot.pause()
        await pilot.click(hint)
        screen = await await_screen(pilot, TermsScreen)
        pane = screen.query_one("#terminal-screen", Static)
        await eventually(
            pilot, lambda: "Workspace: /tmp/simulation" in str(pane.content)
        )
        assert "$ which julia\n/opt/homebrew/bin/julia" in str(pane.content)
        assert not terminals.calls
