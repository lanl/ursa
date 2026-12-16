import asyncio

from langchain_core.messages import ToolMessage
from textual.containers import VerticalScroll
from textual.widgets import Static

from ursa.cli.tui.app import UrsaTextualApp
from ursa.cli.tui.event_cards import TermCard, ToolCallCard
from ursa.cli.tui.event_handler import TextualEventHandler
from ursa.cli.tui.turn import Turn
from ursa.cli.tui.widgets import ActivityIndicator


async def test_events_without_callback_ids_and_invalid_session_inputs(
    app: UrsaTextualApp, tmp_path
):
    async with app.run_test():
        turn = Turn("inspect terminal", tmp_path)
        await app.query_one("#conversation", VerticalScroll).mount(turn)
        read = {"tool": "term_read", "term_id": "aaaa1111"}
        for phase in ("start", "end", "start", "error"):
            await turn.event({**read, "phase": phase})
        card = turn.query_one(TermCard)
        assert (card.call_count, card.error_count) == (2, 1)
        assert (
            str(card.query_one(".term-card-error", Static).content)
            == "term_read failed"
        )

        await turn.event({
            **read,
            "term_id": "bad",
            "phase": "error",
            "error": "Invalid ID",
        })
        assert turn.query_one(ToolCallCard).is_mounted
        assert len(turn.query(TermCard)) == 1


async def test_interleaved_tools_group_by_session_within_each_turn(
    app: UrsaTextualApp, tmp_path
):
    async with app.run_test():
        conversation = app.query_one("#conversation", VerticalScroll)
        turn = Turn("run and inspect", tmp_path)
        await conversation.mount(turn)
        handler = TextualEventHandler(app, turn)
        first, second = "aaaa1111", "bbbb2222"
        await handler.on_tool_start(
            {"name": "term"}, "", run_id="launch", inputs={"cmd": "top"}
        )
        await asyncio.gather(
            *(
                handler.on_tool_start(
                    {"name": tool},
                    "",
                    run_id=run_id,
                    inputs={"term_id": term_id},
                )
                for tool, run_id, term_id in [
                    ("term_read", "read", first),
                    ("term_send", "send", first),
                    ("term_read", "other", second),
                ]
            )
        )
        # The launch resolves after another callback already created its card.
        await handler.on_tool_end(
            ToolMessage(
                content='{"term_id": "aaaa1111"}',
                artifact={"term_id": first},
                tool_call_id="launch",
            ),
            run_id="launch",
        )
        await handler.on_tool_end({"text": "ready"}, run_id="read")
        await handler.on_tool_error(ValueError("input failed"), run_id="send")
        await handler.on_tool_end({"text": "other"}, run_id="other")

        card = turn.cards[f"term:{first}"]
        other = turn.cards[f"term:{second}"]
        assert isinstance(card, TermCard) and isinstance(other, TermCard)
        assert (card.call_count, other.call_count) == (3, 1)
        assert card.command == "top"
        assert card.error_count == 1
        assert len(turn.cards) == len(turn.query(TermCard)) == 2
        assert not turn.query(ToolCallCard)

        next_turn = Turn("inspect again", tmp_path)
        await conversation.mount(next_turn)
        next_handler = TextualEventHandler(app, next_turn)
        await next_handler.on_tool_start(
            {"name": "term_read"}, "", run_id="again", inputs={"term_id": first}
        )
        await next_handler.on_tool_end({"text": "updated"}, run_id="again")
        assert next_turn.query_one(TermCard).call_count == 1
        assert card.call_count == 3


async def test_foreground_commands_share_click_to_view_transcript(
    app: UrsaTextualApp, tmp_path
):
    async with app.run_test():
        turn = Turn("inspect workspace", tmp_path)
        await app.query_one("#conversation", VerticalScroll).mount(turn)
        handler = TextualEventHandler(app, turn)
        commands = [
            ("command -v julia", "/usr/local/bin/julia"),
            ('printf "Workspace: "; pwd', "Workspace: /science/project"),
            ("cat data.json", '{"term_id": "abcd1234"}'),
            ("printf 'hello\\nworld'", "hello\nworld"),
        ]
        for i, (cmd, output) in enumerate(commands):
            await handler.on_tool_start(
                {"name": "term"}, "", run_id=str(i), inputs={"cmd": cmd}
            )
            assert not turn.query(ToolCallCard)
            activity = turn.query_one(ActivityIndicator).query_one(
                ".activity-text", Static
            )
            assert cmd in str(activity.content)
            await handler.on_tool_end(
                ToolMessage(content=output, tool_call_id=str(i)), run_id=str(i)
            )
            assert not turn.query(ToolCallCard)

        card = turn.query_one(TermCard)
        assert list(turn.cards) == [card.key]
        assert card.term_id is None and card.call_count == 4
        assert card.transcript == [
            f"$ {cmd}\n{output}" for cmd, output in commands
        ]
        turn.set_card_details_expanded(True)
        assert not card.expanded
        assert (
            str(card.query_one(".event-expand-hint", Static).content)
            == "Click to view"
        )


async def test_concurrent_launches_separate_foreground_failures_and_retained_sessions(
    app: UrsaTextualApp, tmp_path
):
    async with app.run_test():
        turn = Turn("start jobs", tmp_path)
        await app.query_one("#conversation", VerticalScroll).mount(turn)
        handler = TextualEventHandler(app, turn)
        for cmd in ["top", "missing", "watch"]:
            await handler.on_tool_start(
                {"name": "term"}, "", run_id=cmd, inputs={"cmd": cmd}
            )
        assert not turn.query(ToolCallCard)
        await handler.on_tool_end({"term_id": "aaaa1111"}, run_id="top")
        await handler.on_tool_error(
            ValueError("executable missing"), run_id="missing"
        )
        activity = turn.query_one(ActivityIndicator).query_one(
            ".activity-text", Static
        )
        assert "watch" in str(activity.content)
        await handler.on_tool_end({"term_id": "bbbb2222"}, run_id="watch")
        await handler.on_tool_start(
            {"name": "term"}, "", run_id="check", inputs={"cmd": "pwd"}
        )
        await handler.on_tool_end("/workspace", run_id="check")

        first, second = (
            turn.cards["term:" + session]
            for session in ["aaaa1111", "bbbb2222"]
        )
        assert isinstance(first, TermCard) and isinstance(second, TermCard)
        assert first.transcript is None and second.transcript is None
        assert (first.command, second.command) == ("top", "watch")
        foreground = turn.cards["term:foreground"]
        assert isinstance(foreground, TermCard)
        assert foreground.transcript == [
            "$ missing\nexecutable missing",
            "$ pwd\n/workspace",
        ]
        assert foreground.error_count == 1
        assert (
            str(foreground.query_one(".term-card-error", Static).content)
            == "executable missing"
        )
        assert len(turn.cards) == len(turn.query(TermCard)) == 3
        assert not turn.query(ToolCallCard)
