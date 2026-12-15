"""Acceptance tests for the text of a DSI reply.

Pre-registered before the fix. Chat models do not all return the content of a
reply as a string. Under OpenAI's Responses API, which the CLI turns on by
default for the ``openai`` and ``azure_openai`` providers, the content is a
list of blocks: text, and next to it reasoning items or function calls.
``DSIAgent`` stores that raw content as its ``response`` and strips it as a
string, so with such a model every question ends in ``AttributeError`` after
the model has answered.

The reply text must come back whatever shape the content has, the stored
``response`` must be the string its state declares, a reply reached through a
tool call must work too, and a string reply must behave as before.
"""

import pytest
from langchain_core.messages import AIMessage

from tests.agents.utils import ScriptedRecordingChatModel
from tests.conftest import extraskip

ANSWER = "The answer."
PADDED = f"  {ANSWER}  "

# Content as langchain-openai builds it from a Responses API reply, each with
# the text it carries.
TEXT_BLOCK = {"type": "text", "text": ANSWER, "annotations": [], "id": "msg_1"}
REPLIES = {
    "string": (PADDED, PADDED),
    "one text block": ([{**TEXT_BLOCK, "text": PADDED}], PADDED),
    "reasoning then text": (
        [{"type": "reasoning", "id": "rs_1", "summary": []}, TEXT_BLOCK],
        ANSWER,
    ),
    "two text blocks": (
        [
            {"type": "text", "text": "The ", "annotations": []},
            {"type": "text", "text": "answer.", "annotations": []},
        ],
        ANSWER,
    ),
    # Gemini returns the parts of a reply as plain strings in the list.
    "plain strings in a list": (["The ", "answer."], ANSWER),
    # A reply can carry no text at all (reasoning only, a refusal).
    "no text": ([{"type": "reasoning", "id": "rs_1", "summary": []}], ""),
}
each_reply = pytest.mark.parametrize(
    ("content", "text"), REPLIES.values(), ids=REPLIES.keys()
)


def _agent(tmp_path, *replies):
    extraskip("dsi")
    from ursa.agents.dsi_agent import DSIAgent

    llm = ScriptedRecordingChatModel(script=list(replies))
    return DSIAgent(llm=llm, workspace=tmp_path), llm


@each_reply
def test_ask_returns_the_reply_text(content, text, tmp_path):
    agent, _ = _agent(tmp_path, AIMessage(content=content))
    try:
        answer = agent.ask("What data do you have?")
    finally:
        agent.close()

    assert answer == text.strip()


@each_reply
def test_the_stored_response_is_the_reply_text(content, text, tmp_path):
    # DSIState declares ``response: str``; callers of invoke read it directly.
    agent, _ = _agent(tmp_path, AIMessage(content=content))
    try:
        state = agent.invoke(agent.format_query("What data do you have?"))
    finally:
        agent.close()

    assert state["response"] == text
    assert type(state["response"]) is str
    assert agent.format_result(state) == text.strip()
    # The message itself is stored untouched, with every block.
    assert state["messages"][-1].content == content


def test_reply_text_after_a_tool_call(tmp_path):
    # The first reply is a function call with no text; the second answers.
    call = AIMessage(
        content=[
            {
                "type": "function_call",
                "name": "read_file",
                "arguments": '{"filename": "x.txt"}',
                "call_id": "call_1",
                "id": "fc_1",
                "status": "completed",
            }
        ],
        tool_calls=[
            {"name": "read_file", "args": {"filename": "x.txt"}, "id": "call_1"}
        ],
    )
    agent, llm = _agent(tmp_path, call, AIMessage(content=[TEXT_BLOCK]))
    try:
        answer = agent.ask("Read x.txt and tell me what it says.")
    finally:
        agent.close()

    assert len(llm.calls) == 2
    assert answer == ANSWER
