"""A CLI turn must hand back text when the model replies in content blocks.

Pre-registered before the fix. The CLI turns OpenAI's Responses API on by
default for the ``openai`` and ``azure_openai`` providers, and under it the
content of every reply is a list of blocks. Since #153 the chat and execution
agents read a reply through ``.text``, and most of the others through
``StrOutputParser``, so that the shape of ``.content`` does not matter. The
DSI agent does not: each of its turns raises ``AttributeError`` after the
model has answered. The other agents are guards.
"""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests.agents.utils import RecordingChatModel
from ursa import security
from ursa.agents.execution_agent import ReviewAssessment
from ursa.agents.planning_agent import Plan, PlanStep
from ursa.cli.config import ChatModelConfig, UrsaConfig
from ursa.cli.runtime import HITL

AGENTS = ["dsi", "chat", "plan", "execute", "prompt", "deep_review"]


class BlockReplyChatModel(RecordingChatModel):
    """Recording model that answers with a one-block content list."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        message = AIMessage(
            content=[{"type": "text", "text": "OK", "annotations": []}]
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(autouse=True)
def _isolate_ursa_cache(monkeypatch, tmp_path_factory):
    # Every session owns an agent directory under the cache.
    monkeypatch.setattr(
        security, "URSA_CACHE_DIR", tmp_path_factory.mktemp("ursa_cache")
    )


def _structured(schema):
    if schema is Plan:
        step = PlanStep(
            name="Stub step",
            description="A stubbed plan step.",
            requires_code=False,
            expected_outputs=["stub"],
            success_criteria=["stub"],
        )
        return Plan(steps=[step])
    if schema is ReviewAssessment:
        return ReviewAssessment(is_complete=True, reason="Stubbed review.")
    raise NotImplementedError(schema)


@pytest.mark.parametrize("agent", AGENTS)
async def test_a_turn_returns_text_for_a_block_reply(
    agent, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        ChatModelConfig,
        "init_chat_model",
        lambda self: BlockReplyChatModel(structured_factory=_structured),
    )
    monkeypatch.setattr(
        "ursa.cli.runtime.validate_model_provider", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "ursa.cli.runtime.enforce_model_group_policy", lambda *a, **k: None
    )
    hitl = HITL(UrsaConfig(workspace=tmp_path))
    try:
        if agent not in hitl.agents:
            pytest.skip(f"the {agent} agent is not available here")
        reply = await hitl.run_agent(agent, "Do something small.")
    finally:
        await hitl.aclose()

    assert isinstance(reply, str)
    assert "'type': 'text'" not in reply
