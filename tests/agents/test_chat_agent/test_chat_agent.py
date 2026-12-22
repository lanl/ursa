import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from ursa.agents.chat_agent import ChatAgent
from ursa.tools import download_file_tool, get_supported_term_tools, run_command
from ursa.tools.term_tool import TERM_TOOLS


def test_network_policy_removes_builtin_network_tools(
    monkeypatch, chat_model, tmpdir
):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setattr("platform.system", lambda: "Linux")

    agent = ChatAgent(llm=chat_model, workspace=tmpdir, use_web=True)

    assert "term" in agent.tools
    assert "download_file_tool" not in agent.tools
    assert "run_web_search" not in agent.tools
    assert "run_osti_search" not in agent.tools
    assert "run_arxiv_search" not in agent.tools

    agent.add_tool(download_file_tool)
    assert "download_file_tool" not in agent.tools


async def test_chat_agent_appends_ai_response(chat_model, tmpdir):
    agent = ChatAgent(llm=chat_model, workspace=tmpdir)
    user_prompt = "Share a quick greeting."
    initial_message = HumanMessage(content=user_prompt)

    result = await agent.ainvoke({
        "messages": [initial_message],
        "thread_id": agent.thread_id,
    })

    assert "messages" in result
    messages = result["messages"]
    assert len(messages) >= 2
    assert messages[0].type == "human"
    assert messages[0].content == user_prompt

    ai_message = messages[-1]
    assert isinstance(ai_message, AIMessage)
    assert ai_message.type == "ai"
    assert ai_message.usage_metadata["total_tokens"] > 0
    assert result["thread_id"] == agent.thread_id


class _TermCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize("screen", [True, False], ids=["ghostty", "process"])
def test_chat_agent_registers_supported_terminal_tools(
    monkeypatch, tmp_path, screen
):
    monkeypatch.setenv("URSA_SBX", "0")
    monkeypatch.setattr(
        "ursa.tools.term_tool.term_manager.supports_screen", lambda: screen
    )
    agent = ChatAgent(
        llm=_TermCallingModel(messages=iter([])), workspace=tmp_path
    )
    expected = {"term", "term_read", "term_send", "term_close"}
    if screen:
        expected.update(["term_click", "term_scroll", "term_resize"])
    assert {name for name in agent.tools if name.startswith("term")} == expected
    assert "run_command" not in agent.tools


@pytest.mark.parametrize(
    "enabled, level, sandboxed",
    [
        (None, "default", True),
        ("1", " None ", True),
        ("0", "default", False),
        ("1", " YOLO ", False),
    ],
)
def test_windows_chat_command_tools(
    monkeypatch, tmp_path, chat_model, enabled, level, sandboxed
):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", level)
    if enabled is None:
        monkeypatch.delenv("URSA_SBX", raising=False)
    else:
        monkeypatch.setenv("URSA_SBX", enabled)

    agent = ChatAgent(llm=chat_model, workspace=tmp_path)
    if sandboxed:
        assert get_supported_term_tools() == []
        assert agent.tools["run_command"] is run_command
        assert not any(tool.name in agent.tools for tool in TERM_TOOLS)
        agent.add_tool(TERM_TOOLS)
        assert not any(tool.name in agent.tools for tool in TERM_TOOLS)
    else:
        assert "run_command" not in agent.tools
        assert {
            "term",
            "term_read",
            "term_send",
            "term_close",
        } <= agent.tools.keys()


async def test_chat_agent_dispatches_and_reads_detached_terminal(
    monkeypatch, tmp_path
):
    calls = [
        ("term", {"cmd": "interactive"}, "launch"),
        ("term_read", {"term_id": "PyTerm01", "until": "ready"}, "read"),
        ("term_read", {"term_id": "Missing1"}, "stale"),
    ]
    model = _TermCallingModel(
        messages=iter([
            *[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tool,
                            "args": args,
                            "id": call_id,
                            "type": "tool_call",
                        }
                    ],
                )
                for tool, args, call_id in calls
            ],
            AIMessage(content="Terminal inspected."),
        ])
    )

    async def assess_safety(command, runtime):
        assert "interactive" in command
        return SimpleNamespace(is_safe=True)

    class Manager:
        def supports_screen(self):
            return True

        async def create(self, cmd, *, cwd):
            assert cmd == "interactive"
            assert cwd == tmp_path
            return SimpleNamespace(term_id="PyTerm01")

        async def wait(self, term_id):
            await asyncio.Future()

        async def read(self, term_id, *, until, **kwargs):
            if term_id == "Missing1":
                raise KeyError(term_id)
            assert term_id == "PyTerm01" and until == "ready"
            return {"text": "ready", "reason": "matched"}

    monkeypatch.setattr(
        "ursa.tools.term_tool.assess_command_safety", assess_safety
    )
    monkeypatch.setattr("ursa.tools.term_tool.TERM_TIMEOUT", 0.01)
    monkeypatch.setattr("ursa.tools.term_tool.term_manager", Manager())
    agent = ChatAgent(llm=model, workspace=tmp_path)
    result = await agent.ainvoke({
        "messages": [
            HumanMessage(content="Open the terminal and check its prompt.")
        ],
        "thread_id": agent.thread_id,
    })
    launched, read, stale = [
        msg for msg in result["messages"] if msg.type == "tool"
    ]
    assert (
        json.loads(launched.content)
        == launched.artifact
        == {"term_id": "PyTerm01"}
    )
    assert json.loads(read.content) == {"text": "ready", "reason": "matched"}
    assert (
        stale.status == "error"
        and "Unknown terminal ID 'Missing1'" in stale.content
    )
    assert result["messages"][-1].content == "Terminal inspected."


async def test_sync_stream_opens_terminal_and_sync_input_works_inside_caller_loop(
    monkeypatch, tmp_path
):
    from ursa.tools.term_tool import term_close, term_read, term_send

    safety_prompts = []

    class Model(_TermCallingModel):
        def with_structured_output(self, schema, **kwargs):
            def invoke(prompt):
                safety_prompts.append(prompt)
                return {"is_safe": True, "reason": "test"}

            return SimpleNamespace(invoke=invoke)

    monkeypatch.setenv("URSA_TERM_BACKEND", "process")
    monkeypatch.setenv("URSA_SAFETY_LEVEL", "default")
    (tmp_path / "prompt.py").write_text("print('ANSWER=' + input('Ready? '))\n")
    model = Model(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "term",
                        "args": {"cmd": "python -u prompt.py"},
                        "type": "tool_call",
                        "id": "launch",
                    }
                ],
            ),
            AIMessage(content="Started."),
        ])
    )
    agent = ChatAgent(llm=model, workspace=tmp_path)
    agent.storage.put(("workspace", "safe_codes"), "sync-chat-test", {})
    with monkeypatch.context() as launch_settings:
        launch_settings.setattr("ursa.tools.term_tool.TERM_TIMEOUT", 0.05)
        updates = list(
            agent.stream({
                "messages": [HumanMessage(content="Start the prompt.")],
                "thread_id": agent.thread_id,
            })
        )
    tool_update = next(
        update["tool_node"] for update in updates if "tool_node" in update
    )
    launch = tool_update["messages"][0]
    args = launch.artifact
    assert args == json.loads(launch.content) and "term_id" in args
    try:
        assert any("sync-chat-test" in prompt for prompt in safety_prompts)
        assert (
            term_read.invoke({**args, "until": "Ready?", "timeout": 5})[
                "reason"
            ]
            == "matched"
        )
        term_send.invoke({**args, "text": "yes"})
        term_send.invoke({**args, "key": "enter"})
        assert (
            "ANSWER=yes"
            in term_read.invoke({**args, "until": "ANSWER=yes", "timeout": 5})[
                "text"
            ]
        )
    finally:
        term_close.invoke(args)
