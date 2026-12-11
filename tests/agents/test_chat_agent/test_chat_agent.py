from langchain_core.messages import AIMessage, HumanMessage

from ursa.agents.chat_agent import ChatAgent
from ursa.tools import download_file_tool


def test_network_policy_removes_builtin_network_tools(
    monkeypatch, chat_model, tmpdir
):
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")

    agent = ChatAgent(llm=chat_model, workspace=tmpdir, use_web=True)

    assert "run_command" in agent.tools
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
