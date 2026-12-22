from typing import Annotated, Literal, NotRequired, TypedDict

from langchain.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

from ursa.agents.base import AgentContext, AgentWithTools, BaseAgent
from ursa.messaging.mixin import MailboxMixin
from ursa.prompt_library.chatter_prompts import get_chatter_system_prompt
from ursa.tools.agent_tools import build_agent_tools, build_workspace_tools
from ursa.tools.term_tool import get_supported_term_tools


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    thread_id: str
    chat_system_prompt: NotRequired[str]


class BasicChatAgent(BaseAgent[ChatState]):
    """Basic Chat Agent"""

    state_type = ChatState

    def _response_node(
        self, state: ChatState, runtime: Runtime[AgentContext]
    ) -> ChatState:
        new_state, full_overwrite = self.prepare_messages_context(state)
        # A session's history is shared with other agents, so the system
        # message that leads it (theirs, or none) must not decide which prompt
        # chat runs under. The prompt format_query recorded goes first in the
        # request only; the stored history is left as it is.
        request = self._ensure_system_first(
            new_state["messages"],
            new_state.get("chat_system_prompt"),
            replace=True,
        )
        res = self.llm.invoke(request)
        return self.messages_update(
            new_state, [res], full_overwrite=full_overwrite
        )

    def format_query(self, prompt: str, state: ChatState | None = None):
        if state is None:
            chat_prompt = get_chatter_system_prompt()
            state = ChatState(
                messages=[SystemMessage(content=chat_prompt)],
                chat_system_prompt=chat_prompt,
            )
        elif "chat_system_prompt" in state:
            # Rebuilt for every query. A state the caller built without
            # format_query has no such key and keeps the caller's own prompt.
            state["chat_system_prompt"] = get_chatter_system_prompt()
        state["messages"].append(HumanMessage(content=prompt))

        return state

    def format_result(self, result: ChatState) -> str:
        return result["messages"][-1].text

    def _build_graph(self):
        self.add_node(self._response_node)
        self.graph.set_entry_point("_response_node")
        self.graph.set_finish_point("_response_node")


def should_continue(state: ChatState) -> Literal["finish", "continue"]:
    """Return 'finish' if no tool calls in the last message, else 'continue'.

    Args:
        state: The current execution state containing messages.

    Returns:
        A literal "finish" if the last message has no tool calls,
        otherwise "continue".
    """
    last_message = state["messages"][-1]
    return "continue" if last_message.tool_calls else "finish"


class ChatAgent(MailboxMixin, AgentWithTools, BasicChatAgent):
    """Tool-enabled chat with a mailbox and subagent coordination."""

    def __init__(
        self,
        llm: BaseChatModel,
        use_web: bool = False,
        **kwargs,
    ):
        term_tools = get_supported_term_tools()
        workspace_tools = build_workspace_tools(use_web)
        if term_tools:
            workspace_tools = [
                tool for tool in workspace_tools if tool.name != "run_command"
            ]
        super().__init__(
            llm=llm,
            tools=[
                *build_agent_tools(self),
                *workspace_tools,
                *term_tools,
            ],
            **kwargs,
        )

    def _build_graph(self):
        # Bind tools to llm and context summarizer
        self.llm = self.llm.bind_tools(list(self.tools.values()))

        self.add_node(self._response_node, "respond")
        self.add_node(self.tool_node, "tool_node")
        self.graph.set_entry_point("respond")
        self.graph.add_conditional_edges(
            "respond",
            self._wrap_cond(should_continue, "should_continue"),
            {"continue": "tool_node", "finish": END},
        )
        self.graph.add_edge("tool_node", "respond")
