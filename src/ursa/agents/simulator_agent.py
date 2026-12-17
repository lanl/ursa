from pathlib import Path
from typing import Annotated, Any, TypedDict, cast

from langchain.chat_models import BaseChatModel
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.graph.message import add_messages
from langgraph.types import Overwrite

from ursa.agents import ChatAgent, RAGAgent
from ursa.agents.base import BaseAgent, _render_for_summary
from ursa.agents.chat_agent import ChatState
from ursa.prompt_library.execution_prompts import recap_prompt
from ursa.sandbox import network_access_enabled
from ursa.util.events import AgentEvents, ToolEvents

documenter_prompt = """
You are a responsible and efficient agent tasked ensuring adequate documentation to pass 
to the team who will run simulations. 

Your responsibilities are as follows:

1. Ensure that a custom guide for setting up and running simulations in your workspace. 
   - For consistency with downstream users, the file should be called user_guide.md
   - The guide should be a comprehensive guide for a new user to get started, with all detail
       necessary to get going. Users will also be given access to other documentation as needed
       but should be able to carry out most tasks based on your guide alone.
   - The file may exist from previous efforts, but if not, create it. 
2. Assess completeness of the guide for the tasks at hand and research further needed information
    - You may have access to tools like: web/research literature search or a RAG database with 
       detailed code documentation. Use all available tools to find information you need. 

Remember, your documentation will be central to downstream efforts to run simlations or write
code scaffolding to carry out complex simulation campaigns. 

Stay in your lane! Only work on developing and writing documentation.
"""

runner_prompt = """
You are a responsible and efficient agent tasked with coordinating agentic execution to perform
simulation-based science by setting up, executing, and analyzing the results of scientific computation

Your responsibilities are as follows:

1. Carry out the requested simulation run or simulation campaign. 
   - Your first resource should be a file called user_guide.md which is a custom guide created
       to help you get started. Beyond this, you may have access to web/literature search tools or RAG
       databases with relevant information that can be queried.
2. Carry out the simulation or set up and execute a successful simulation campaign based on the user request.
    A) It is best practice to perform a smoke test (minimal size, short duration, coarse mesh, etc.) first 
        to ensure proper set up before scaling to the full problem execution
        - If smoke test fails, debug before scaling up.

    B) Monitor for failure modes
        - nonzero exit codes, NaNs/divergence, unstable timestep, memory errors, missing outputs
        - If failures occur:
            - attempt the smallest change consistent with the documentation to resolve
            - Avoid many random changes; Prefer a structured hypothesis → test cycle

    C) Analyze the outputs of the simulation
        - Produce analysis artifacts , such as:
            - reproducible analysis scripts
                - Keep scripts in a top-level analysis/ folder.
                - Ensure scripts are runnable and reference relative paths.
                - Prefer clear, minimal dependencies; document how to run the analysis.
            - summary tables (CSV/TSV) of key metrics
            - plots (PNG/PDF)
            - derived datasets (e.g., processed fields, reduced-order metrics)

    D) Update Documentation
        - If you learned anything new (correct flags, pitfalls, missing steps, interpretation details),
            update user_guide.md to communicate all pertinant information to future users

You are responsible for carrying out the users request accurately, safely, and transparently.
"""


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    code_files: list[str]
    goal: str


class SimulatorAgent(BaseAgent[State]):
    """Coordinate simulation documentation and execution.

    ``docs_path`` selects the RAG documentation directory when
    ``rag_tool_embedding`` is supplied. The inherited ``rag_tool_group`` and
    ``rag_tool_return_k`` settings configure the documentation RAG agent.
    """

    state_type = State

    def __init__(
        self,
        llm: BaseChatModel,
        log_state: bool = False,
        use_web: bool = False,
        workspace: Path | str | None = None,
        checkpointer=None,
        thread_id: str | None = None,
        docs_path: Path | str = "../simulator_docs",
        **kwargs,
    ):
        super().__init__(
            llm,
            workspace=Path(workspace) if workspace is not None else None,
            checkpointer=checkpointer,
            thread_id=thread_id,
            **kwargs,
        )
        embedding = self.rag_tool_embedding
        self.documenter_prompt = documenter_prompt
        self.runner_prompt = runner_prompt
        self.recap_prompt = recap_prompt
        self.log_state = log_state
        self.embedding = embedding
        self.use_web = use_web and network_access_enabled()
        self.documenter = ChatAgent(
            llm=llm,
            workspace=self.workspace,
            group=self.group,
            thread_id=self.thread_id,
            enable_metrics=False,
        )
        self.runner = ChatAgent(
            llm=llm,
            workspace=self.workspace,
            group=self.group,
            thread_id=self.thread_id,
            enable_metrics=False,
        )

        self.runner.safe_codes = [
            "All standard programming languages and tools for compiling and running codes and the associated files available in your workspace."
        ]

        self.documenter.remove_tool(["run_command", "write_code"])

        if not self.use_web:
            self.documenter.remove_tool([
                "run_web_search",
                "run_osti_search",
                "run_arxiv_search",
            ])
        if not self.use_web:
            self.runner.remove_tool([
                "run_web_search",
                "run_osti_search",
                "run_arxiv_search",
            ])

        if embedding is not None:
            self.rag_agent = RAGAgent(
                llm=self.llm,
                workspace=self.workspace,
                embedding=embedding,
                group=self.rag_tool_group or self.group,
                return_k=self.rag_tool_return_k,
                thread_id="simulation_documentation_rag",
                database_path=docs_path,
            )

            @tool
            def documentation_rag(
                query: str,
                runtime: ToolRuntime,
            ) -> str:
                """
                Query a RAG database for information from documentation on the scientific computing model.

                Arguments:
                    query: String query to send to the RAG database to obtain information from documentation

                Returns:
                    summary: string summary of the information in the RAG database relevant to the query
                """
                ToolEvents.from_runtime("documentation_rag", runtime).emit(
                    "Querying simulation documentation",
                    stage="query",
                    query=query,
                )
                return self.doc_rag(query)

            self.documenter.add_tool(documentation_rag)
            self.runner.add_tool(documentation_rag)

    def doc_rag(self, query: str) -> str:
        """
        Query a RAG database for information from documentation on the scientific computing model.

        Arguments:
            query: String query to send to the RAG database to obtain information from documentation

        Returns:
            summary: string summary of the information in the RAG database relevant to the query
        """
        if self.rag_tool_embedding is not None:
            result = self.rag_agent.invoke(
                context=query,
            )
            return result["summary"]
        else:
            return "Tool Failed: No RAG database available."

    @staticmethod
    def _latest_human_text(messages: list[Any]) -> str:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return message.text
        raise ValueError("SimulatorAgent requires a human request message.")

    @staticmethod
    def _without_internal_prompt(
        messages: list[AnyMessage], prompt: str
    ) -> list[AnyMessage]:
        if (
            messages
            and isinstance(messages[0], SystemMessage)
            and messages[0].text.strip() == prompt.strip()
        ):
            return messages[1:]
        return messages

    def _documenter_input(
        self,
        state: State,
    ) -> ChatState:
        self.events().emit(
            "Beginning documentation assessment",
            stage="document",
        )
        return cast(
            ChatState,
            {
                "messages": Overwrite([
                    SystemMessage(content=self.documenter_prompt),
                    *state["messages"],
                ])
            },
        )

    def _documenter_output(self, state: ChatState) -> State:
        messages = self._without_internal_prompt(
            list(state["messages"]), self.documenter_prompt
        )
        return cast(
            State,
            {
                "messages": Overwrite(messages),
                "goal": self._latest_human_text(messages),
            },
        )

    def _runner_input(
        self,
        state: State,
    ) -> ChatState:
        self.events().emit(
            "Beginning simulation",
            stage="simulate",
        )
        return cast(
            ChatState,
            {
                "messages": Overwrite([
                    SystemMessage(content=self.runner_prompt),
                    HumanMessage(content=state["goal"]),
                ])
            },
        )

    def _runner_output(self, state: ChatState) -> State:
        return {
            "messages": self._without_internal_prompt(
                list(state["messages"]), self.runner_prompt
            )
        }

    # Define the function that calls the model
    def _summarize(
        self, state: State, config: RunnableConfig | None = None
    ) -> State:
        # Child agents can leave provider-specific tool-call records in the
        # combined history. Recap consumes a transcript, not executable calls.
        messages = [
            SystemMessage(content=self.recap_prompt),
            HumanMessage(content=_render_for_summary(state["messages"])),
        ]
        recap_config = merge_configs(self.build_config(tags=["recap"]), config)
        # 2) Invoke the LLM to generate a recap; capture content even on failure.
        try:
            response = self.llm.invoke(messages, recap_config)
            response_content = response.text
        except Exception as ee:
            try:
                response = self.runner.llm.invoke(
                    input=messages,
                    config=recap_config,
                )
                response_content = response.text
            except Exception as e:
                response_content = f"Response errors {ee} and {e}"
                response = AIMessage(content=response_content)
                events: AgentEvents = self.events(config)
                events.emit(
                    "Primary recap failed",
                    stage="recap",
                    phase="error",
                    error_type=type(ee).__name__,
                    error=str(ee),
                )
                events.emit(
                    "Fallback recap failed",
                    stage="recap",
                    phase="error",
                    error_type=type(e).__name__,
                    error=str(e),
                )

        updated_messages = [*state["messages"], response]

        if self.log_state:
            save_state = state.copy()
            save_state["messages"] = updated_messages
            self.write_state(
                str(self.workspace / "combined_agent.json"), dict(save_state)
            )
        return {"messages": updated_messages}

    def _build_graph(self):
        self.add_agent_node(
            "_documenter",
            self.documenter,
            input_fn=self._documenter_input,
            output_fn=self._documenter_output,
        )
        self.add_agent_node(
            "_runner",
            self.runner,
            input_fn=self._runner_input,
            output_fn=self._runner_output,
        )
        self.add_node(self._summarize)

        # Set the entrypoint as `agent`
        # This means that this node is the first one called
        self.graph.set_entry_point("_documenter")
        self.graph.add_edge("_documenter", "_runner")
        self.graph.add_edge("_runner", "_summarize")
        self.graph.set_finish_point("_summarize")


def main():
    from langchain.chat_models import init_chat_model

    problem = (
        "Your task is to perform a parameter sweep of dcopf using an open source "
        "code for optimizing power systems, PowerModels.jl. "
        "The parameter sweep will be performed on the load parameters 10 times by choosing "
        "a random number between 0.8 and 1.2 and multiplying the load by this factor."
        "I require that each parameter configuration be stored in its own input file, ieee14."
        "I require that the code used to perform the task be stored."
        "I require that the code be executed and output saved to a csv file. "
        "Produce a plot with opf objective value on the x axis and load factor on the y axis."
    )
    workspace = "ursa_simulator_test"

    model = init_chat_model(
        model="openai:gpt-5.2",
    )

    agent = SimulatorAgent(llm=model, log_state=True, workspace=workspace)
    result = agent.invoke(problem)
    print(result["messages"][-1].text)  # noqa: T201


if __name__ == "__main__":
    main()
