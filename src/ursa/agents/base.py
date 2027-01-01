"""Base agent class providing telemetry, configuration, and execution abstractions.

This module defines the BaseAgent abstract class, which serves as the foundation for all
agent implementations in the Ursa framework. It provides:

- Standardized initialization with LLM configuration
- Telemetry and metrics collection
- Thread and checkpoint management
- Input normalization and validation
- Execution flow control with invoke/stream methods
- Graph integration utilities for LangGraph compatibility
- Runtime enforcement of the agent interface contract

Agents built on this base class benefit from consistent behavior, observability, and
integration capabilities while only needing to implement the core _invoke method.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import inspect
import logging
import re
import sqlite3
import weakref
from abc import ABC, abstractmethod
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, wraps
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    TypeVar,
    final,
)
from uuid import uuid4

from langchain.chat_models import BaseChatModel
from langchain.embeddings import Embeddings
from langchain.tools import BaseTool, ToolException
from langchain_core.load import dumps
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import (
    CompiledStateGraph,
    StateGraph,
    coerce_to_runnable,
)
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.store.sqlite.aio import AsyncSqliteStore
from langgraph.types import Command, Overwrite

from ursa.observability.timing import (
    Telemetry,  # for timing / telemetry / metrics
)
from ursa.sandbox import network_access_enabled
from ursa.sandbox.base import terminal_sessions_supported
from ursa.security import (
    DEFAULT_GROUP_NAME,
    enforce_model_group_policy,
    group_agents_dir,
    group_root_dir,
    validate_group_name,
)
from ursa.util import Checkpointer
from ursa.util.checkpoint_retention import (
    aprune_sqlite_checkpoints,
    is_terminal_checkpoint,
    prune_sqlite_checkpoints,
)
from ursa.util.events import DEFAULT_EVENT_LOGGING_HANDLER, AgentEvents
from ursa.util.message_portability import make_portable
from ursa.util.model_context import (
    DEFAULT_SUMMARIZATION_THRESHOLD,
    summarization_threshold,
)

if TYPE_CHECKING:
    from langchain_mcp_adapters.client import MultiServerMCPClient


logger = logging.getLogger(__name__)

InputLike = str | Mapping[str, Any] | Command
TState = TypeVar("TState", bound=Mapping[str, Any])
TChildState = TypeVar("TChildState", bound=Mapping[str, Any])
_SyncCloseState = tuple[set[int], set[int]]
_SYNC_CLOSE_STATE: ContextVar[_SyncCloseState | None] = ContextVar(
    "ursa_sync_close_state", default=None
)
_ASYNC_CLOSE_STATE: ContextVar[_SyncCloseState | None] = ContextVar(
    "ursa_async_close_state", default=None
)
# Per-context, so agents run side by side each get their own top-level run.
_INVOKE_DEPTH: ContextVar[int] = ContextVar("ursa_invoke_depth", default=0)

try:
    URSA_VERSION = importlib.metadata.version("ursa-ai")
except importlib.metadata.PackageNotFoundError:
    # Fallback for local development if the package isn't installed via pip/uv yet
    URSA_VERSION = "0.0.0-dev"


@dataclass(frozen=True, kw_only=True)
class AgentContext:
    """Immutable context provided during graph execution"""

    llm: BaseChatModel
    """ Chat model for use during tool calls """

    workspace: Path
    """ Workspace path for the agent """

    agent_name: str
    """ Name for persisting the agent """

    group: str
    """ Name for the group for the agent to operate in. Controls data and endpoint availability"""

    den: Path
    """ Path to the persistent storage for the agent"""

    tool_character_limit: int = 30000
    """ Suggested limit on tool call responses """

    rag_tools: tuple[str, ...] = ()
    """Persisted URSA RAG collections bound to this agent as tools."""

    rag_tool_group: str | None = None
    """Group used to resolve persisted RAG tool collections."""

    rag_tool_return_k: int = 10
    """Number of chunks retrieved by persisted RAG tools."""


def _to_snake(s: str) -> str:
    """Convert a string to snake_case format.

    This function transforms various string formats (CamelCase, PascalCase, etc.) into
    snake_case. It handles special cases like acronyms at the beginning of strings
    (e.g., "RAGAgent" becomes "rag_agent") and replaces hyphens and spaces with
    underscores.

    Args:
        s: The input string to convert to snake_case.

    Returns:
        The snake_case version of the input string.
    """
    s = re.sub(
        r"^([A-Z]{2,})([A-Z][a-z])",
        lambda m: m.group(1)[0] + m.group(1)[1:].lower() + m.group(2),
        str(s),
    )  # RAGAgent -> RagAgent
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", s)  # CamelCase -> snake_case
    s = s.replace("-", "_").replace(" ", "_")
    return s.lower()


_SUMMARIZE_INSTRUCTIONS = (
    "Your only task is to provide a detailed, comprehensive summary of the "
    "following conversation.\n\n"
    "Your summary will be the only information retained from the conversation, "
    "so ensure it contains all details that need to be remembered to meet the "
    "goals of the work: decisions made, files created or modified (with paths), "
    "results obtained, open questions, and the current step."
)


def _message_text(m: BaseMessage) -> str:
    """Visible content of ``m`` for plain-text transcripts (summaries).

    Only text is rendered. Non-text blocks (reasoning items carrying base64
    signatures / ``encrypted_content``, Responses ``function_call`` items that
    duplicate ``tool_calls``, base64 images) used to be dumped via ``str()``,
    inflating summarization requests far past the model context window.
    """
    if isinstance(m.content, str):
        return m.content
    parts = []
    for block in m.content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            kind = str(block.get("type") or "")
            if kind in ("text", "output_text"):
                parts.append(block.get("text") or "")
            elif "image" in kind:
                parts.append("[image]")
    return "\n".join(p for p in parts if p)


def _render_for_summary(msgs: Sequence[BaseMessage]) -> str:
    out: list[str] = []
    for m in msgs:
        if isinstance(m, ToolMessage):
            out.append(f"[tool result {m.tool_call_id}]\n{_message_text(m)}")
            continue
        role = type(m).__name__.removesuffix("Message").lower()
        if text := _message_text(m):
            out.append(f"[{role}]\n{text}")
        for tc in getattr(m, "tool_calls", None) or []:
            out.append(
                f"[tool call {tc.get('id')}] {tc.get('name')}({tc.get('args')})"
            )
    return "\n\n".join(out)


class UnregisteredAgentStateWarning(UserWarning):
    """A BaseAgent subclass declares a typed state it never registers."""


class BaseAgent(Generic[TState], ABC):
    """Abstract base class for all agent implementations in the Ursa framework.

    BaseAgent provides a standardized foundation for building LLM-powered agents with
    built-in telemetry, configuration management, and execution flow control. It handles
    common tasks like input normalization, thread management, metrics collection, and
    LangGraph integration.

    Subclasses only need to implement the _invoke method to define their core
    functionality, while inheriting standardized invocation patterns, telemetry, and
    graph integration capabilities. The class enforces a consistent interface through
    runtime checks that prevent subclasses from overriding critical methods like
    invoke().

    The agent supports both direct invocation with inputs and streaming responses, with
    automatic tracking of token usage, execution time, and other metrics. It also
    provides utilities for integrating with LangGraph through node wrapping and
    configuration.

    Subclass Inheritance Guidelines:
        - Must Override: _invoke() - Define your agent's core functionality
        - Can Override: _stream() - Enable streaming support
                        _normalize_inputs() - Customize input handling
                        Various helper methods (_default_node_tags, etc.)
        - Never Override: invoke() - Final method with runtime enforcement
                          stream() - Handles telemetry and delegates to _stream
                          __call__() - Delegates to invoke
                          Other public methods (build_config, write_state, add_node)

    To create a custom agent, inherit from this class and implement the _invoke method:

    ```python
    class MyAgent(BaseAgent):
        def _invoke(self, inputs: Mapping[str, Any], **config: Any) -> Any:
            # Process inputs and return results
            ...
    ```
    """

    _TELEMETRY_KW = {
        "raw_debug",
        "save_json",
        "save_otel",
        "metrics_path",
        "save_raw_snapshot",
        "save_raw_records",
        "otel_endpoint",
        "otel_headers",
    }

    _CONTROL_KW = {"config", "recursion_limit", "tags", "metadata", "callbacks"}

    state_type: type[TState] = dict

    def __init__(
        self,
        llm: BaseChatModel,
        workspace: Optional[Path] = None,
        agent_name: Optional[str] = None,
        group: Optional[str] = "default",
        checkpointer: Optional[BaseCheckpointSaver] = None,
        enable_metrics: bool = True,
        metrics_dir: str = "ursa_metrics",  # dir to save metrics, with a default
        autosave_metrics: bool = True,
        otel_metrics: Optional[bool] = None,
        thread_id: Optional[str] = None,
        tokens_before_summarize: int = DEFAULT_SUMMARIZATION_THRESHOLD,
        messages_to_keep: int = 20,
        max_single_tool_message_tokens: int = 100000,
        rag_tools: str | Sequence[str] | None = None,
        rag_tool_group: str | None = None,
        rag_tool_embedding: Embeddings | None = None,
        rag_tool_return_k: int = 10,
    ):
        """Initializes the base agent with a language model and optional configurations.

        Args:
            llm: a BaseChatModel instance.
            tokens_before_summarize: Fallback threshold when the model context
                window is unknown. Otherwise summarize at 70% of that window.
            checkpointer: Optional checkpoint saver for persisting agent state.
            enable_metrics: Whether to collect performance and usage metrics.
            metrics_dir: Directory path where metrics will be saved.
            autosave_metrics: Whether to automatically save metrics to disk.
            thread_id: Unique identifier for this agent instance. Generated if not
                       provided.
        """
        llm = llm.bind(
            extra_headers={
                "User-Agent": f"ursa/{URSA_VERSION}",
                "x-ursa-user-agent": f"ursa/{URSA_VERSION}",
            }
        )
        if otel_metrics is not None:
            import warnings

            warnings.warn(
                "The otel_metrics argument has never had an effect and is "
                "deprecated; OpenTelemetry export is configured per invoke "
                "via save_otel (see issue #259, Tier 2 will supersede it).",
                DeprecationWarning,
                stacklevel=2,
            )
        self.llm: BaseChatModel = llm
        self._agent_nodes: dict[str, BaseAgent[Any]] = {}
        self._agent_node_parents: weakref.WeakSet[BaseAgent[Any]] = (
            weakref.WeakSet()
        )
        self.workspace = Path(workspace or ".")
        self.agent_name = agent_name
        self.group = validate_group_name(group)
        self.tokens_before_summarize = tokens_before_summarize
        self.messages_to_keep = messages_to_keep
        self.max_single_tool_message_tokens = max_single_tool_message_tokens
        from ursa.rag.persistence import normalize_rag_tool_names

        self.rag_tools = tuple(normalize_rag_tool_names(rag_tools))
        self.rag_tool_group = rag_tool_group
        self.rag_tool_embedding = rag_tool_embedding
        self.rag_tool_return_k = rag_tool_return_k
        enforce_model_group_policy(self.llm, self.group)
        if (
            not group_root_dir(self.group).exists()
            and self.group != DEFAULT_GROUP_NAME
        ):
            raise ValueError(
                (
                    f"Group '{self.group}' does not exist. "
                    f"Please use `ursa create-group {self.group} <group_config_file>` to create"
                )
            )
        set_checkpointer = True if checkpointer else False
        set_name = True if agent_name else False
        self.checkpointer = checkpointer
        self._checkpointer_was_provided = set_checkpointer
        self._async_checkpointer: BaseCheckpointSaver | None = None
        self._async_storage: BaseStore | None = None
        self._async_compiled_graph: CompiledStateGraph | None = None
        self._checkpoint_retention_enabled = False
        persist_agent = (agent_name is not None) or set_checkpointer
        if persist_agent:
            if set_checkpointer:
                if set_name:
                    logger.warning(
                        "Both checkpointer and den persistence are set. "
                        "Using checkpointer; only use one in the future."
                    )
                self.den = self.workspace
            else:
                den_name = Path(self.group) / "agents" / agent_name
                self.den = group_agents_dir(self.group) / agent_name
                if not self.den.exists():
                    logger.info("Agent created: %s", den_name)
                self.checkpointer = Checkpointer.from_workspace(self.den)
                self._checkpoint_retention_enabled = True
        else:
            # Keep current behavior if the user is not persisting.
            self.den = self.workspace
        # A generated default, as the docstring above promises. A constant here
        # means two agents that share a checkpoint store share one thread, so
        # the second one's model request carries the first one's messages.
        # langgraph would otherwise refuse to run a checkpointed graph with no
        # thread selector at all; a constant turns that error into a silent
        # merge. The CLI and the dashboard pin "ursa" themselves, so only
        # library callers reach this. See issue #332.
        self.thread_id = thread_id or uuid4().hex
        self.telemetry = Telemetry(
            enable=enable_metrics,
            output_dir=self.den.joinpath(metrics_dir),
            save_json_default=autosave_metrics,
        )

        self.workspace.mkdir(exist_ok=True, parents=True)
        self.den.mkdir(exist_ok=True, parents=True)

    @property
    def name(self) -> str:
        """Agent name."""
        return self.__class__.__name__

    @property
    def context(self) -> AgentContext:
        """Immutable run-scoped information provided to the Agent's graph"""
        return AgentContext(
            llm=self.llm,
            workspace=self.workspace,
            agent_name=self.agent_name,
            group=self.group,
            den=self.den,
            rag_tools=self.rag_tools,
            rag_tool_group=self.rag_tool_group,
            rag_tool_return_k=self.rag_tool_return_k,
        )

    @staticmethod
    def _dedupe_callbacks(callbacks: list[Any]) -> list[Any]:
        """Preserve callback order while removing duplicate handler instances."""
        deduped: list[Any] = []
        seen: set[int] = set()
        for callback in callbacks:
            marker = id(callback)
            if marker in seen:
                continue
            deduped.append(callback)
            seen.add(marker)
        return deduped

    def events(self, config: RunnableConfig | None = None) -> AgentEvents:
        """Return a helper for emitting structured agent progress events."""
        return AgentEvents(agent=self.name, config=config)

    def add_node(
        self,
        f: Callable[..., Mapping[str, Any]],
        node_name: Optional[str] = None,
        agent_name: Optional[str] = None,
        **kwargs,
    ) -> StateGraph:
        """Add a node to the state graph with token usage tracking.

        This method adds a function as a node to the state graph, wrapping it to track
        token usage during execution. The node is identified by either the provided
        node_name or the function's name.

        Args:
            f: The function to add as a node. Should return a mapping of string keys to
                any values.
            node_name: Optional name for the node. If not provided, the function's name
                will be used.
            agent_name: Optional agent name for tracking. If not provided, the agent's
                name in snake_case will be used.

        Returns:
            The updated StateGraph with the new node added.
        """
        _node_name = node_name or f.__name__
        _agent_name = agent_name or _to_snake(self.name)
        wrapped_node = self._wrap_node(f, _node_name, _agent_name)
        return self.graph.add_node(_node_name, wrapped_node, **kwargs)

    def add_agent_node(
        self,
        name: str,
        agent: "BaseAgent[TChildState]",
        input_fn: Callable[[TState], Mapping[str, Any]],
        output_fn: Callable[[TChildState], Mapping[str, Any]],
    ) -> StateGraph:
        """Add an agent as one adapted, checkpoint-aware subgraph node.

        ``input_fn`` maps parent state to the child agent's state and
        ``output_fn`` maps the completed child state back to a parent-state
        update. Both adapters are required because the public ``format_query``
        and ``format_result`` methods do not generally accept and return graph
        state mappings.

        The child graph is compiled with ``checkpointer=True`` so LangGraph
        gives it a nested checkpoint namespace owned by the parent graph. The
        adapter pipeline is still registered as a single parent node, while the
        compiled child remains discoverable as a LangGraph subgraph.
        """
        self._register_agent_node(name, agent)
        child_graph = agent.build_graph().compile(
            checkpointer=True,
            name=name,
        )
        node_config = self._node_cfg(name, _to_snake(agent.name))
        node = (
            RunnableLambda(input_fn).with_config(**node_config)
            | child_graph.with_config(**node_config)
            | RunnableLambda(output_fn).with_config(**node_config)
        )
        # Configuring the whole sequence would make LangGraph treat it as an
        # opaque RunnableBinding and hide the embedded child from
        # ``get_subgraphs()``. Configure its stages and register the sequence
        # directly instead.
        return self.graph.add_node(
            name,
            node,
            metadata=node_config["metadata"],
        )

    @property
    def agent_nodes(self) -> Mapping[str, "BaseAgent[Any]"]:
        """Child agents registered as graph nodes, keyed by node name."""
        return MappingProxyType(self._agent_nodes)

    def _register_agent_node(self, name: str, agent: "BaseAgent[Any]") -> None:
        """Register one child while rejecting ambiguous or recursive graphs."""
        if agent is self or agent._contains_agent(self):
            raise ValueError("An agent node cannot contain its parent agent.")
        existing = self._agent_nodes.get(name)
        if existing is not None and existing is not agent:
            raise ValueError(
                f"Agent node {name!r} is already registered to another agent."
            )
        self._agent_nodes[name] = agent
        agent._agent_node_parents.add(self)

    def _contains_agent(self, target: "BaseAgent[Any]") -> bool:
        """Return whether target is reachable through registered children."""
        pending = list(self._agent_nodes.values())
        seen: set[int] = set()
        while pending:
            child = pending.pop()
            if child is target:
                return True
            marker = id(child)
            if marker in seen:
                continue
            seen.add(marker)
            pending.extend(child._agent_nodes.values())
        return False

    def _invalidate_compiled_graphs(self, seen: set[int] | None = None) -> None:
        """Invalidate this graph and all composites that embed it."""
        seen = seen or set()
        marker = id(self)
        if marker in seen:
            return
        seen.add(marker)
        self.__dict__.pop("compiled_graph", None)
        self._async_compiled_graph = None
        for parent in self._agent_node_parents:
            parent._invalidate_compiled_graphs(seen)

    def write_state(self, filename: str, state: dict) -> None:
        """Writes agent state to a JSON file.

        Serializes the provided state dictionary to JSON format and writes it to the
        specified file. The JSON is written with non-ASCII characters preserved.

        Args:
            filename: Path to the file where state will be written.
            state: Dictionary containing the agent state to be serialized.
        """
        json_state = dumps(state, ensure_ascii=False)
        with open(filename, "w") as f:
            f.write(json_state)

    def build_config(self, **overrides) -> dict:
        """Constructs a config dictionary for agent operations with telemetry support.

        This method creates a standardized configuration dictionary that includes thread
        identification, telemetry callbacks, and other metadata needed for agent
        operations. The configuration can be customized through override parameters.

        Args:
            **overrides: Optional configuration overrides that can include keys like
                'recursion_limit', 'configurable', 'metadata', 'tags', etc.

        Returns:
            dict: A complete configuration dictionary with all necessary parameters.
        """
        # Create the base configuration with essential fields.
        base = {
            "configurable": {"thread_id": self.thread_id},
            "metadata": {
                "thread_id": self.thread_id,
                "telemetry_run_id": self.telemetry.context.get("run_id"),
            },
            "tags": [self.name],
            "callbacks": [
                *self.telemetry.callbacks,
                DEFAULT_EVENT_LOGGING_HANDLER,
            ],
        }

        # Try to determine the model name from either direct or nested attributes
        model_name = getattr(self, "llm_model", None) or getattr(
            getattr(self, "llm", None), "model", None
        )

        # Add model name to metadata if available
        if model_name:
            base["metadata"]["model"] = model_name

        # Handle configurable dictionary overrides by merging with base configurable
        if "configurable" in overrides and isinstance(
            overrides["configurable"], dict
        ):
            base["configurable"].update(overrides.pop("configurable"))

        # Handle metadata dictionary overrides by merging with base metadata
        if "metadata" in overrides and isinstance(overrides["metadata"], dict):
            base["metadata"].update(overrides.pop("metadata"))

        # Merge tags from caller-provided overrides, avoid duplicates
        if "tags" in overrides and isinstance(overrides["tags"], list):
            base["tags"] = base["tags"] + [
                t for t in overrides.pop("tags") if t not in base["tags"]
            ]

        if "callbacks" in overrides:
            callbacks = merge_configs(
                {"callbacks": base["callbacks"]},
                {"callbacks": overrides.pop("callbacks")},
            ).get("callbacks")
            if isinstance(callbacks, list):
                callbacks = self._dedupe_callbacks(callbacks)
            base["callbacks"] = callbacks

        # Apply any remaining overrides directly to the base configuration
        base.update(overrides)

        return base

    def nested_config(
        self,
        config: RunnableConfig | None = None,
        *,
        tags: list[str] | None = None,
    ) -> dict:
        """Merge a graph node's runtime config into a nested model call.

        Passing the active node config preserves caller callbacks, metadata, and
        tracing context when an agent graph invokes an LLM or another runnable.
        Agent telemetry callbacks and identifying tags are then added exactly as
        they are for a top-level invocation.
        """
        overrides = dict(config or {})
        if tags:
            inherited_tags = list(overrides.get("tags") or [])
            overrides["tags"] = [
                *inherited_tags,
                *(tag for tag in tags if tag not in inherited_tags),
            ]
        return self.build_config(**overrides)

    def _invoke_engine(
        self,
        invoke_method,
        inputs: Optional[InputLike] = None,
        raw_debug: bool = False,
        save_json: Optional[bool] = None,
        save_otel: Optional[bool] = None,
        metrics_path: Optional[str] = None,
        otel_endpoint: Optional[str] = None,
        otel_headers: Optional[str] = None,
        save_raw_snapshot: Optional[bool] = None,
        save_raw_records: Optional[bool] = None,
        config: Optional[dict] = None,
        **kwargs: Any,
    ):
        invoke_config = dict(config or {})
        depth = _INVOKE_DEPTH.get() + 1
        depth_token = _INVOKE_DEPTH.set(depth)

        try:
            # Start telemetry tracking for the top-level invocation
            if depth == 1:
                self.telemetry.begin_run(
                    agent=self.name, thread_id=self.thread_id
                )

            # Handle the case where inputs are provided as keyword arguments
            if inputs is None:
                # Separate kwargs into input parameters and control parameters
                kw_inputs: dict[str, Any] = {}
                control_kwargs: dict[str, Any] = {}
                for k, v in kwargs.items():
                    if k in self._TELEMETRY_KW or k in self._CONTROL_KW:
                        control_kwargs[k] = v
                    else:
                        kw_inputs[k] = v
                inputs = kw_inputs

                # Only control kwargs remain for further processing
                kwargs = control_kwargs

            # Handle the case where inputs are provided as a positional argument
            else:
                # Ensure no ambiguous keyword arguments are present
                for k in kwargs.keys():
                    if not (k in self._TELEMETRY_KW or k in self._CONTROL_KW):
                        raise TypeError(
                            f"Unexpected keyword argument '{k}'. "
                            "Pass inputs as a single mapping or omit the positional "
                            "inputs and pass them as keyword arguments."
                        )

            # Allow subclasses to normalize or transform the input format
            normalized = self._normalize_inputs(inputs)

            # Delegate to the subclass implementation with the normalized inputs
            # and any control parameters
            return invoke_method(normalized, **invoke_config, **kwargs)

        finally:
            # Clean up the invocation depth tracking
            _INVOKE_DEPTH.reset(depth_token)

            # For the top-level invocation, finalize telemetry and generate outputs
            if depth == 1:
                self.telemetry.render(
                    raw=raw_debug,
                    save_json=save_json,
                    save_otel=save_otel,
                    filepath=metrics_path,
                    otel_endpoint=otel_endpoint,
                    otel_headers=otel_headers,
                    save_raw_snapshot=save_raw_snapshot,
                    save_raw_records=save_raw_records,
                )

    async def _ainvoke_engine(
        self,
        invoke_method,
        inputs: Optional[InputLike] = None,
        raw_debug: bool = False,
        save_json: Optional[bool] = None,
        save_otel: Optional[bool] = None,
        metrics_path: Optional[str] = None,
        otel_endpoint: Optional[str] = None,
        otel_headers: Optional[str] = None,
        save_raw_snapshot: Optional[bool] = None,
        save_raw_records: Optional[bool] = None,
        config: Optional[dict] = None,
        **kwargs: Any,
    ):
        invoke_config = dict(config or {})
        depth = _INVOKE_DEPTH.get() + 1
        depth_token = _INVOKE_DEPTH.set(depth)

        try:
            if depth == 1:
                self.telemetry.begin_run(
                    agent=self.name, thread_id=self.thread_id
                )

            if inputs is None:
                kw_inputs: dict[str, Any] = {}
                control_kwargs: dict[str, Any] = {}
                for k, v in kwargs.items():
                    if k in self._TELEMETRY_KW or k in self._CONTROL_KW:
                        control_kwargs[k] = v
                    else:
                        kw_inputs[k] = v
                inputs = kw_inputs
                kwargs = control_kwargs
            else:
                for k in kwargs.keys():
                    if not (k in self._TELEMETRY_KW or k in self._CONTROL_KW):
                        raise TypeError(
                            f"Unexpected keyword argument '{k}'. "
                            "Pass inputs as a single mapping or omit the "
                            "positional inputs and pass them as keyword "
                            "arguments."
                        )

            normalized = self._normalize_inputs(inputs)
            return await invoke_method(normalized, **invoke_config, **kwargs)

        finally:
            _INVOKE_DEPTH.reset(depth_token)

            if depth == 1:
                self.telemetry.render(
                    raw=raw_debug,
                    save_json=save_json,
                    save_otel=save_otel,
                    filepath=metrics_path,
                    otel_endpoint=otel_endpoint,
                    otel_headers=otel_headers,
                    save_raw_snapshot=save_raw_snapshot,
                    save_raw_records=save_raw_records,
                )

    # NOTE: The `invoke` method uses the PEP 570 `/,*` notation to explicitly state which
    # arguments can and cannot be passed as positional or keyword arguments.
    @final
    def invoke(
        self,
        inputs: Optional[InputLike] = None,
        /,
        *,
        raw_debug: bool = False,
        save_json: Optional[bool] = None,
        save_otel: Optional[bool] = None,
        metrics_path: Optional[str] = None,
        save_raw_snapshot: Optional[bool] = None,
        save_raw_records: Optional[bool] = None,
        config: Optional[dict] = None,
        **kwargs: Any,
    ) -> Any:
        """Executes the agent with the provided inputs and configuration.

        This is the main entry point for agent execution. It handles input normalization,
        telemetry tracking, and proper execution context management. The method supports
        flexible input formats - either as a positional argument or as keyword arguments.

        Args:
            inputs: Optional positional input to the agent. If provided, all non-control
                keyword arguments will be rejected to avoid ambiguity.
            raw_debug: If True, displays raw telemetry data for debugging purposes.
            save_json: If True, saves telemetry data as JSON.
            save_otel: If True, saves telemetry data to OpenTelemetry endpoint.
            metrics_path: Optional file path where telemetry metrics should be saved.
            save_raw_snapshot: If True, saves a raw snapshot of the telemetry data.
            save_raw_records: If True, saves raw telemetry records.
            config: Optional configuration dictionary to override default settings.
            **kwargs: Additional keyword arguments that can be either:
                - Input parameters (when no positional input is provided)
                - Control parameters recognized by the agent

        Returns:
            The result of the agent's execution.

        Raises:
            TypeError: If both positional inputs and non-control keyword arguments are
                provided simultaneously.
        """
        return self._invoke_engine(
            invoke_method=self._invoke,
            inputs=inputs,
            raw_debug=raw_debug,
            save_json=save_json,
            save_otel=save_otel,
            metrics_path=metrics_path,
            save_raw_snapshot=save_raw_snapshot,
            save_raw_records=save_raw_records,
            config=config,
            **kwargs,
        )

    # NOTE: The `ainvoke` method uses the PEP 570 `/,*` notation to explicitly state which
    # arguments can and cannot be passed as positional or keyword arguments.
    @final
    async def ainvoke(
        self,
        inputs: Optional[InputLike] = None,
        /,
        *,
        raw_debug: bool = False,
        save_json: Optional[bool] = None,
        save_otel: Optional[bool] = None,
        metrics_path: Optional[str] = None,
        save_raw_snapshot: Optional[bool] = None,
        save_raw_records: Optional[bool] = None,
        config: Optional[dict] = None,
        **kwargs: Any,
    ) -> Any:
        """Asynchrnously executes the agent with the provided inputs and configuration.

        (Async version of `invoke`.)

        This is the main entry point for agent execution. It handles input normalization,
        telemetry tracking, and proper execution context management. The method supports
        flexible input formats - either as a positional argument or as keyword arguments.

        Args:
            inputs: Optional positional input to the agent. If provided, all non-control
                keyword arguments will be rejected to avoid ambiguity.
            raw_debug: If True, displays raw telemetry data for debugging purposes.
            save_json: If True, saves telemetry data as JSON.
            save_otel: If True, saves telemetry data to OpenTelemetry endpoint.
            metrics_path: Optional file path where telemetry metrics should be saved.
            save_raw_snapshot: If True, saves a raw snapshot of the telemetry data.
            save_raw_records: If True, saves raw telemetry records.
            config: Optional configuration dictionary to override default settings.
            **kwargs: Additional keyword arguments that can be either:
                - Input parameters (when no positional input is provided)
                - Control parameters recognized by the agent

        Returns:
            The result of the agent's execution.

        Raises:
            TypeError: If both positional inputs and non-control keyword arguments are
                provided simultaneously.
        """
        return await self._ainvoke_engine(
            invoke_method=self._ainvoke,
            inputs=inputs,
            raw_debug=raw_debug,
            save_json=save_json,
            save_otel=save_otel,
            metrics_path=metrics_path,
            save_raw_snapshot=save_raw_snapshot,
            save_raw_records=save_raw_records,
            config=config,
            **kwargs,
        )

    def format_query(self, prompt: str, state: TState | None = None) -> TState:
        """Format a plain text prompt into the agent's input schema
        possibly incorporating the prior state.

        Agents should override this method for their operation
        """

        if state is not None and "messages" in state:
            state["messages"].append(HumanMessage(content=str(prompt)))
            return state
        return self._normalize_inputs(prompt)

    def format_result(self, result: TState) -> str:
        """Extracts a plain text response from the Agent's output schema

        Agents should override this method for their operation
        """

        if "messages" in result:
            if isinstance(result["messages"], list) and isinstance(
                result["messages"][-1], BaseMessage
            ):
                return result["messages"][-1].text
        raise NotImplementedError()

    def _message_tool_call_ids(self, msg: Any) -> list[str]:
        """Return LangChain tool-call IDs requested by a message, if any."""
        return [
            call["id"]
            for call in getattr(msg, "tool_calls", []) or []
            if "id" in call
        ]

    def _sanitize_history(
        self,
        state: Mapping[str, Any],
        summarized: bool = False,
        config: RunnableConfig | None = None,
        *,
        keep_last_human: bool = True,
    ) -> tuple[Mapping[str, Any], bool]:
        """Drop mid-list system messages, orphan tool results, and unanswered
        trailing prompts left behind by crashed steps. Dangling *tool calls*
        are left for ``_patch_dangling``."""
        if "messages" not in state:
            return state, summarized

        new_state = deepcopy(state)
        events = self.events(config)
        original = list(new_state["messages"])

        msgs = [
            m
            for i, m in enumerate(original)
            if not (isinstance(m, SystemMessage) and i != 0)
        ]

        seen_calls: set[str] = set()
        paired: list[BaseMessage] = []
        for m in msgs:
            if isinstance(m, ToolMessage):
                if m.tool_call_id in seen_calls:
                    paired.append(m)
                continue
            seen_calls.update(self._message_tool_call_ids(m))
            paired.append(m)
        msgs = paired

        # A leading system prompt is not part of the conversation tail.
        head = msgs[:1] if msgs and isinstance(msgs[0], SystemMessage) else []
        body = msgs[len(head) :]
        last_reply = max(
            (
                i
                for i, m in enumerate(body)
                if isinstance(m, (AIMessage, ToolMessage))
            ),
            default=-1,
        )
        tail = body[last_reply + 1 :]
        if tail:
            keep = []
            if keep_last_human:
                keep = [m for m in tail if isinstance(m, HumanMessage)][-1:]
            msgs = head + body[: last_reply + 1] + keep

        if len(msgs) != len(original):
            events.emit(
                "Sanitized message history",
                stage="sanitize_history",
                removed=len(original) - len(msgs),
            )
            new_state["messages"] = msgs
            summarized = True
        return new_state, summarized

    def _ensure_system_first(
        self,
        messages: Sequence[BaseMessage],
        system_prompt: str | None,
        *,
        replace: bool = False,
    ) -> list[BaseMessage]:
        msgs = list(messages)
        if system_prompt is None:
            return msgs
        if msgs and isinstance(msgs[0], SystemMessage):
            if replace and msgs[0].content != system_prompt:
                msgs[0] = SystemMessage(content=system_prompt, id=msgs[0].id)
            return msgs
        return [SystemMessage(content=system_prompt)] + msgs

    def _patch_dangling(
        self,
        state: Mapping[str, Any],
        summarized: bool = False,
        config: RunnableConfig | None = None,
    ) -> tuple[Mapping[str, Any], bool]:
        """Patch missing tool responses in a LangGraph message state.

        Tool-calling chat models require every AI tool call to be followed by a
        corresponding ``ToolMessage``. If a tool result is missing because a run
        timed out, failed, or summarization trimmed it away, later model calls can
        fail with provider-side message validation errors. This utility inserts a
        synthetic response for any dangling tool call ID and truncates extremely
        large tool messages.

        Args:
            state: A graph state containing a ``messages`` list.
            summarized: Existing overwrite flag from prior state mutation.

        Returns:
            ``(new_state, full_overwrite_required)``. When the boolean is true,
            callers using an ``add_messages`` reducer should return an
            ``Overwrite(new_state["messages"])`` update rather than appending.
        """
        if "messages" not in state:
            return state, summarized

        new_state = deepcopy(state)
        events = self.events(config)
        dangling_response = (
            "Response Not Found from tool. "
            "May have timed out or been forgotten due to summarization."
        )

        pending_tool_ids: list[str] = []
        for msg in new_state["messages"]:
            if isinstance(msg, ToolMessage):
                if (
                    self.max_single_tool_message_tokens is not None
                    and count_tokens_approximately([msg])
                    > self.max_single_tool_message_tokens
                ):
                    msg.content = "Message too long - truncated."
                    summarized = True
                try:
                    pending_tool_ids.remove(msg.tool_call_id)
                except ValueError:
                    # Orphan tool messages are not ideal, but do not create the
                    # provider-side validation error that missing tool responses do.
                    pass
                continue

            pending_tool_ids.extend(self._message_tool_call_ids(msg))

        if pending_tool_ids:
            summarized = True
            events.emit(
                "Dangling tool calls patched",
                stage="dangling_tool_calls",
                tool_call_ids=list(pending_tool_ids),
            )
            for tool_id in pending_tool_ids:
                for msg_ind, msg in enumerate(new_state["messages"]):
                    if tool_id in self._message_tool_call_ids(msg):
                        new_state["messages"].insert(
                            msg_ind + 1,
                            ToolMessage(
                                content=dangling_response,
                                tool_call_id=tool_id,
                            ),
                        )
                        break

        return new_state, summarized

    def _summarize_context(
        self,
        state: Mapping[str, Any],
        *,
        system_prompt: str | None = None,
        summary_prompt: str | None = None,
        config: RunnableConfig | None = None,
    ) -> tuple[Mapping[str, Any], bool]:
        """Summarize long ``state['messages']`` histories.

        This preserves the first/system message and the last
        ``self.messages_to_keep`` messages, replacing the middle of the
        transcript with an LLM-generated summary when the approximate token count
        reaches 70% of the model context window, or
        ``self.tokens_before_summarize`` when that window is unknown.

        The method also avoids creating dangling tool-call pairs when possible by
        moving tool responses that correspond to summarized-away calls into the
        summarized block.

        The summary request goes through ``tool_llm`` when the agent has one
        and through ``llm`` otherwise, so plain ``BaseAgent`` subclasses can
        summarize too.
        """
        if "messages" not in state:
            return state, False

        new_state = deepcopy(state)
        events = self.events(config)
        messages = list(new_state.get("messages") or [])
        if len(messages) <= 1:
            return new_state, False

        if isinstance(messages[0], SystemMessage):
            head, body = [messages[0]], messages[1:]
        else:
            head, body = [], messages

        tokens_before = count_tokens_approximately(
            messages, tools=list(getattr(self, "tools", {}).values())
        )
        threshold = summarization_threshold(
            self.llm, self.tokens_before_summarize
        )
        if tokens_before < threshold:
            return new_state, False

        events.emit(
            message=f"Summarizing ~{tokens_before} token history to compress context",
            stage="summarize_context",
        )
        keep_count = max(0, int(self.messages_to_keep or 0))
        if keep_count == 0:
            to_summarize, to_keep = body, []
        elif len(body) > keep_count:
            to_summarize, to_keep = body[:-keep_count], body[-keep_count:]
        else:
            # Nothing can be summarized while still preserving the requested tail.
            return new_state, False

        open_ids: set[str] = set()
        for msg in to_summarize:
            open_ids.update(self._message_tool_call_ids(msg))
            if isinstance(msg, ToolMessage):
                open_ids.discard(msg.tool_call_id)
        while (
            to_keep
            and isinstance(to_keep[0], ToolMessage)
            and to_keep[0].tool_call_id in open_ids
        ):
            moved = to_keep.pop(0)
            to_summarize.append(moved)
            open_ids.discard(moved.tool_call_id)
        if open_ids:
            events.emit(
                "Dangling tool calls found during summarization",
                stage="summarize_context",
                tool_call_ids=list(open_ids),
            )

        # Transcript goes over as plain text in one user turn, so no
        # tool-call structure crosses the wire and slice boundaries can't
        # violate any provider's turn-ordering rules.
        request = [
            SystemMessage(content=summary_prompt or _SUMMARIZE_INSTRUCTIONS),
            HumanMessage(
                content=(
                    "The conversation to summarize is below.\n\n<conversation>\n"
                    + _render_for_summary(to_summarize)
                    + "\n</conversation>\n\nSummarize that conversation per your instruction."
                )
            ),
        ]
        summarizer = getattr(self, "tool_llm", None) or self.llm
        summary = summarizer.invoke(request)

        if system_prompt is not None:
            head = [SystemMessage(content=system_prompt)]

        # The summary lands as human-role context rather than as the raw
        # assistant message: with messages_to_keep=0 (and in the absorbed
        # tool-tail case) the summary is the final message, and a history
        # ending on an assistant turn is a request shape Claude 4.6 and
        # newer reject (issue 296).
        summary_message = HumanMessage(
            content="[Summary of the earlier conversation]\n"
            + _message_text(summary),
            id=summary.id,
        )
        new_state["messages"] = head + [summary_message] + to_keep
        return new_state, True

    def prepare_messages_context(
        self,
        state: Mapping[str, Any],
        *,
        system_prompt: str | None = None,
        summary_prompt: str | None = None,
        patch_dangling: bool = True,
        summarize: bool = True,
        sanitize: bool = True,
        portable: bool = True,
    ) -> tuple[Mapping[str, Any], bool]:
        """Apply standard message-history maintenance before an LLM call.

        Returns ``(new_state, full_overwrite_required)``. Graph nodes using the
        ``add_messages`` reducer should use :meth:`messages_update` with the
        returned flag to avoid appending duplicate history after summarization or
        dangling-tool patching.

        With ``portable`` (default), AI messages produced by a different model
        than ``self.llm`` are rebuilt from text + tool calls so a model switch
        (TUI picker, reloaded agent, multi-model gateway) never replays another
        model's reasoning items/signatures; see
        :mod:`ursa.util.message_portability`. Runs before summarization so the
        token count and summary never see foreign signatures.
        """
        new_state = deepcopy(state)
        full_overwrite = False
        if sanitize:
            new_state, full_overwrite = self._sanitize_history(
                new_state, full_overwrite
            )
        if system_prompt is not None and "messages" in new_state:
            fixed = self._ensure_system_first(
                new_state["messages"], system_prompt
            )
            if fixed is not new_state["messages"] and len(fixed) != len(
                new_state["messages"]
            ):
                new_state["messages"] = fixed
                full_overwrite = True
        if portable and "messages" in new_state:
            msgs, changed = make_portable(new_state["messages"], self.llm)
            if changed:
                new_state["messages"] = msgs
                full_overwrite = True
        if summarize:
            # OR the flag: earlier steps (sanitize, system prompt, portability)
            # may already require an overwrite that must not be discarded when
            # no summarization happens.
            new_state, summarized = self._summarize_context(
                new_state,
                system_prompt=system_prompt,
                summary_prompt=summary_prompt,
            )
            full_overwrite = full_overwrite or summarized
        if patch_dangling:
            new_state, full_overwrite = self._patch_dangling(
                new_state, full_overwrite
            )
        return new_state, full_overwrite

    def messages_update(
        self,
        state: Mapping[str, Any],
        message_update: Any,
        *,
        full_overwrite: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a LangGraph-safe update for states with a ``messages`` reducer."""
        update = dict(extra or {})
        if full_overwrite:
            messages = list(state.get("messages") or [])
            if message_update is None:
                update["messages"] = Overwrite(messages)
            else:
                if isinstance(message_update, list):
                    messages.extend(message_update)
                else:
                    messages.append(message_update)
                update["messages"] = Overwrite(messages)
        else:
            update["messages"] = message_update
        return update

    def _normalize_inputs(
        self, inputs: InputLike
    ) -> Mapping[str, Any] | Command:
        """Normalizes various input formats into a standardized mapping.

        This method converts different input types into a consistent dictionary format
        that can be processed by the agent. String inputs are wrapped as messages, while
        mappings are passed through unchanged.

        Args:
            inputs: The input to normalize. Can be a string (which will be converted to a
                message) or a mapping (which will be returned as-is).

        Returns:
            A mapping containing the normalized inputs, with keys appropriate for agent
            processing.

        Raises:
            TypeError: If the input type is not supported (neither string nor mapping).
        """
        if isinstance(inputs, Command):
            # LangGraph resume/update commands must reach the compiled graph
            # unchanged so a persisted interrupted run can continue.
            return inputs
        if isinstance(inputs, str):
            # Adjust to your message type
            return {"messages": [HumanMessage(content=inputs)]}
        if isinstance(inputs, Mapping):
            return inputs
        raise TypeError(f"Unsupported input type: {type(inputs)}")

    @cached_property
    def compiled_graph(self) -> CompiledStateGraph:
        """Return the sync compiled StateGraph application for the agent."""
        graph = self.build_graph()
        compiled = graph.compile(
            checkpointer=self.checkpointer,
            store=self.storage,
        ).with_config({"recursion_limit": 50000})
        return self._finalize_graph(compiled)

    async def _aget_async_compiled_graph(self) -> CompiledStateGraph:
        """Return an async-compatible compiled graph for the agent.

        LangGraph SQLite checkpointers are not interchangeable between sync
        and async execution. A graph compiled with ``SqliteSaver`` cannot be
        awaited with ``ainvoke``. Build a separate graph using async SQLite
        persistence resources for async runs.
        """
        if self._async_compiled_graph is None:
            graph = self.build_graph()
            compiled = graph.compile(
                checkpointer=await self._aget_async_checkpointer(),
                store=await self._aget_async_storage(),
            ).with_config({"recursion_limit": 50000})
            self._async_compiled_graph = self._finalize_graph(compiled)
        return self._async_compiled_graph

    async def _aget_async_checkpointer(self) -> BaseCheckpointSaver | None:
        """Return an async-compatible checkpointer for async graph runs."""
        if self.checkpointer is None:
            return None

        if isinstance(self.checkpointer, AsyncSqliteSaver):
            return self.checkpointer

        if self._async_checkpointer is not None:
            return self._async_checkpointer

        if isinstance(self.checkpointer, SqliteSaver):
            if self._checkpointer_was_provided:
                raise RuntimeError(
                    "This agent was configured with a synchronous SqliteSaver "
                    "checkpointer. Async agent execution requires an async "
                    "checkpointer, such as AsyncSqliteSaver, or URSA-managed "
                    "persistence via agent_name."
                )
            self._async_checkpointer = await Checkpointer.async_from_workspace(
                self.den
            )
            return self._async_checkpointer

        if self._checkpointer_has_async_methods(self.checkpointer):
            return self.checkpointer

        raise RuntimeError(
            "The configured checkpointer does not appear to support LangGraph "
            "async checkpoint methods. Use an async checkpointer for "
            "agent.ainvoke(...), or use URSA-managed persistence via "
            "agent_name."
        )

    @staticmethod
    def _checkpointer_has_async_methods(checkpointer: Any) -> bool:
        required = ("aget_tuple", "alist", "aput", "aput_writes")
        return all(
            inspect.iscoroutinefunction(getattr(type(checkpointer), name, None))
            or inspect.isasyncgenfunction(
                getattr(type(checkpointer), name, None)
            )
            for name in required
        )

    @cached_property
    def storage(self) -> BaseStore:
        """Create a sync SQLite-backed LangGraph store."""
        store_path = self.den / "graph_store.sqlite"
        conn = sqlite3.connect(
            store_path, check_same_thread=False, isolation_level=None
        )
        store = SqliteStore(conn)
        store.setup()
        self._setup_storage_tree(store)
        return store

    async def _aget_async_storage(self) -> BaseStore:
        """Create an async SQLite-backed LangGraph store."""
        if self._async_storage is None:
            import aiosqlite

            store_path = self.den / "graph_store.sqlite"
            conn = await aiosqlite.connect(store_path, isolation_level=None)
            store = AsyncSqliteStore(conn)
            await store.setup()
            await self._asetup_storage_tree(store)
            self._async_storage = store
        return self._async_storage

    def _setup_storage_tree(
        self, store: BaseStore, seen: set[int] | None = None
    ) -> None:
        """Run storage hooks once for every agent in this composition."""
        seen = seen or set()
        marker = id(self)
        if marker in seen:
            return
        seen.add(marker)
        self.hook_storage_setup(store)
        for child in self._agent_nodes.values():
            child._setup_storage_tree(store, seen)

    async def _asetup_storage_tree(
        self, store: BaseStore, seen: set[int] | None = None
    ) -> None:
        """Run async storage hooks once for the full agent composition."""
        seen = seen or set()
        marker = id(self)
        if marker in seen:
            return
        seen.add(marker)
        await self.ahook_storage_setup(store)
        for child in self._agent_nodes.values():
            await child._asetup_storage_tree(store, seen)

    def hook_storage_setup(self, store: BaseStore) -> None:
        pass

    async def ahook_storage_setup(self, store: BaseStore) -> None:
        pass

    def close(self) -> None:
        """Close sync SQLite resources owned by this agent when possible."""
        state = _SYNC_CLOSE_STATE.get()
        token = None
        if state is None:
            state = (set(), set())
            token = _SYNC_CLOSE_STATE.set(state)
        try:
            self._close_tree(*state)
        finally:
            if token is not None:
                _SYNC_CLOSE_STATE.reset(token)

    def _close_tree(
        self, seen_agents: set[int], seen_resources: set[int]
    ) -> None:
        """Close each composed agent and shared resource at most once."""
        marker = id(self)
        if marker in seen_agents:
            return
        seen_agents.add(marker)
        for child in self._agent_nodes.values():
            if id(child) not in seen_agents:
                child.close()

        store = self.__dict__.get("storage")
        if store is not None and id(store.conn) not in seen_resources:
            seen_resources.add(id(store.conn))
            store.conn.close()
        if (
            isinstance(self.checkpointer, SqliteSaver)
            and id(self.checkpointer.conn) not in seen_resources
        ):
            seen_resources.add(id(self.checkpointer.conn))
            self.checkpointer.conn.close()

    async def aclose(self) -> None:
        """Close async SQLite resources owned by this agent when possible."""
        state = _ASYNC_CLOSE_STATE.get()
        token = None
        if state is None:
            state = (set(), set())
            token = _ASYNC_CLOSE_STATE.set(state)
        try:
            await self._aclose_tree(*state)
        finally:
            if token is not None:
                _ASYNC_CLOSE_STATE.reset(token)

    async def _aclose_tree(
        self, seen_agents: set[int], seen_resources: set[int]
    ) -> None:
        """Close each composed async agent and resource at most once."""
        marker = id(self)
        if marker in seen_agents:
            return
        seen_agents.add(marker)
        for child in self._agent_nodes.values():
            if id(child) not in seen_agents:
                await child.aclose()

        if self._async_storage is not None:
            storage_conn = self._async_storage.conn
            storage_marker = id(storage_conn)
            if storage_marker not in seen_resources:
                seen_resources.add(storage_marker)
                await self._async_storage.__aexit__(None, None, None)
                await _stop_store_worker(self._async_storage)
                await self._async_storage.conn.close()

                # aiosqlite.Connection owns a non-daemon worker thread.
                # Closing signals it to stop; joining ensures it has terminated.
                await asyncio.to_thread(storage_conn.join)
            self._async_storage = None
            self._async_compiled_graph = None

        if isinstance(self._async_checkpointer, AsyncSqliteSaver):
            checkpointer_conn = self._async_checkpointer.conn
            checkpointer_marker = id(checkpointer_conn)
            if checkpointer_marker not in seen_resources:
                seen_resources.add(checkpointer_marker)
                await checkpointer_conn.close()
                await asyncio.to_thread(checkpointer_conn.join)

            self._async_checkpointer = None
            self._async_compiled_graph = None

    @final
    def build_graph(self) -> StateGraph:
        """Build and return the StateGraph backing this agent."""
        self.graph = StateGraph(
            self.state_type,
            context_schema=AgentContext,
        )
        self._build_graph()
        return self.graph

    @abstractmethod
    def _build_graph(self) -> None:
        """Construct the StateGraph for this agent without compiling.

        Called during `__post_init__()` after the Agent has been fully
        Initialized (`__post_init__` is called after `__init__`) to
        instantiate `self.graph`

        Agents should implement this to define their their behavior.

        Agents should treat `self.graph` as read-only
        """
        ...

    def _finalize_graph(
        self, graph_app: CompiledStateGraph
    ) -> CompiledStateGraph:
        """Hook for subclasses to wrap or modify the compiled graph."""
        return graph_app

    def _tool_is_async_only(self, tool: Any) -> bool:
        """Return True for tools that can only be invoked asynchronously.

        MCP tools are commonly exposed as StructuredTool instances with a
        coroutine implementation but no synchronous function implementation.
        Those raise errors like:

            "StructuredTool does not support sync invocation."

        when called via `.invoke()`.
        """

        func = getattr(tool, "func", None)
        coroutine = getattr(tool, "coroutine", None)
        return func is None and coroutine is not None

    def _has_async_only_tools(self) -> bool:
        tools_obj = getattr(self, "tools", None)
        if tools_obj:
            try:
                tool_iter = (
                    tools_obj.values()
                    if isinstance(tools_obj, dict)
                    else tools_obj
                )
                if any(self._tool_is_async_only(t) for t in tool_iter):
                    return True
            except Exception:
                pass

        return any(
            child._has_async_only_tools()
            for child in self._agent_nodes.values()
        )

    def _invoke(self, input, **config):
        config = self.build_config(**config)

        # If we have async-only tools (e.g. MCP StructuredTools), we must run the
        # graph via `ainvoke` so ToolNode dispatches tools asynchronously.
        if self._has_async_only_tools():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._ainvoke(input, **config))

            raise RuntimeError(
                "This agent has async-only tools, but `.invoke()` was called "
                "from an async context (a running event loop was detected). "
                "Use `await agent.ainvoke(...)` instead."
            )

        try:
            graph = self.compiled_graph
            result = graph.invoke(input, config=config, context=self.context)
            self._prune_checkpoints_after_terminal_success(graph, config)
            return result
        except Exception as e:
            # Fallback: if a tool raises the canonical sync-invoke error, retry
            # with ainvoke for backwards compatibility.
            if "does not support sync invocation" in str(e):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    return asyncio.run(self._ainvoke(input, **config))
            raise

    async def _ainvoke(self, input, **config):
        config = self.build_config(**config)
        graph = await self._aget_async_compiled_graph()
        try:
            result = await graph.ainvoke(
                input, config=config, context=self.context
            )
            await self._aprune_checkpoints_after_terminal_success(graph, config)
            return result
        finally:
            await self.aclose()

    def _stream(self, input, **config):
        config = self.build_config(**config)
        graph = self.compiled_graph
        yield from graph.stream(input, config=config, context=self.context)
        self._prune_checkpoints_after_terminal_success(graph, config)

    def _prune_checkpoints_after_terminal_success(
        self, graph: CompiledStateGraph, config: RunnableConfig
    ) -> None:
        """Prune completed history for URSA-managed sync SQLite agents."""
        if not self._checkpoint_retention_enabled:
            return
        checkpointer = graph.checkpointer
        if not isinstance(checkpointer, SqliteSaver):
            return
        try:
            snapshot = graph.get_state(config)
            if not is_terminal_checkpoint(snapshot):
                return
            thread_id = str(
                config.get("configurable", {}).get("thread_id", self.thread_id)
            )
            result = prune_sqlite_checkpoints(checkpointer, thread_id)
            if result.pruned:
                logger.info(
                    "Pruned %d checkpoints and %d writes for thread %s "
                    "(%d -> %d bytes)",
                    result.checkpoints_deleted,
                    result.writes_deleted,
                    thread_id,
                    result.size_before,
                    result.size_after,
                )
        except Exception:
            # Retention is maintenance. It must not convert a successful agent
            # result into a failed invocation.
            logger.warning("Checkpoint pruning failed", exc_info=True)

    async def _aprune_checkpoints_after_terminal_success(
        self, graph: CompiledStateGraph, config: RunnableConfig
    ) -> None:
        """Prune completed history for URSA-managed async SQLite agents."""
        if not self._checkpoint_retention_enabled:
            return
        checkpointer = graph.checkpointer
        if not isinstance(checkpointer, AsyncSqliteSaver):
            return
        try:
            snapshot = await graph.aget_state(config)
            if not is_terminal_checkpoint(snapshot):
                return
            thread_id = str(
                config.get("configurable", {}).get("thread_id", self.thread_id)
            )
            result = await aprune_sqlite_checkpoints(checkpointer, thread_id)
            if result.pruned:
                logger.info(
                    "Pruned %d checkpoints and %d writes for thread %s "
                    "(%d -> %d bytes)",
                    result.checkpoints_deleted,
                    result.writes_deleted,
                    thread_id,
                    result.size_before,
                    result.size_after,
                )
        except Exception:
            logger.warning("Checkpoint pruning failed", exc_info=True)

    def __call__(self, inputs: InputLike, /, **kwargs: Any) -> Any:
        """Specify calling behavior for class instance."""
        return self.invoke(inputs, **kwargs)

    # Runtime enforcement: forbid subclasses from overriding invoke
    def __init_subclass__(cls, **kwargs):
        """Ensure subclass does not override key method."""
        super().__init_subclass__(**kwargs)
        if "invoke" in cls.__dict__:
            err_msg = (
                f"{cls.__name__} must not override BaseAgent.invoke(); "
                "implement _invoke() only."
            )
            raise TypeError(err_msg)

        cls._warn_if_state_unregistered()

        # Init graph after subclass has been fully constructed
        orig_init = cls.__init__

        @wraps(orig_init)
        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            self.__post_init__()

        cls.__init__ = __init__

    @classmethod
    def _warn_if_state_unregistered(cls):
        """Warn when a subclass declares a typed state it never registers.

        The graph compiles from ``state_type`` (default ``dict``), so a
        TypedDict named only in the ``BaseAgent[X]`` generic parameter or
        the legacy ``agent_state`` attribute contributes nothing and its
        reducers silently never apply.
        """
        import warnings
        from typing import TypeVar, get_args

        declared = cls.__dict__.get("agent_state")
        if declared is None:
            for base in cls.__dict__.get("__orig_bases__", ()):
                for arg in get_args(base):
                    if isinstance(arg, TypeVar):
                        continue
                    if (
                        isinstance(arg, type)
                        and arg is not dict
                        and issubclass(arg, dict)
                        and hasattr(arg, "__annotations__")
                    ):
                        declared = arg
                        break
                if declared is not None:
                    break
        if declared is None:
            return
        registered = getattr(cls, "state_type", dict)
        if registered is declared:
            return
        warnings.warn(
            f"{cls.__name__} declares state "
            f"{getattr(declared, '__name__', declared)} but its graph "
            f"compiles with "
            f"{getattr(registered, '__name__', registered)}; set "
            f"`state_type = {getattr(declared, '__name__', declared)}` "
            f"so its reducers apply.",
            UnregisteredAgentStateWarning,
            stacklevel=3,
        )

    def __post_init__(self):
        self.build_graph()

    def stream(
        self,
        inputs: InputLike,
        config: Any | None = None,  # allow positional/keyword like LangGraph
        /,
        *,
        raw_debug: bool = False,
        save_json: bool | None = None,
        save_otel: bool | None = None,
        metrics_path: str | None = None,
        save_raw_snapshot: bool | None = None,
        save_raw_records: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        """Streams agent responses with telemetry tracking.

        This method serves as the public streaming entry point for agent interactions.
        It wraps the actual streaming implementation with telemetry tracking to capture
        metrics and debugging information.

        Args:
            inputs: The input to process, which will be normalized internally.
            config: Optional configuration for the agent, compatible with LangGraph
                positional/keyword argument style.
            raw_debug: If True, renders raw debug information in telemetry output.
            save_json: If True, saves telemetry data as JSON.
            metrics_path: Optional file path where metrics should be saved.
            save_raw_snapshot: If True, saves raw snapshot data in telemetry.
            save_raw_records: If True, saves raw record data in telemetry.
            **kwargs: Additional keyword arguments passed to the streaming
                implementation.

        Returns:
            An iterator yielding the agent's responses.

        Note:
            This method tracks invocation depth to properly handle nested agent calls
            and ensure telemetry is only rendered once at the top level.
        """
        # A suspended generator shares its caller's context, so the stream
        # runs in one private copy; otherwise interleaved streams leak depth.
        context = copy_context()
        steps = self._tracked_stream(
            inputs,
            config,
            raw_debug=raw_debug,
            save_json=save_json,
            save_otel=save_otel,
            metrics_path=metrics_path,
            save_raw_snapshot=save_raw_snapshot,
            save_raw_records=save_raw_records,
            **kwargs,
        )
        try:
            while True:
                try:
                    chunk = context.run(next, steps)
                except StopIteration:
                    return
                yield chunk
        finally:
            context.run(steps.close)

    def _tracked_stream(
        self,
        inputs: InputLike,
        config: Any | None,
        *,
        raw_debug: bool,
        save_json: bool | None,
        save_otel: bool | None,
        metrics_path: str | None,
        save_raw_snapshot: bool | None,
        save_raw_records: bool | None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        depth = _INVOKE_DEPTH.get() + 1
        _INVOKE_DEPTH.set(depth)

        try:
            # Start telemetry tracking for top-level invocations only
            if depth == 1:
                self.telemetry.begin_run(
                    agent=self.name, thread_id=self.thread_id
                )

            # Normalize inputs and delegate to the actual streaming implementation
            normalized = self._normalize_inputs(inputs)
            stream_config = dict(config or {})
            yield from self._stream(normalized, **stream_config, **kwargs)

        finally:
            # Decrement invocation depth when exiting
            _INVOKE_DEPTH.set(depth - 1)

            # Render telemetry data only for top-level invocations
            if depth == 1:
                self.telemetry.render(
                    raw=raw_debug,
                    save_json=save_json,
                    save_otel=save_otel,
                    filepath=metrics_path,
                    save_raw_snapshot=save_raw_snapshot,
                    save_raw_records=save_raw_records,
                )

    def _default_node_tags(
        self, name: str, extra: Sequence[str] | None = None
    ) -> list[str]:
        """Generate default tags for a graph node.

        Args:
            name: The name of the node.
            extra: Optional sequence of additional tags to include.

        Returns:
            list[str]: A list of tags for the node, including the agent name, 'graph',
                the node name, and any extra tags provided.
        """
        # Start with standard tags: agent name, graph indicator, and node name
        tags = [self.name, "graph", name]

        # Add any extra tags if provided
        if extra:
            tags.extend(extra)

        return tags

    def _node_cfg(self, name: str, *extra_tags: str) -> dict:
        """Build a consistent configuration for a node/runnable.

        Creates a configuration dict that can be reapplied after operations like
        .map(), subgraph compile, etc.

        Args:
            name: The name of the node.
            *extra_tags: Additional tags to include in the node configuration.

        Returns:
            dict: A configuration dictionary with run_name, tags, and metadata.
        """
        # Determine the namespace - use first extra tag if available, otherwise
        # convert agent name to snake_case
        ns = extra_tags[0] if extra_tags else _to_snake(self.name)

        # Combine all tags: agent name, graph indicator, node name, and any extra tags
        tags = [self.name, "graph", name, *extra_tags]

        # Return the complete configuration dictionary
        return dict(
            run_name="node",  # keep "node:" prefixing in the timer
            tags=tags,
            metadata={
                "langgraph_node": name,
                "ursa_ns": ns,
                "ursa_agent": self.name,
            },
        )

    def ns(self, runnable_or_fn, name: str, *extra_tags: str):
        """Return a runnable with node configuration applied.

        Applies the agent's node configuration to a runnable or callable. This method
        should be called again after operations like .map() or subgraph .compile() as
        these operations may drop configuration.

        Args:
            runnable_or_fn: A runnable or callable to configure.
            name: The name to assign to this node.
            *extra_tags: Additional tags to apply to the node.

        Returns:
            A configured runnable with the agent's node configuration applied.
        """
        # Convert input to a runnable if it's not already one
        r = coerce_to_runnable(runnable_or_fn, name=name, trace=True)
        # Apply node configuration and return the configured runnable
        return r.with_config(**self._node_cfg(name, *extra_tags))

    def _wrap_node(self, fn_or_runnable, name: str, *extra_tags: str):
        """Wrap a function or runnable as a node in the graph.

        This is a convenience wrapper around the ns() method.

        Args:
            fn_or_runnable: A function or runnable to wrap as a node.
            name: The name to assign to this node.
            *extra_tags: Additional tags to apply to the node.

        Returns:
            A configured runnable with the agent's node configuration applied.
        """
        return self.ns(fn_or_runnable, name, *extra_tags)

    def _wrap_cond(self, fn: Any, name: str, *extra_tags: str):
        """Wrap a conditional function as a routing node in the graph.

        Creates a runnable lambda with routing-specific configuration.

        Args:
            fn: The conditional function to wrap.
            name: The name of the routing node.
            *extra_tags: Additional tags to apply to the node.

        Returns:
            A configured RunnableLambda with routing-specific metadata.
        """
        # Use the first extra tag as namespace, or fall back to agent name in snake_case
        ns = extra_tags[0] if extra_tags else _to_snake(self.name)

        # Create and return a configured RunnableLambda for routing
        return RunnableLambda(fn).with_config(
            run_name="node",
            tags=[
                self.name,
                "graph",
                f"route:{name}",
                *extra_tags,
            ],
            metadata={
                "langgraph_node": f"route:{name}",
                "ursa_ns": ns,
                "ursa_agent": self.name,
            },
        )

    def _named(self, runnable: Any, name: str, *extra_tags: str):
        """Apply a specific name and configuration to a runnable.

        Configures a runnable with a specific name and the agent's metadata.

        Args:
            runnable: The runnable to configure.
            name: The name to assign to this runnable.
            *extra_tags: Additional tags to apply to the runnable.

        Returns:
            A configured runnable with the specified name and agent metadata.
        """
        # Use the first extra tag as namespace, or fall back to agent name in snake_case
        ns = extra_tags[0] if extra_tags else _to_snake(self.name)

        # Apply configuration and return the configured runnable
        return runnable.with_config(
            run_name=name,
            tags=[self.name, "graph", name, *extra_tags],
            metadata={
                "langgraph_node": name,
                "ursa_ns": ns,
                "ursa_agent": self.name,
            },
        )


async def _stop_store_worker(store: Any) -> None:
    """Stop a LangGraph batched store's worker task while the loop runs.

    ``AsyncBatchedBaseStore`` only cancels its worker in ``__del__``. When the
    store is dropped right before the event loop closes, that cancelled task
    never finishes and Python logs "Task was destroyed but it is pending".
    """
    task = getattr(store, "_task", None)
    if task is None or task.done():
        return
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _default_tool_error_handler(e: Exception):
    if isinstance(e, ToolInvocationError):
        return e.message
    elif isinstance(e, ToolException):
        return str(e)
    # Report any other tool failure back to the model instead of aborting the
    # whole graph run. Graph interrupts never reach this handler.
    return f"Tool error ({type(e).__name__}): {e}"


_NETWORK_TOOL_NAMES = {
    "download_file_tool",
    "run_arxiv_search",
    "run_osti_search",
    "run_web_search",
}


class AgentWithTools:
    """Mixin that equips an agent with LangGraph tools management."""

    def __init__(
        self,
        *args,
        tools: list[BaseTool] | dict[str, BaseTool] | None = None,
        safe_codes: list[str] | None = None,
        handle_tool_errors=_default_tool_error_handler,
        **kwargs,
    ):
        self._tools: dict[str, BaseTool] = {}
        self.safe_codes = set(safe_codes or [])
        self.handle_tool_errors = handle_tool_errors
        self.tool_node = ToolNode([])
        self._apply_tools(tools, rebuild_graph=False)
        super().__init__(*args, **kwargs)
        self.tool_llm = self.llm.model_copy()

        if getattr(self, "rag_tools", ()):
            from ursa.rag.tools import build_rag_tools

            rag_tools = build_rag_tools(
                names=self.rag_tools,
                group=self.rag_tool_group or self.group or "default",
                llm=self.llm,
                embedding=getattr(self, "rag_tool_embedding", None),
                return_k=self.rag_tool_return_k,
            )
            if rag_tools:
                merged = dict(self._tools)
                merged.update({tool.name: tool for tool in rag_tools})
                self._apply_tools(merged, rebuild_graph=False)

    def __post_init__(self):
        super().__post_init__()

    def hook_storage_setup(self, store: BaseStore) -> None:
        if store is None:
            return
        for safe_code in self.safe_codes:
            store.put(
                ("workspace", "safe_codes"),
                safe_code,
                {},
            )

    async def ahook_storage_setup(self, store: BaseStore) -> None:
        if store is None:
            return
        for safe_code in self.safe_codes:
            await store.aput(
                ("workspace", "safe_codes"),
                safe_code,
                {},
            )

    @property
    def tools(self) -> dict[str, BaseTool]:
        return dict(self._tools)

    @tools.setter
    def tools(self, tools: dict[str, BaseTool] | list[BaseTool] | None):
        self._apply_tools(tools)

    def add_tool(self, tools: BaseTool | list[BaseTool]) -> None:
        bundle = tools if isinstance(tools, list) else [tools]
        merged = dict(self._tools)
        merged.update({tool.name: tool for tool in bundle})
        self._apply_tools(merged)

    async def add_mcp_tools(
        self,
        client: MultiServerMCPClient,
        tool_name: None | str | list[str] = None,
    ) -> dict[str, str]:
        """Add tools from an MCP client to the agent

        Args:
           client: the MCP client to add tools from
           tool_name: if provided, only add named tools

        Returns:
            MCP server names keyed by the attached tool name. Clients that do
            not expose named connections return an empty mapping.
        """

        def discover_and_apply() -> dict[str, str]:
            from ursa.util.mcp import load_mcp_tools_with_sources

            # MCP adapters perform synchronous session/schema setup around
            # their async I/O, and applying tools rebuilds the graph. Own one
            # worker boundary for the complete operation so every caller—not
            # only Textual—keeps its event loop responsive.
            tools, tool_sources = asyncio.run(
                load_mcp_tools_with_sources(client)
            )
            selected = tool_name
            if selected is not None:
                selected = (
                    selected if isinstance(selected, list) else [selected]
                )
                tools = [tool for tool in tools if tool.name in selected]
                attached_names = {tool.name for tool in tools}
                tool_sources = {
                    name: server
                    for name, server in tool_sources.items()
                    if name in attached_names
                }
            self.add_tool(tools)
            return tool_sources

        return await asyncio.to_thread(discover_and_apply)

    def remove_tool(self, tool_names: str | list[str]) -> None:
        names = tool_names if isinstance(tool_names, list) else [tool_names]
        trimmed = {
            name: tool
            for name, tool in self._tools.items()
            if name not in names
        }
        self._apply_tools(trimmed)

    def _apply_tools(
        self,
        tools: dict[str, BaseTool] | list[BaseTool] | None,
        *,
        rebuild_graph: bool = True,
    ) -> None:
        if tools is None:
            mapping: dict[str, BaseTool] = {}
        elif isinstance(tools, dict):
            mapping = dict(tools)
        else:
            mapping = {tool.name: tool for tool in tools}

        if not network_access_enabled():
            mapping = {
                name: tool
                for name, tool in mapping.items()
                if name not in _NETWORK_TOOL_NAMES
            }

        if not terminal_sessions_supported():
            # Cover explicitly supplied built-ins, including later add_tool calls.
            from ursa.tools.term_tool import TERM_TOOLS

            mapping = {
                name: tool
                for name, tool in mapping.items()
                if not any(tool is terminal for terminal in TERM_TOOLS)
            }

        self._tools = mapping
        self.tool_node = ToolNode(
            list(self._tools.values()),
            handle_tool_errors=self.handle_tool_errors,
        )

        if rebuild_graph and hasattr(self, "build_graph"):
            self._invalidate_compiled_graphs()
            if hasattr(self, "graph"):
                self.build_graph()
