"""Per-agent inbox lifecycle and local agent hierarchies."""

from __future__ import annotations

import asyncio
import inspect
import logging
from contextvars import copy_context
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)

from ursa.agents.base import _INVOKE_DEPTH, BaseAgent, InputLike
from ursa.messaging.coordination import (
    MessageWait,
    SubagentNameError,
    check_capacity,
    resolve_message_routes,
    validate_subagent_name,
    wait_dependency,
    wait_for_completion,
    wake_waiters,
)
from ursa.messaging.messages import (
    AgentMessage,
    agent_message_wait_result,
    attach_agent_message_instructions,
)
from ursa.security import enforce_model_group_policy
from ursa.util.async_utils import maybe_await

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel
    from langchain.embeddings import Embeddings

    from ursa.runtime.agent_runtime import _ProcessRuntimeBridge


logger = logging.getLogger(__name__)


_OnStart = Callable[[AgentMessage], Awaitable[None] | None]
_OnEnd = Callable[[AgentMessage, bool], Awaitable[None] | None]


@dataclass(slots=True)
class _QueuedAgentMessage:
    message: AgentMessage
    response: asyncio.Future[Any] | None
    on_start: _OnStart | None
    on_end: _OnEnd | None


class MailboxMixin:
    """Add an inbox and a local hierarchy to a BaseAgent. Place this mixin first.

    Each agent processes one inbox message at a time. Separate agents can run
    concurrently, so parents and siblings can exchange messages without sharing
    mutable invocation state.
    """

    _process_runtime: _ProcessRuntimeBridge | None = None

    def __init__(
        self,
        llm: BaseChatModel,
        *args: Any,
        subagent_llm: BaseChatModel | None = None,
        subagent_embedding: Embeddings | None = None,
        subagent_max_agents: int | None = 32,
        subagent_max_depth: int | None = 3,
        **kwargs: Any,
    ) -> None:
        """Configure local child defaults and limits for the whole hierarchy.

        Children inherit the unbound model and RAG embedding unless overridden.
        A zero limit disables spawning and None removes that limit.
        """
        for name, value in (
            ("subagent_max_agents", subagent_max_agents),
            ("subagent_max_depth", subagent_max_depth),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        super().__init__(llm, *args, **kwargs)
        # Each child binds its own headers and tools during construction.
        if subagent_llm is not None and subagent_llm is not llm:
            enforce_model_group_policy(subagent_llm, self.group)
        self._subagent_llm = llm if subagent_llm is None else subagent_llm
        self._subagent_embedding = (
            self.rag_tool_embedding
            if subagent_embedding is None
            else subagent_embedding
        )
        self._subagent_max_agents = subagent_max_agents
        self._subagent_max_depth = subagent_max_depth

        self._parent_agent: MailboxMixin | None = None
        self._subagents: dict[str, MailboxMixin] = {}
        self._subagent_stop_tasks: set[asyncio.Task[None]] = set()
        self._subagent_hierarchy_lock = RLock()
        self._hierarchy_name: str | None = None
        self._stopping_agent_path: str | None = None

        self._message_inbox: (
            asyncio.Queue[_QueuedAgentMessage | None] | None
        ) = None
        self._message_loop_task: asyncio.Task[None] | None = None
        self._message_event_loop: asyncio.AbstractEventLoop | None = None
        self._message_loop_stopping = False
        self._current_agent_message: AgentMessage | None = None
        # Tools such as ``wait_for`` can await another member's work without
        # blocking this actor's inbox.  A newly accepted message wakes those
        # tools so the model can handle the message promptly.
        self._message_waiters: set[MessageWait[MailboxMixin]] = set()

        self._async_invocation_lock: asyncio.Lock | None = None
        self._async_invocation_loop: asyncio.AbstractEventLoop | None = None
        self._async_invocation_owner: asyncio.Task[Any] | None = None

    @property
    def parent_agent(self) -> MailboxMixin | None:
        """Return this agent's parent, if it has one."""
        return self._parent_agent

    @property
    def subagents(self) -> Mapping[str, MailboxMixin]:
        """Return a read-only view of this agent's immediate children."""
        return MappingProxyType(self._subagents)

    @property
    def hierarchy_name(self) -> str:
        return self._hierarchy_name or "root"

    @property
    def agent_path(self) -> str:
        """Return this agent's slash-delimited path from the root."""
        if self._process_runtime is not None:
            return self._process_runtime.agent_path
        names = [agent.hierarchy_name for agent in self._ancestors()]
        return "/".join(reversed(names))

    def _ancestors(self) -> Iterator[MailboxMixin]:
        """Walk from this agent to its root, rejecting hierarchy cycles."""
        current: MailboxMixin | None = self
        seen: set[int] = set()
        while current is not None:
            if id(current) in seen:
                raise RuntimeError("Cycle detected in agent hierarchy")
            seen.add(id(current))
            yield current
            current = current.parent_agent

    @property
    def root_agent(self) -> MailboxMixin:
        return next(
            agent for agent in self._ancestors() if agent.parent_agent is None
        )

    async def post_message(
        self,
        content: InputLike,
        *,
        sender: str = "user",
        metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        system_message: str | None = None,
        on_start: _OnStart | None = None,
        on_end: _OnEnd | None = None,
    ) -> AgentMessage:
        """Queue a one-way message to this agent."""
        return await self._enqueue_agent_message(
            content,
            sender,
            metadata,
            config,
            system_message,
            on_start=on_start,
            on_end=on_end,
        )

    async def request(
        self,
        content: InputLike,
        *,
        sender: str = "user",
        metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        system_message: str | None = None,
        on_start: _OnStart | None = None,
    ) -> Any:
        """Queue a message and wait for the agent's result."""
        response = asyncio.get_running_loop().create_future()
        await self._enqueue_agent_message(
            content,
            sender,
            metadata,
            config,
            system_message,
            response=response,
            on_start=on_start,
        )
        return await response

    async def send_message(
        self,
        target: str | MailboxMixin,
        content: InputLike,
        *,
        metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> AgentMessage:
        """Send a one-way message to another agent."""
        recipient = self.resolve_agent(target)
        return await recipient.post_message(
            content,
            sender=self.agent_path,
            metadata=metadata,
            config=config,
        )

    async def ask_agent(
        self,
        target: str | MailboxMixin,
        content: InputLike,
        *,
        metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        on_start: _OnStart | None = None,
    ) -> Any:
        """Send a message to another agent and wait for its result."""
        recipient = self.resolve_agent(target)
        return await recipient.request(
            content,
            sender=self.agent_path,
            metadata=metadata,
            config=config,
            on_start=on_start,
        )

    def start_message_loop(self) -> asyncio.Task[None]:
        """Start this agent's inbox worker in the current event loop."""
        loop = asyncio.get_running_loop()
        if self._message_loop_stopping:
            raise RuntimeError(
                "Agent inbox is stopping; try again after shutdown"
            )
        task = self._message_loop_task
        if task is not None and not task.done():
            if self._message_event_loop is not loop:
                raise RuntimeError(
                    "Agent inbox is active in another event loop"
                )
            return task
        if self._message_event_loop is not loop:
            if (
                self._message_inbox is not None
                and not self._message_inbox.empty()
            ):
                raise RuntimeError(
                    "Pending messages belong to another event loop"
                )
            self._message_inbox = asyncio.Queue()
            self._message_event_loop = loop

        # Keep UI bindings, but start child telemetry independently of the parent.
        context = copy_context()
        context.run(_INVOKE_DEPTH.set, 0)
        task = loop.create_task(
            self._run_message_loop(),
            name=f"ursa-message-loop:{self.agent_path}",
            context=context,
        )
        self._message_loop_task = task
        return task

    async def wait_for_messages(self) -> None:
        """Wait for all messages accepted by the inbox to finish."""
        if self._message_inbox is not None:
            await self._message_inbox.join()

    async def stop_message_loop(
        self,
        *,
        descendants: bool = True,
        cancel: bool = False,
    ) -> None:
        """Stop this inbox, gracefully unless ``cancel`` is true."""
        if descendants and self._subagents:
            await asyncio.gather(
                *(
                    child.stop_message_loop(cancel=cancel)
                    for child in tuple(self._subagents.values())
                )
            )
        task = self._message_loop_task
        inbox = self._message_inbox
        if task is None or task.done():
            self._cancel_queued_responses()
            return
        if task is asyncio.current_task():
            raise RuntimeError("An agent cannot stop its own message loop")
        if self._message_loop_stopping:
            await task
            return
        # Close admission before adding the sentinel. Otherwise a request can
        # be queued behind the sentinel and wait forever after the worker exits.
        self._message_loop_stopping = True
        try:
            if cancel:
                task.cancel()
            elif inbox is not None:
                await inbox.put(None)
            try:
                await task
            except asyncio.CancelledError:
                if not cancel:
                    raise
        finally:
            if cancel:
                self._cancel_queued_responses()
            self._message_loop_task = None
            self._message_loop_stopping = False

    async def ahandle_message(self, message: AgentMessage) -> Any:
        """Handle an inbox message; subclasses may override this hook."""
        inputs = attach_agent_message_instructions(
            message.content,
            sender=message.sender,
            recipient=message.recipient,
            system_message=message.system_message,
        )
        config = dict(message.config)
        metadata = dict(config.get("metadata") or {})
        metadata.update(message.metadata)
        metadata.update({
            "ursa_message_id": message.message_id,
            "ursa_message_sender": message.sender,
            "ursa_message_recipient": message.recipient,
        })
        config["metadata"] = metadata
        return await self.ainvoke(inputs, config=config)

    async def _enqueue_agent_message(
        self,
        content: InputLike,
        sender: str,
        metadata: Mapping[str, Any] | None,
        config: Mapping[str, Any] | None,
        system_message: str | None,
        *,
        response: asyncio.Future[Any] | None = None,
        on_start: _OnStart | None = None,
        on_end: _OnEnd | None = None,
    ) -> AgentMessage:
        self._ensure_hierarchy_accepting_messages()
        message = AgentMessage(
            content=content,
            sender=sender,
            recipient=self.agent_path,
            metadata=metadata or {},
            config=config or {},
            system_message=system_message,
        )
        # A wait can consume a one-way delivery. Requests must still run the
        # handler so their callers receive a result.
        delivery = None
        if response is None and self._message_waiters:
            delivery = agent_message_wait_result(
                sender, message.recipient, str(content)
            )
        if not wake_waiters(self._message_waiters, delivery):
            self.start_message_loop()
            assert self._message_inbox is not None
            await self._message_inbox.put(
                _QueuedAgentMessage(message, response, on_start, on_end)
            )
        return message

    async def _wait_for_agents(
        self,
        recipients: Sequence[MailboxMixin],
        timeout: float,
        wait_all: bool,
    ) -> str:
        """Wait for local work, allowing a delivery to interrupt the wait."""

        def completed() -> list[tuple[str, str | None]]:
            ready: list[tuple[str, str | None]] = []
            for recipient in recipients:
                if not recipient.is_working:
                    ready.append((recipient.agent_path, None))
                elif relation := recipient._wait_dependency_relation(self):
                    # Waiting on this agent would close a dependency cycle.
                    ready.append((recipient.agent_path, relation))
            return ready

        waiter = MessageWait(targets=tuple(recipients))
        self._message_waiters.add(waiter)
        try:
            return await wait_for_completion(
                waiter,
                [recipient.agent_path for recipient in recipients],
                completed,
                timeout,
                wait_all,
            )
        finally:
            self._message_waiters.discard(waiter)

    def _wait_dependency_relation(self, target: MailboxMixin) -> str | None:
        return wait_dependency(
            self,
            target,
            lambda agent: (
                dependency
                for waiter in agent._message_waiters
                for dependency in waiter.targets
            ),
        )

    async def _notify_message_callback(
        self, item: _QueuedAgentMessage, phase: str, *args: Any
    ) -> None:
        callback = getattr(item, f"on_{phase}")
        if callback is not None:
            try:
                await maybe_await(callback(item.message, *args))
            except Exception:
                logger.exception(
                    f"Agent %s message-{phase} callback failed for %s",
                    self.agent_path,
                    item.message.message_id,
                )

    async def _run_message_loop(self) -> None:
        inbox = self._message_inbox
        assert inbox is not None
        while True:
            item = await inbox.get()
            try:
                if item is None:
                    return
                self._current_agent_message = item.message
                await self._handle_queued_message(item)
            finally:
                self._current_agent_message = None
                inbox.task_done()

    async def _handle_queued_message(self, item: _QueuedAgentMessage) -> None:
        response = item.response
        succeeded = False
        try:
            await self._notify_message_callback(item, "start")
            result = await asyncio.create_task(
                self.ahandle_message(item.message)
            )
        except asyncio.CancelledError:
            if response is not None:
                response.cancel()
            if asyncio.current_task().cancelling():
                raise
        except Exception as exc:
            if response is not None and not response.done():
                response.set_exception(exc)
            else:
                logger.exception(
                    "Agent %s failed handling message %s",
                    self.agent_path,
                    item.message.message_id,
                )
        else:
            succeeded = True
            if response is not None and not response.done():
                response.set_result(result)
        finally:
            await self._notify_message_callback(item, "end", succeeded)

    def _cancel_queued_responses(self) -> None:
        inbox = self._message_inbox
        if inbox is None:
            return
        while not inbox.empty():
            item = inbox.get_nowait()
            if item is not None and item.response is not None:
                item.response.cancel()
            inbox.task_done()

    def _get_async_invocation_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._async_invocation_lock
        if lock is None or self._async_invocation_loop is not loop:
            if lock is not None and lock.locked():
                raise RuntimeError(
                    "Agent is already running in another event loop"
                )
            lock = asyncio.Lock()
            self._async_invocation_lock = lock
            self._async_invocation_loop = loop
        return lock

    async def _ainvoke_engine(self, invoke_method, *args: Any, **kwargs: Any):
        """Serialize calls per agent, allowing reentry by the owning task."""
        current = asyncio.current_task()
        invoke = super()._ainvoke_engine
        if self._async_invocation_owner is current:
            return await invoke(invoke_method, *args, **kwargs)
        async with self._get_async_invocation_lock():
            self._async_invocation_owner = current
            try:
                return await invoke(invoke_method, *args, **kwargs)
            finally:
                self._async_invocation_owner = None

    @property
    def current_message(self) -> AgentMessage | None:
        """Return the inbox envelope currently being handled."""
        return self._current_agent_message

    @property
    def is_working(self) -> bool:
        """Whether this agent is currently handling an invocation."""
        task = self._async_invocation_owner
        return (
            self._current_agent_message is not None
            or self.pending_messages > 0
            or (task is not None and not task.done())
        )

    @property
    def is_waiting(self) -> bool:
        """Whether a hierarchy ``wait_for`` call currently blocks this agent.

        A waiting agent has yielded its model turn. Wait tools use the active
        dependency graph to recognize only reciprocal wait cycles as ready.
        """
        return bool(self._message_waiters)

    @property
    def message_loop_running(self) -> bool:
        task = self._message_loop_task
        return task is not None and not task.done()

    @property
    def pending_messages(self) -> int:
        return self._message_inbox.qsize() if self._message_inbox else 0

    def walk_agents(self) -> Iterator[MailboxMixin]:
        """Yield this agent and all descendants in depth-first order."""
        yield self
        for child in tuple(self._subagents.values()):
            yield from child.walk_agents()

    def _ensure_hierarchy_accepting_messages(self) -> None:
        if path := self._stopping_agent_path:
            raise RuntimeError(f"Agent {path!r} is stopping")

    def _make_subagent(
        self,
        agent: MailboxMixin
        | Callable[..., MailboxMixin | Awaitable[MailboxMixin]]
        | None,
        kwargs: dict[str, Any],
    ) -> MailboxMixin | Awaitable[MailboxMixin]:
        self._ensure_hierarchy_accepting_messages()
        if isinstance(agent, MailboxMixin):
            if kwargs:
                raise TypeError("agent_kwargs cannot accompany an instance")
            return agent
        # BaseAgent instances are callable, but are never factories.
        if isinstance(agent, BaseAgent) or (
            isinstance(agent, type)
            and issubclass(agent, BaseAgent)
            and not issubclass(agent, MailboxMixin)
        ):
            raise TypeError("subagent must implement MailboxMixin")
        self._validate_subagent_capacity()
        factory = type(self) if agent is None else agent
        root = self.root_agent
        kwargs.setdefault("llm", self._subagent_llm)
        kwargs.setdefault("workspace", self.workspace)
        kwargs.setdefault("group", self.group)
        kwargs.setdefault("rag_tool_embedding", self._subagent_embedding)
        kwargs.setdefault("subagent_max_agents", root._subagent_max_agents)
        kwargs.setdefault("subagent_max_depth", root._subagent_max_depth)
        return factory(**kwargs)

    def _validate_subagent_capacity(
        self, agent: MailboxMixin | None = None
    ) -> None:
        root = self.root_agent
        count = sum(1 for _ in root.walk_agents()) - 1  # Exclude the root.
        added, subtree_depth = 1, 0
        if agent is not None and agent._subagents:
            subtree = list(agent.walk_agents())
            added = len(subtree)
            subtree_depth = max(
                member.agent_path.count("/") for member in subtree
            )
        check_capacity(
            count + added,
            self.agent_path.count("/") + 1 + subtree_depth,
            root._subagent_max_agents,
            root._subagent_max_depth,
        )

    def attach_subagent(self, name: str, agent: MailboxMixin) -> MailboxMixin:
        """Attach an existing agent as an immediate child."""
        self._ensure_hierarchy_accepting_messages()
        validate_subagent_name(name)
        if not isinstance(agent, MailboxMixin):
            raise TypeError("subagent must implement MailboxMixin")
        agent._ensure_hierarchy_accepting_messages()
        with self.root_agent._subagent_hierarchy_lock:
            if name in self._subagents:
                raise SubagentNameError(
                    f"Subagent name already exists: {name!r}"
                )
            if agent is self:
                raise ValueError("An agent cannot be its own subagent")
            if agent.parent_agent is not None:
                raise ValueError(
                    f"Agent {agent.agent_path!r} already has a parent"
                )
            if any(ancestor is agent for ancestor in self._ancestors()):
                raise ValueError("Attaching this agent would create a cycle")
            self._validate_subagent_capacity(agent)
            agent._parent_agent = self
            agent._hierarchy_name = name
            self._subagents[name] = agent
        return agent

    def spawn_subagent(
        self,
        name: str,
        agent: MailboxMixin | Callable[..., MailboxMixin] | None = None,
        /,
        **agent_kwargs: Any,
    ) -> MailboxMixin:
        """Construct and attach a child, inheriting common configuration."""
        child = self._make_subagent(agent, agent_kwargs)
        if inspect.isawaitable(child):
            if inspect.iscoroutine(child):
                child.close()
            raise TypeError(
                "Async factories require `await aspawn_subagent(...)`"
            )
        return self.attach_subagent(name, child)

    async def aspawn_subagent(
        self,
        name: str,
        agent: MailboxMixin
        | Callable[..., MailboxMixin | Awaitable[MailboxMixin]]
        | None = None,
        /,
        **agent_kwargs: Any,
    ) -> MailboxMixin:
        """Async-factory variant of :meth:`spawn_subagent`."""
        child = await maybe_await(self._make_subagent(agent, agent_kwargs))
        return self.attach_subagent(name, child)

    def _child(self, name: str) -> MailboxMixin:
        try:
            return self._subagents[name]
        except KeyError:
            raise KeyError(f"Unknown immediate subagent: {name!r}") from None

    def _detach_child(self, name: str, *, stopping: bool) -> MailboxMixin:
        with self.root_agent._subagent_hierarchy_lock:
            child = self._child(name)
            if stopping:
                # Save paths before unlinking, so stale references report the
                # original path and cannot start work during shutdown.
                for member in child.walk_agents():
                    member._stopping_agent_path = member.agent_path
            elif child.message_loop_running:
                raise RuntimeError(
                    "Cannot detach a running child; use despawn_subagent"
                )
            del self._subagents[name]
            child._parent_agent = None
            child._hierarchy_name = None
            return child

    def detach_subagent(self, name: str) -> MailboxMixin:
        """Detach and return an idle immediate child."""
        return self._detach_child(name, stopping=False)

    async def despawn_subagent(
        self, name: str, *, cancel: bool = False
    ) -> MailboxMixin:
        """Stop a child's inbox and its descendants before detaching it."""
        await self._child(name).stop_message_loop(cancel=cancel)
        return self.detach_subagent(name)

    def stop_subagent(self, name: str) -> MailboxMixin:
        """Detach a child immediately and stop its subtree in the background."""
        child = self._detach_child(name, stopping=True)
        task = asyncio.create_task(
            child.stop_message_loop(cancel=True),
            name=f"ursa-stop-subagent:{child._stopping_agent_path}",
        )
        self._subagent_stop_tasks.add(task)

        def stopped(completed: asyncio.Task[None]) -> None:
            self._subagent_stop_tasks.discard(completed)
            if completed.cancelled():
                return
            try:
                completed.result()
            except Exception:
                logger.exception("Failed stopping subagent %s", name)

        task.add_done_callback(stopped)
        return child

    def resolve_agent(self, target: str | MailboxMixin) -> MailboxMixin:
        """Resolve an object, relative path, or root-qualified path."""
        if isinstance(target, MailboxMixin):
            if target.root_agent is not self.root_agent:
                raise ValueError("Target belongs to a different hierarchy")
            return target
        if not isinstance(target, str) or not target.strip():
            raise TypeError("target must be a MailboxMixin or non-empty path")
        raw = target.strip()
        if raw == "parent" and self.parent_agent is None:
            raise KeyError("The root agent has no parent")
        root = self.root_agent
        absolute = raw.startswith("/")
        parts = [part for part in raw.strip("/").split("/") if part]
        if parts and parts[0] == "root":
            absolute = True
            parts.pop(0)
        current: MailboxMixin = root if absolute else self
        if (
            not absolute
            and len(parts) == 1
            and parts[0] not in current.subagents
            and current.parent_agent is not None
            and parts[0] in current.parent_agent.subagents
        ):
            current = current.parent_agent
        for part in parts:
            if part in {".", "self"}:
                continue
            if part in {"..", "parent"}:
                if current.parent_agent is None:
                    raise KeyError(f"Path escapes hierarchy root: {raw!r}")
                current = current.parent_agent
                continue
            try:
                current = current.subagents[part]
            except KeyError:
                raise KeyError(
                    f"Unknown agent path {raw!r} from {self.agent_path!r}"
                ) from None
        return current

    def resolve_message_targets(
        self, target: str | Sequence[str]
    ) -> list[MailboxMixin]:
        """Resolve message routes, expanding hierarchy group selectors.

        ``@everyone`` addresses every other member of this hierarchy.
        ``@supervisor``, ``@peers``, and ``@reports`` address the immediate
        supervisor, same-supervisor peers, and immediate reports respectively.
        Group selectors are only message routes; ordinary path
        resolution remains unchanged for other hierarchy operations.
        """
        routes = [target] if isinstance(target, str) else list(target)
        if not routes or not all(
            isinstance(item, str) and item.strip() for item in routes
        ):
            raise TypeError(
                "target must be a non-empty agent path or list of paths"
            )

        def resolve(path: str) -> tuple[MailboxMixin, str]:
            recipient = self.resolve_agent(path)
            return recipient, recipient.agent_path

        try:
            return [
                recipient
                for recipient, _path in resolve_message_routes(
                    self.agent_path,
                    routes,
                    [
                        member.agent_path
                        for member in self.root_agent.walk_agents()
                    ],
                    resolve,
                )
            ]
        except ValueError as exc:
            raise KeyError(str(exc)) from exc
