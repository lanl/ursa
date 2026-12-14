"""Git-aware coding agent with pluggable language support."""

from __future__ import annotations

import logging

from langchain.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from ursa.agents.execution_agent import ExecutionAgent
from ursa.prompt_library.git_prompts import compose_git_prompt

# Lazy import to avoid circular deps at module level
from ursa.prompt_library.go_prompts import go_language_prompt
from ursa.sandbox import network_access_enabled
from ursa.tools.git_tools import GIT_TOOLS
from ursa.tools.go_tools import GO_TOOLS
from ursa.tools.write_code_tool import write_code_with_repo

LANGUAGE_REGISTRY: dict[str, dict] = {
    "generic": {
        "tools": None,
        "prompt": None,
        "safe_codes": [],
    },
    "go": {
        "tools": GO_TOOLS,
        "prompt": go_language_prompt,
        "safe_codes": ["go"],
    },
    "markdown": {
        "tools": None,
        "prompt": None,
        "safe_codes": ["markdown"],
    },
}

LOGGER = logging.getLogger(__name__)


class GitAgent(ExecutionAgent):
    """Execution agent with git tools and optional language-specific extensions.

    Use directly for language-agnostic git work, or pass ``language_tools``,
    ``language_prompt``, and ``safe_codes`` for a language-specific variant.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        language_tools: list[BaseTool] | None = None,
        language_prompt: str | None = None,
        safe_codes: list[str] | None = None,
        **kwargs,
    ):
        if not network_access_enabled():
            raise RuntimeError(
                f"{type(self).__name__} requires network access and is disabled "
                "when URSA network access is disallowed. Git commit hooks and language "
                "tool subprocesses execute outside the run_command network "
                "sandbox."
            )
        extra_tools: list[BaseTool] = [*GIT_TOOLS, write_code_with_repo]
        if language_tools:
            extra_tools.extend(language_tools)

        super().__init__(
            llm=llm,
            extra_tools=extra_tools,
            safe_codes=safe_codes or [],
            **kwargs,
        )

        self.executor_prompt = compose_git_prompt(language_prompt or "")

        self.remove_tool([
            "run_command",
            "run_web_search",
            "run_osti_search",
            "run_arxiv_search",
        ])


def make_git_agent(
    llm: BaseChatModel,
    language: str | None = None,
    language_tools: list[BaseTool] | None = None,
    language_prompt: str | None = None,
    safe_codes: list[str] | None = None,
    **kwargs,
) -> GitAgent:
    """Create a GitAgent, optionally with language-specific tools and prompts.

    Args:
        llm: The language model to use.
        language: Optional language name for registry lookup. If provided and
            found in LANGUAGE_REGISTRY, its tools/prompt/safe_codes are used
            as defaults (overridable by explicit parameters). Unknown languages
            are logged and ignored, defaulting to git-only agent.
        language_tools: Explicit language tools to add. Overrides registry.
        language_prompt: Explicit language prompt. Overrides registry.
        safe_codes: Explicit safe code list. Overrides registry.
        **kwargs: Passed to GitAgent constructor.

    Returns:
        A GitAgent configured with git tools and optionally language-specific
        extensions. Works with any file type without requiring explicit
        language registration.
    """
    # Start with explicit parameters (highest priority)
    tools = language_tools
    prompt = language_prompt
    codes = safe_codes

    # Fill in from registry if language is provided and found
    if (
        language
        and language not in (tools or [])
        and language in LANGUAGE_REGISTRY
    ):
        config = LANGUAGE_REGISTRY[language]
        if tools is None:
            tools = config.get("tools")
        if prompt is None:
            prompt = config.get("prompt")
        if codes is None:
            codes = config.get("safe_codes")
    elif language and language not in LANGUAGE_REGISTRY:
        LOGGER.debug(
            "Language %r not in registry; using git-only agent. Available: %s",
            language,
            sorted(LANGUAGE_REGISTRY),
        )

    return GitAgent(
        llm=llm,
        language_tools=tools,
        language_prompt=prompt,
        safe_codes=codes or [],
        **kwargs,
    )
