import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

import yaml
from filelock import FileLock
from jsonargparse import Namespace
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from ursa.runtime.config import RuntimeConfig
from ursa.sandbox import network_access_enabled
from ursa.security import enforce_group_base_url_policy
from ursa.util.crossplatform import system_config_path, user_config_paths
from ursa.util.fileio import atomic_write_text
from ursa.util.http import (
    build_httpx_async_client,
    build_httpx_client,
    httpx_verify_value,
)
from ursa.util.model_context import DEFAULT_SUMMARIZATION_THRESHOLD
from ursa.util.secrets import SecretReference

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel
    from langchain.embeddings import Embeddings


logger = logging.getLogger(__name__)

LoggingLevel = Literal[
    "debug", "info", "notice", "warning", "error", "critical"
]

_CONFIG_VALUE_ADAPTER = TypeAdapter(Any)
_YAML_SUFFIXES = {".yaml", ".yml"}


def _config_fallback(value: Any) -> Any:
    return vars(value) if hasattr(value, "__dict__") else str(value)


def config_file_value(value: Any, *, include_defaults: bool = False) -> Any:
    """Use Pydantic's serializers at JSON/YAML configuration boundaries."""
    return _CONFIG_VALUE_ADAPTER.dump_python(
        value,
        mode="json",
        exclude_none=not include_defaults,
        context={"include_defaults": include_defaults},
        fallback=_config_fallback,
    )


def _strip_blank_optional_strings(value: Any) -> str | Any | None:
    """Normalize blank strings to ``None`` after stripping whitespace.
    Non-string values are returned unchanged.
    """
    if not isinstance(value, str):
        return value
    value = value.strip()
    return value or None


APIKey = SecretReference | SecretStr
StrippedOptionalString = Annotated[
    str | None, AfterValidator(_strip_blank_optional_strings)
]


def _editable_values(model: BaseModel, *required: str) -> dict[str, Any]:
    values = model.model_dump(mode="json", exclude_unset=True)
    for name in required:
        values.setdefault(name, getattr(model, name))
    return values


def _migrate_api_key_env(data: Any) -> Any:
    """Translate deprecated config-file ``api_key_env`` values."""
    if not isinstance(data, dict) or "api_key_env" not in data:
        return data
    from warnings import warn

    migrated = dict(data)
    env_name = _strip_blank_optional_strings(migrated.pop("api_key_env"))
    if env_name is not None:
        warn(
            "api_key_env is deprecated in config files; "
            "use api_key: {env: VAR_NAME} instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        migrated.setdefault("api_key", {"env": env_name})
    return migrated


class InferenceProviderConfig(BaseModel):
    """Reusable provider-level inference settings for model configs."""

    model_config = ConfigDict(extra="allow")

    base_url: StrippedOptionalString = None
    """Base URL for model API access"""

    api_key: APIKey | None = None

    ssl_verify: bool = True

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_api_key_env(cls, data):
        return _migrate_api_key_env(data)

    def resolve(self, name: str) -> Self:
        """Resolve settings whose defaults depend on the provider name."""
        if (
            isinstance(self.api_key, SecretReference)
            and self.api_key.keyring is True
        ):
            return self.model_copy(
                update={"api_key": self.api_key.bind_keyring_name(name)}
            )
        return self.model_copy()

    def model_merge(self, other: Self | dict[str, Any]) -> Self:
        """Merge explicit settings from a higher-priority provider."""
        candidate = (
            other
            if isinstance(other, InferenceProviderConfig)
            else type(self).model_validate(other)
        )
        override = _sparse_model_values(candidate)
        merged = _merge_config_values(_sparse_model_values(self), override)
        return type(self).model_validate(merged)


class ModelConfig(BaseModel):
    """Configuration manager for LangChain's `init_*` factories."""

    model_config = ConfigDict(extra="allow")
    _inference_provider_resolved: bool = PrivateAttr(default=False)

    model: str
    """Model name."""

    model_provider: StrippedOptionalString = None
    """LangChain model provider."""

    base_url: StrippedOptionalString = None
    """Base URL for model API access"""

    api_key: APIKey | None = None

    inference_provider: StrippedOptionalString = None
    """Optional named inference provider to inherit shared settings from."""

    ssl_verify: bool = True
    """Flag for verifying SSL certs. during API access."""

    def model_merge(self, other: Self | dict[str, Any]) -> Self:
        """Merge explicit values from a higher-priority model config."""
        if isinstance(other, ModelConfig):
            candidate = other
            updates = candidate.model_dump(mode="python", exclude_unset=True)
            candidate_fields = candidate.model_fields_set
        else:
            updates = deepcopy(other)
            if (
                updates.get("base_url") is not None
                and updates.get("inference_provider") is not None
            ):
                updates["inference_provider"] = None

            candidate_input = {
                "model": self.model,
                **updates,
            }
            context_fields = set(candidate_input) - set(updates)
            try:
                candidate = type(self).model_validate(candidate_input)
            except ValidationError:
                for field_name in ("model_provider", "inference_provider"):
                    current = getattr(self, field_name)
                    if field_name not in updates and current is not None:
                        candidate_input[field_name] = current
                        context_fields.add(field_name)
                candidate = type(self).model_validate(candidate_input)

            updates = candidate.model_dump(mode="python", exclude_unset=True)
            for field_name in context_fields:
                updates.pop(field_name, None)
            candidate_fields = candidate.model_fields_set - context_fields

        superseded_field = None
        if updates.get("base_url") is not None:
            updates["inference_provider"] = None
            superseded_field = "inference_provider"
        elif updates.get("inference_provider") is not None:
            updates["base_url"] = None
            superseded_field = "base_url"

        merged = type(self).model_validate({
            **self.model_dump(mode="python"),
            **updates,
        })
        # Validating the complete merged mapping marks every default as explicit.
        # Preserve only fields supplied by either layer so provider defaults can
        # still fill values that merely appeared in the model dump.
        fields_set = self.model_fields_set | candidate_fields
        # Switching endpoint styles clears the lower-priority alternative
        # without turning that internal null into an explicit model override.
        if superseded_field is not None:
            fields_set.discard(superseded_field)
        merged.__pydantic_fields_set__ = fields_set

        return merged

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data):
        data = _migrate_api_key_env(data)
        if not isinstance(data, dict):
            return data

        data = dict(data)
        if (
            data.get("base_url") is not None
            and data.get("inference_provider") is not None
        ):
            raise ValueError(
                "base_url and inference_provider cannot both be configured"
            )
        return data

    def _parse_model_and_provider(
        self, known_providers: dict[str, tuple]
    ) -> Self:
        """Infer known provider prefixes unless a provider is explicitly set.

        Strip a prefix matching the selected provider; retain unknown prefixes
        in the model name. Unlike LangChain, preserve provider spelling.
        """
        model = self.model
        model_provider = self.model_provider
        model_provider_is_explicit = "model_provider" in self.model_fields_set
        inferred_model_provider = False
        prefix, separator, name = model.partition(":")

        if (
            not model_provider_is_explicit
            and separator
            and prefix in known_providers
        ):
            model_provider, model = prefix, name
            inferred_model_provider = True
        elif model_provider and separator and prefix == model_provider:
            model = name

        if not model_provider and not self.inference_provider:
            # Enhanced error message with suggestions
            supported_list = ", ".join(sorted(known_providers))
            msg = (
                f"Unable to infer model provider for {model=}. "
                f"Please specify 'model_provider' directly.\n\n"
                f"Supported providers: {supported_list}\n\n"
                f"For help with specific providers, see: "
                f"https://docs.langchain.com/oss/python/integrations/providers"
            )
            raise ValueError(msg)

        # Update with parsed entries
        self.model = model
        self.model_provider = model_provider
        if not model_provider_is_explicit and not inferred_model_provider:
            self.__pydantic_fields_set__.discard("model_provider")
        return self

    @property
    def api_key_env(self) -> str | None:
        """Compatibility view of an environment-backed API key reference."""
        if isinstance(self.api_key, SecretReference):
            return self.api_key.env
        return None

    def resolve_inference_provider(
        self, providers: dict[str, InferenceProviderConfig]
    ) -> Self:
        """Return a copy with provider defaults merged under model-specific overrides."""
        # Editors use an empty model while drafting a selection.
        if not self.model or self.model != self.model.strip():
            raise ValueError(
                "Model name must be nonempty and have no surrounding whitespace"
            )
        if self.inference_provider is None:
            return self

        provider_name = self.inference_provider
        provider_config = providers.get(provider_name)
        if provider_config is None:
            raise ValueError(f"Unknown inference_provider '{provider_name}'")
        assert isinstance(provider_config, InferenceProviderConfig)
        provider_config = provider_config.resolve(provider_name)

        provider_values = {
            name: deepcopy(getattr(provider_config, name))
            for name in provider_config.model_fields_set
        }
        provider_values.update(deepcopy(provider_config.model_extra or {}))
        model_values = _sparse_model_values(self)

        values = {
            **provider_values,
            **model_values,
        }
        # This is a trusted transition from configured input to a concrete
        # runtime model. A resolved model intentionally retains the provider
        # name while also containing the provider-derived base URL.
        resolved = self.model_copy(update=values)
        resolved.__pydantic_fields_set__ = self.model_fields_set.copy()
        resolved._inference_provider_resolved = True
        return resolved

    @staticmethod
    def _merge_provider_kwargs(
        kwargs: dict[str, Any], key: str, extra: dict[str, Any]
    ) -> None:
        current = kwargs.get(key)
        if current is None:
            kwargs[key] = extra
            return
        if isinstance(current, dict):
            kwargs[key] = {**extra, **current}

    @property
    def kwargs(self) -> dict:
        """Return a dict suitable for init_chat_model/init_embedding_model
        Removes parameters set to `None`
        """
        if (
            self.inference_provider is not None
            and not self._inference_provider_resolved
        ):
            raise ValueError(
                f"Model config references unresolved inference provider "
                f"'{self.inference_provider}'"
            )
        kwargs = {k: v for k, v in self.model_dump().items() if v is not None}
        kwargs.pop("inference_provider", None)
        ssl_verify = kwargs.pop("ssl_verify", True)
        model_provider = self.model_provider
        if model_provider in {"openai", "azure_openai"}:
            kwargs["http_client"] = build_httpx_client(verify=ssl_verify)
            kwargs["http_async_client"] = build_httpx_async_client(
                verify=ssl_verify
            )
        elif model_provider == "ollama":
            self._merge_provider_kwargs(
                kwargs,
                "client_kwargs",
                {"verify": httpx_verify_value(verify=ssl_verify)},
            )
        if (api_key := self.api_key) is not None:
            value = api_key.get_secret_value()
            if value is None:
                kwargs.pop("api_key", None)
            else:
                kwargs["api_key"] = value
        return kwargs

    @staticmethod
    def _get_model_base_url(model) -> str | None:
        for attr in ["base_url", "api_base", "openai_api_base"]:
            if base_url := getattr(model, attr, None):
                return base_url
        logger.warning(
            f"Missing base_url for {model} ({model.__class__.__name__})"
        )

    def check_instantiated_model(self, model):
        """Validates that `model` matches the configuration of `self`"""
        if (
            self.base_url is not None
            and (model_url := self._get_model_base_url(model)) is not None
            and self.base_url != model_url
        ):
            logger.error(
                f"Model base url ({model_url}) and config ({self.base_url}) do not match"
            )

    def pretty_repr(self, short: bool = False) -> str:
        if short:
            return f"{self.model} ({self.inference_provider or self.base_url})"
        return f"{self.model} ({self.endpoint_repr()})"

    def endpoint_repr(self):
        if self.inference_provider is None:
            return self.base_url
        return f"{self.inference_provider} - {self.base_url}"

    def editable_values(self) -> dict[str, Any]:
        return _editable_values(self, "model")


class ChatModelConfig(ModelConfig):
    """Configuration for instantiating a chat model"""

    model: str = "gpt-5.4"
    model_provider: str | None = "openai"

    max_completion_tokens: int | None = None
    """Maximum tokens for LLM to output"""

    @property
    def kwargs(self) -> dict:
        kwargs = super().kwargs
        if self.max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_completion_tokens
        match self.model_provider:
            case "openai" | "azure_openai":
                kwargs.setdefault("use_responses_api", True)
            case "anthropic":
                # ChatAnthropic names this limit max_tokens. Under the OpenAI
                # name, it would reach the Anthropic API as an unknown field.
                if "max_completion_tokens" in kwargs:
                    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        return kwargs

    def init_chat_model(self) -> "BaseChatModel":
        from langchain.chat_models import init_chat_model

        from ursa.util.model_metadata import load_model_context
        from ursa.util.openai_compat import with_responses_fallback

        llm = with_responses_fallback(init_chat_model(**self.kwargs))
        self.check_instantiated_model(llm)
        load_model_context(
            llm, explicit_profile="profile" in (self.model_extra or {})
        )
        return llm

    @model_validator(mode="after")
    def parse_model_and_provider(self):
        if ":" not in self.model and (
            self.model_provider or self.inference_provider
        ):
            return self._parse_model_and_provider({})
        from langchain.chat_models.base import _BUILTIN_PROVIDERS

        return self._parse_model_and_provider(_BUILTIN_PROVIDERS)


class EmbModelConfig(ModelConfig):
    """Configuration for instantiating an embeddings model"""

    @property
    def kwargs(self) -> dict:
        """Return keyword arguments accepted by ``init_embeddings``."""
        kwargs = super().kwargs
        kwargs["provider"] = kwargs.pop("model_provider", None)
        return kwargs

    def init_embedding(self) -> "Embeddings":
        from langchain.embeddings import init_embeddings

        emb = init_embeddings(**self.kwargs)
        self.check_instantiated_model(emb)
        return emb

    @model_validator(mode="after")
    def parse_model_and_provider(self):
        if ":" not in self.model and (
            self.model_provider or self.inference_provider
        ):
            return self._parse_model_and_provider({})
        from langchain.embeddings.base import _BUILTIN_PROVIDERS

        return self._parse_model_and_provider(_BUILTIN_PROVIDERS)


class SubagentsConfig(BaseModel):
    """Limits and optional model overrides for dynamic subagents."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    max_agents: int | None = Field(default=32, ge=0)
    """Maximum total subagents; zero disables and null is unlimited."""

    max_depth: int | None = Field(default=3, ge=0)
    """Maximum depth below the root; zero disables and null is unlimited."""

    llm_model: ChatModelConfig | None = None
    """Subagent chat model; null inherits the root chat model."""

    embedding_model: EmbModelConfig | None = None
    """Subagent embedding model; null inherits the root embedding model."""

    @field_validator("max_agents", "max_depth", mode="before")
    @classmethod
    def _reject_boolean_limits(cls, value):
        if isinstance(value, bool):
            raise ValueError("subagent limits must be non-negative integers")
        return value

    def model_merge(self, other: Self | dict[str, Any]) -> Self:
        """Merge a sparse higher-priority subagent configuration."""
        if isinstance(other, SubagentsConfig):
            updates = {
                name: deepcopy(getattr(other, name))
                for name in other.model_fields_set
            }
            fields_set = self.model_fields_set | other.model_fields_set
        else:
            updates = deepcopy(other)
            fields_set = self.model_fields_set | set(updates)

        merged = {
            name: deepcopy(getattr(self, name))
            for name in type(self).model_fields
        }
        for name, value in updates.items():
            merged[name] = _merge_config_values(merged.get(name), value)
        result = type(self).model_validate(merged)
        result.__pydantic_fields_set__ = fields_set
        return result


def _sparse_model_values(model: BaseModel) -> dict[str, Any]:
    """Return explicitly set model values without serializing nested models."""
    values = {
        name: deepcopy(getattr(model, name))
        for name in model.model_fields_set
        if name in type(model).model_fields
    }
    values.update(deepcopy(model.model_extra or {}))
    return values


def _merge_config_values(
    base: Any,
    override: Any,
) -> Any:
    """Recursively merge ordinary values and honor nested model mergers."""
    model_merge = getattr(base, "model_merge", None)
    if callable(model_merge) and isinstance(override, (dict, type(base))):
        return model_merge(override)
    if isinstance(base, dict) and isinstance(override, dict):
        merged = deepcopy(base)
        for key, value in override.items():
            merged[key] = _merge_config_values(merged.get(key), value)
        return merged
    return deepcopy(override)


class UrsaConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    _temp_workspace: TemporaryDirectory | None = PrivateAttr(default=None)

    workspace: Path = Field(
        default_factory=lambda: Path("."),
    )
    """Directory to store URSA's output."""

    agent_name: str | None = None
    """Name of the agent for persistence."""

    group: str | None = "default"
    """Security group for the agent to control information flow"""

    thread_id: str | None = None
    """ Thread ID for persistence """

    use_web: bool = False
    """Enable web-search tools for ChatAgent and ExecutionAgent."""

    tokens_before_summarize: int = Field(
        default=DEFAULT_SUMMARIZATION_THRESHOLD, gt=0
    )
    """Fallback summarization threshold when the model context is unknown."""

    inference_providers: dict[str, InferenceProviderConfig] = Field(
        default_factory=lambda: {
            "openai": InferenceProviderConfig(
                base_url="https://api.openai.com/v1",
                api_key=SecretReference(env="OPENAI_API_KEY"),
            )
        }
    )
    """Named reusable inference provider configurations."""

    llm_model: ChatModelConfig = Field(
        default_factory=lambda: ChatModelConfig(inference_provider="openai")
    )
    """Default LLM"""

    emb_model: EmbModelConfig | None = None
    """Default Embedding model"""

    subagents: SubagentsConfig = Field(default_factory=SubagentsConfig)
    """Dynamic subagent limits and optional model overrides."""

    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    """Agent execution backend, worker limits and optional cluster launcher."""

    rag_tools: list[str] = Field(default_factory=list)
    """Persisted RAG agent names to bind as tools."""

    agent_config: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """ Configuration options for URSA Agents """

    # File settings are validated by the MCP SDK when first used. Python
    # callers can also supply SDK parameter objects directly.
    mcp_servers: dict[str, dict[str, Any] | BaseModel] = Field(
        default_factory=dict
    )
    """MCP Servers to connect to Ursa."""

    @field_validator("inference_providers", mode="before")
    @classmethod
    def _include_default_inference_provider(cls, value):
        """Keep the provider used by the default LLM in every catalog."""
        providers = dict(value or {})
        providers.setdefault(
            "openai",
            {
                "base_url": "https://api.openai.com/v1",
                "api_key": {"env": "OPENAI_API_KEY"},
            },
        )
        return providers

    @field_validator("tokens_before_summarize", mode="before")
    @classmethod
    def _validate_summary_threshold(cls, value):
        if isinstance(value, bool):
            raise ValueError(
                "tokens_before_summarize must be a positive integer"
            )
        return value

    @field_validator("rag_tools", mode="before")
    @classmethod
    def _normalize_rag_tools(cls, value):
        from ursa.rag.persistence import normalize_rag_tool_names

        return normalize_rag_tool_names(value)

    @field_validator("agent_config", mode="before")
    @classmethod
    def _normalize_agent_config(cls, value):
        if value is None:
            logger.warning(
                "Setting agent_config to null is deprecated; treating it as an empty mapping"
            )
            return {}
        return value

    @model_validator(mode="after")
    def _check_inference_providers(self):
        """Ensure every model references a defined, validated provider."""
        models = (
            ("llm_model", self.llm_model),
            ("emb_model", self.emb_model),
            ("subagents.llm_model", self.subagents.llm_model),
            (
                "subagents.embedding_model",
                self.subagents.embedding_model,
            ),
        )
        for field_name, model in models:
            if model is None or model.inference_provider is None:
                continue
            if model.inference_provider not in self.inference_providers:
                raise ValueError(
                    f"{field_name} references unknown inference_provider "
                    f"'{model.inference_provider}'"
                )
        return self

    @classmethod
    def from_file(cls, path: Path):
        return cls.model_validate(load_config_file(path))

    @classmethod
    def user_config(cls, resolve: bool = True) -> Self:
        """Load and merge the default system and user config layers."""
        config = cls().model_merge(*config_layers(Namespace()))
        return config.resolve() if resolve else config

    def resolve(self) -> Self:
        """Return this config after applying canonical resolution."""
        return resolve_ursa_config(self)

    def editable_values(self) -> dict[str, Any]:
        _reject_literal_secrets(self)
        return _editable_values(self)

    def model_merge(self, *others: dict[str, Any]) -> Self:
        """Merge higher-priority config layers and validate the result once."""
        fields_set = set(self.model_fields_set)
        merged = {
            name: deepcopy(getattr(self, name))
            for name in type(self).model_fields
        }
        for other in others:
            if not isinstance(other, dict):
                raise TypeError(
                    "UrsaConfig.model_merge() accepts raw configuration "
                    "mappings, not validated UrsaConfig instances"
                )
            updates = deepcopy(other)
            fields_set.update(updates)
            for key, value in updates.items():
                field_info = type(self).model_fields.get(key)
                if key == "mcp_servers" and isinstance(value, dict):
                    value = merged[key] | value
                else:
                    value = _merge_config_values(merged.get(key), value)
                if field_info is not None:
                    try:
                        value = TypeAdapter(
                            field_info.annotation
                        ).validate_python(value)
                    except ValidationError:
                        # A later layer may complete a partial value.
                        pass
                merged[key] = value
        result = type(self).model_validate(merged)
        result.__pydantic_fields_set__ = fields_set
        if (
            self._temp_workspace is not None
            and self.workspace == result.workspace
        ):
            result._temp_workspace = self._temp_workspace
        return result

    @field_serializer("workspace")
    def serialize_workspace(self, workspace: Path, _info):
        return workspace.as_posix()

    @field_serializer("mcp_servers")
    def serialize_mcp_servers(self, mcp_servers, _info):
        return {
            server: mcp_server_values(config)
            for server, config in mcp_servers.items()
        }


def mcp_server_values(config: dict[str, Any] | BaseModel) -> dict[str, Any]:
    """Return file settings, preserving effective defaults of SDK objects."""
    if isinstance(config, BaseModel):
        from ursa.util.mcp import serialize_server_parameters

        return serialize_server_parameters(config, exclude_none=False)
    return config


def load_config_file(path: Path, *, interpolate: bool = True) -> dict[str, Any]:
    """Load config-file data, optionally expanding environment placeholders."""
    is_yaml = path.suffix.lower() in _YAML_SUFFIXES
    loader = yaml.safe_load if is_yaml else json.loads
    data = loader(path.read_text())

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration file '{path}' must contain a mapping at its root"
        )
    return deep_interp_env(data) if interpolate else data


def _reject_literal_secrets(value: Any) -> None:
    if isinstance(value, SecretStr):
        raise ValueError(
            "Literal secrets cannot be saved; use an environment or keyring "
            "secret reference"
        )
    if isinstance(value, BaseModel):
        value = (*vars(value).values(), value.model_extra)
    elif not isinstance(value, (dict, list, tuple)):
        return
    for item in value.values() if isinstance(value, dict) else value:
        _reject_literal_secrets(item)


def save_config_file(path: Path, config: UrsaConfig) -> Path:
    """Atomically write an editable configuration with private permissions."""
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(f"{path.suffix}.lock"), mode=0o600):
        values = config.editable_values()
        text = (
            yaml.safe_dump(values, sort_keys=False, allow_unicode=True)
            if path.suffix.lower() in _YAML_SUFFIXES
            else f"{json.dumps(values, indent=2)}\n"
        )
        atomic_write_text(path, text)
    return path


def config_path_from_namespace(cfg: Namespace) -> Path | None:
    """Return a root or subcommand-local explicit config path."""
    config_path = (
        cfg.get("config")
        if isinstance(cfg, dict)
        else getattr(cfg, "config", None)
    )
    subcommand = cfg.get("subcommand", None)
    if subcommand is not None:
        cmd_cfg = cfg.get(subcommand, None)
        cmd_config_path = (
            getattr(cmd_cfg, "config", None) if cmd_cfg is not None else None
        )
        config_path = cmd_config_path or config_path
    return config_path


def system_config_paths() -> list[Path]:
    """Return system config paths from lowest to highest precedence."""
    return [system_config_path()]


def xdg_config_search_paths() -> list[Path]:
    """Return all implicit config locations in merge order."""
    return [*system_config_paths(), *user_config_paths()]


def config_search_paths(cfg: Namespace, level: str = "final") -> list[Path]:
    """Return isolated or cumulative config paths for a precedence level."""
    cumulative = level.endswith("+")
    level = level.removesuffix("+")
    if level not in {"system", "user", "file", "final"}:
        raise ValueError(f"Unknown config level '{level}'")
    explicit_path = config_path_from_namespace(cfg)

    def existing(paths: list[Path]) -> list[Path]:
        return [
            path.expanduser()
            for path in paths
            if path.expanduser() != explicit_path
            and path.expanduser().is_file()
        ]

    system_paths = existing(system_config_paths())
    user_paths = existing(user_config_paths())

    file_paths = [explicit_path] if explicit_path is not None else []

    paths_by_level = {
        "system": system_paths,
        "user": user_paths,
        "file": file_paths,
    }
    if level == "final":
        return [*system_paths, *user_paths, *file_paths]
    if not cumulative:
        return paths_by_level[level]

    ordered_levels = ("system", "user", "file")
    level_index = ordered_levels.index(level)
    return [
        path
        for name in ordered_levels[: level_index + 1]
        for path in paths_by_level[name]
    ]


def _ursa_config_values(
    value: Namespace | dict[str, Any],
) -> dict[str, Any]:
    values = value.as_dict() if isinstance(value, Namespace) else value
    return {
        key: item
        for key, item in values.items()
        if key in UrsaConfig.model_fields
    }


def config_layers(
    cfg: Namespace,
    level: str = "final",
    env_overrides: Namespace | dict[str, Any] | None = None,
    cli_overrides: Namespace | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return raw configuration layers in increasing precedence order."""
    paths = config_search_paths(cfg, level)
    cli_config_path = (
        config_path_from_namespace(cli_overrides)
        if cli_overrides is not None
        else None
    )
    final = level.removesuffix("+") == "final"

    if final and cli_config_path is not None:
        file_paths = [path for path in paths if path != cli_config_path]
    else:
        file_paths = paths
    layers = [load_config_file(path) for path in file_paths]

    if not final:
        return layers

    layers.append(_ursa_config_values(env_overrides or {}))
    if cli_config_path is not None and cli_config_path in paths:
        layers.append(load_config_file(cli_config_path))
    if cli_overrides is not None:
        layers.append(_ursa_config_values(cli_overrides))
    return layers


def merge_ursa_config(
    cfg: Namespace,
    level: str = "final",
    env_overrides: Namespace | dict[str, Any] | None = None,
    cli_overrides: Namespace | dict[str, Any] | None = None,
) -> UrsaConfig:
    """Merge sparse configuration sources, then validate the result once."""
    return UrsaConfig().model_merge(
        *config_layers(cfg, level, env_overrides, cli_overrides)
    )


@dataclass
class MCPServerConfig:
    """MCP Server Options"""

    transport: Literal["stdio", "streamable-http"] = "stdio"
    host: str = "localhost"
    """Host to bind for network transports (ignored for stdio)"""
    port: int = 8000
    """Port to bind for network transports (ignored for stdio)"""
    log_level: LoggingLevel = "info"


def dict_diff(
    reference: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    """Return the subset of candidate entries that differ from the reference."""
    missing = object()
    diff: dict[str, Any] = {}
    for key, value in candidate.items():
        ref_value = reference.get(key, missing)
        if isinstance(value, dict) and isinstance(ref_value, dict):
            nested = dict_diff(ref_value, value)
            if nested:
                diff[key] = nested
        elif ref_value is missing or value != ref_value:
            diff[key] = value
    return diff


def deep_merge_dicts(
    base: dict[str, Any], updates: dict[str, Any]
) -> dict[str, Any]:
    """Recursively merge updates into base without mutating inputs."""
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)  # type: ignore[index]
        else:
            merged[key] = value
    return merged


ENV_SUB_REGEX = re.compile(r"\${(?P<env>\w+)(?::(?P<default>.+))?}")


def deep_interp_env(x: dict[str, Any] | str | Any):
    """Interpolate all environment variables in stored keys"""
    if isinstance(x, dict):
        return {k: deep_interp_env(v) for k, v in x.items()}
    return interpolate_env(x) if isinstance(x, str) else x


def resolve_ursa_config(config: UrsaConfig) -> UrsaConfig:
    """Resolve and group-policy-check config after validation and merging."""
    # Copy public fields independently while retaining the same private
    # TemporaryDirectory owner. Deep-copying the owner duplicates its cleanup
    # finalizer and can remove the workspace while a resolved config still uses
    # it. Copying the nested model objects also preserves their fields-set state,
    # which provider resolution uses to distinguish defaults from overrides.
    resolved = config.model_copy(
        update={
            name: deepcopy(getattr(config, name))
            for name in type(config).model_fields
        }
    )
    resolved._temp_workspace = config._temp_workspace

    resolved.inference_providers = {
        name: provider.resolve(name)
        for name, provider in resolved.inference_providers.items()
    }

    models = (
        (resolved, "llm_model"),
        (resolved, "emb_model"),
        (resolved.subagents, "llm_model"),
        (resolved.subagents, "embedding_model"),
    )
    for owner, field_name in models:
        model = getattr(owner, field_name)
        if model is None:
            continue
        model = model.resolve_inference_provider(resolved.inference_providers)
        if (
            isinstance(model.api_key, SecretReference)
            and model.api_key.keyring is True
        ):
            keyring_name = model.inference_provider or model.model_provider
            if keyring_name is None:
                raise ValueError(
                    f"{field_name}.api_key uses keyring=true but the model "
                    "does not identify an inference or model provider"
                )
            model = model.model_copy(
                update={
                    "api_key": model.api_key.bind_keyring_name(keyring_name)
                }
            )
        enforce_group_base_url_policy(model.base_url, resolved.group)
        setattr(owner, field_name, model)

    for server_name, server in tuple(resolved.mcp_servers.items()):
        headers = (
            server.get("headers")
            if isinstance(server, dict)
            else getattr(server, "headers", None)
        )
        if not headers:
            continue
        resolved_headers = {}
        for name, value in headers.items():
            reference = (
                SecretReference.maybe_validate(value)
                if isinstance(value, dict)
                else value
            )
            resolved_headers[name] = (
                reference.bind_keyring_name(server_name)
                if isinstance(reference, SecretReference)
                and reference.keyring is True
                else reference
            )
        if resolved_headers != headers:
            if isinstance(server, dict):
                resolved.mcp_servers[server_name] = {
                    **server,
                    "headers": resolved_headers,
                }
            else:
                resolved.mcp_servers[server_name] = server.model_copy(
                    update={"headers": resolved_headers}
                )

    if str(resolved.workspace) == "tmp":
        if resolved._temp_workspace is not None:
            resolved.workspace = Path(resolved._temp_workspace.name)
        elif not resolved.workspace.exists():
            resolved._temp_workspace = TemporaryDirectory(prefix="ursa")
            resolved.workspace = Path(resolved._temp_workspace.name)

    if not network_access_enabled():
        resolved.use_web = False
        for agent_config in resolved.agent_config.values():
            if "use_web" in agent_config:
                agent_config["use_web"] = False

    if resolved.use_web:
        for agent_name in ["chat", "execute", "deep_review", "prompt"]:
            resolved.agent_config.setdefault(agent_name, {}).setdefault(
                "use_web", True
            )

    return resolved


def interpolate_env(value: str) -> str:
    """
    Interpolate environment variables in a string

    Supported patterns:
        ${VAR}
            Replaced with the value of VAR if set, otherwise an empty string.

        ${VAR:DEFAULT}
            Replaced with the value of VAR if set; otherwise replaced with
            DEFAULT.

    Args:
        value: The input string containing zero or more environment
            variable expressions.

    Returns:
        The input string with all supported environment variable
        expressions expanded.
    """

    def interpolate_env(m: re.Match[str]) -> str:
        groups = m.groupdict("")
        return environ.get(groups["env"], default=groups["default"])

    return ENV_SUB_REGEX.sub(interpolate_env, value)
