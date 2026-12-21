"""Provider, credential, and MCP entry widgets for guided setup."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
from collections.abc import Callable, Mapping
from contextlib import redirect_stderr, suppress
from threading import Lock
from typing import Any, NamedTuple, cast

import yaml
from pydantic import SecretStr, ValidationError
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.timer import Timer
from textual.widgets import (
    Button,
    Checkbox,
    ContentSwitcher,
    Input,
    Select,
    Static,
    Tab,
    Tabs,
    TextArea,
)

from ursa.cli.config import InferenceProviderConfig, deep_interp_env
from ursa.cli.setup.config import (
    SetupError,
    reject_literal_secrets,
    validate_setup_name,
    validate_setup_url,
)
from ursa.cli.tui.widgets import AdvancedYamlEditor, FuzzySelect, HelpLabel
from ursa.util import get_keyring
from ursa.util.mcp import (
    ServerParameters,
    parse_server_parameters,
    transport,
)
from ursa.util.mcp import (
    serialize_server_parameters as dump_mcp,
)
from ursa.util.secrets import KEYRING_SERVICE, SecretReference

CUSTOM_PROVIDER_URL = "__ursa_custom_provider_url__"
PROVIDER_DEFAULT_URL = "__ursa_provider_default_url__"
MCP_TOKEN_NONE = "__ursa_mcp_token_none__"
API_KEY_ENV = "__ursa_api_key_env__"

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KEYRING_LOCK = Lock()

PROVIDER_DEFAULT_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "litellm": "http://localhost:4000",
    "ollama": "http://localhost:11434",
}

ENTRY_HELP = {
    "provider-name": "The unique name used in URSA configuration.",
    "provider-url": "Choose a known endpoint or Other for a custom URL.",
    "mcp-name": "The unique name used in URSA configuration.",
    "mcp-transport": "How URSA connects to this MCP server.",
    "mcp-url": "The complete remote MCP URL.",
    "mcp-command": "The executable that starts a local MCP server.",
    "mcp-args": "Arguments passed to the local MCP executable.",
}
_NAME_LABEL = {"provider": "Provider name", "mcp": "MCP server name"}


def _quiet(callback: Callable[..., Any], *args: Any) -> Any:
    with (
        _KEYRING_LOCK,
        open(os.devnull, "w", encoding="utf-8") as stderr,
        redirect_stderr(stderr),
        suppress(Exception),
    ):
        return callback(*args)
    return None


def _auth(config: ServerParameters) -> tuple[str, SecretReference | None]:
    headers = getattr(config, "headers", None) or {}
    for header, value in headers.items():
        if isinstance(value, SecretReference):
            return str(header), value
    return "Authorization", None


def _yaml_mapping(text: str) -> dict[str, Any]:
    try:
        values = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SetupError(f"Advanced YAML is invalid: {exc}") from None
    values = {} if values is None else values
    if not isinstance(values, dict):
        raise SetupError("Advanced YAML must be a mapping.")
    return values


PROVIDER_URL_OPTIONS = [
    ("Provider default", PROVIDER_DEFAULT_URL),
    *((f"{name} ({url})", url) for name, url in PROVIDER_DEFAULT_URLS.items()),
    ("Other", CUSTOM_PROVIDER_URL),
]


def _provider_url_choice(base: str | None, *, new: bool = False) -> str:
    if base and base in PROVIDER_DEFAULT_URLS.values():
        return base
    return CUSTOM_PROVIDER_URL if base or new else PROVIDER_DEFAULT_URL


def _set_optional(values: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        values.pop(key, None)
    else:
        values[key] = value


class CredentialValue(NamedTuple):
    """A credential reference plus an optional unsaved keyring value."""

    reference: SecretReference | None = None
    pending: str | None = None
    username: str | None = None


EntryValues = tuple[dict[str, Any], CredentialValue]


class ApiKeyEntry(Vertical):
    def __init__(
        self,
        prefix: str,
        subject: str,
        *,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(id=f"{prefix}-api-key", classes="api-key-entry")
        self.prefix, self.subject, self.entry_name = prefix, subject, ""
        self._on_change = on_change
        self._key_help = f"Used to authenticate with the {subject}."
        self.known: list[str] = []
        self.loaded: str | None = None
        self.generation = 0
        self._default_source = False

    def _options(self, name: str, source: object) -> list[tuple[str, str]]:
        names = [*self.known, name]
        if isinstance(source, str) and source not in (
            MCP_TOKEN_NONE,
            API_KEY_ENV,
        ):
            names.append(source)
        return [("None", MCP_TOKEN_NONE), ("ENV", API_KEY_ENV)] + [
            (item, item) for item in dict.fromkeys(names) if item
        ]

    def compose(self) -> ComposeResult:
        yield Horizontal(
            HelpLabel(
                "Keyring",
                "Choose a keyring entry, ENV, or None.",
                id=f"{self.prefix}-source-label",
                classes="credential-source-label",
            ),
            Horizontal(
                HelpLabel(
                    "API Key",
                    self._key_help,
                    id=f"{self.prefix}-value-label",
                    classes="credential-value-label",
                ),
                HelpLabel(
                    "ENV Contents",
                    "Read-only: environment variable contents cannot be edited here. "
                    "Set or change the variable before starting URSA. "
                    "Show reveals its contents when set and populated.",
                    id=f"{self.prefix}-env-label",
                    classes="credential-env-label hidden",
                ),
                classes="credential-value-labels",
            ),
            classes="credential-label-row",
        )
        yield Horizontal(
            FuzzySelect(
                [("None", MCP_TOKEN_NONE)],
                value=MCP_TOKEN_NONE,
                allow_blank=False,
                id=f"{self.prefix}-source",
                classes="credential-source",
            ),
            Horizontal(
                Input(password=True, id=f"{self.prefix}-key"),
                Input(
                    password=True,
                    disabled=True,
                    id=f"{self.prefix}-env-contents",
                    classes="credential-env-contents hidden",
                ),
                Checkbox("Show", id=f"{self.prefix}-show"),
                id=f"{self.prefix}-fields",
                classes="credential-value api-key-row",
            ),
            id=f"{self.prefix}-row",
            classes="credential-row",
        )
        yield Static(
            "Storing API keys in environment variables is not recommended.",
            classes="credential-env-note hidden",
            markup=False,
        )

    def configure(
        self,
        name: str,
        reference: SecretReference | None,
        known: list[str],
        no_key: bool = False,
    ) -> None:
        self.entry_name, self.known = name, known
        source: object = MCP_TOKEN_NONE
        if reference:
            source = reference.env and API_KEY_ENV or reference.keyring
            source = name if source in (None, True) else source
        elif not no_key and name:
            source = name
        self._default_source = not no_key and (
            reference is None or reference.keyring in (True, name)
        )
        select = self.query_one(".credential-source", Select)
        with self.prevent(Select.Changed):
            select.set_options(self._options(name, source))
            select.value = source
        initial = reference.env or "" if reference and reference.env else ""
        self._source(source, initial)

    def _source(self, source: object, initial: str = "") -> None:
        none, env = source == MCP_TOKEN_NONE, source == API_KEY_ENV
        self.set_class(env, "env")
        key = self.query_one(f"#{self.prefix}-key", Input)
        self.generation += 1
        self.loaded = None
        with self.prevent(Input.Changed):
            key.value = initial
        self.query_one(".credential-value").set_class(none, "hidden")
        self.query_one(".credential-env-label").set_class(not env, "hidden")
        self.query_one(".credential-env-note").set_class(not env, "hidden")
        contents = self.query_one(".credential-env-contents", Input)
        contents.set_class(not env, "hidden")
        with self.prevent(Input.Changed):
            contents.value = ""
        show = self.query_one(Checkbox)
        show.set_class(none, "hidden")
        show.disabled = False
        key.password = not env and not show.value
        label = self.query_one(".credential-value-label", HelpLabel)
        label.set_label("ENV Variable Name" if env else "API Key")
        label.tooltip = (
            "The name of the environment variable containing the API key."
            if env
            else self._key_help
        )
        prompt = f"Enter the API Key for the {self.subject}"
        key.placeholder = (
            f"Environment variable containing the API key for {self.subject}"
            if env
            else prompt
        )
        if env:
            self._refresh_env()
        elif not none:
            key.placeholder = "|"
            self.run_worker(
                self._load(str(source), self.generation),
                group=f"{self.prefix}-secret",
                exclusive=True,
            )

    def rename(self, name: str) -> None:
        if not name:
            return
        select = self.query_one(".credential-source", Select)
        source, old = select.value, self.entry_name
        self.entry_name = name
        selected = name if self._default_source else source
        with self.prevent(Select.Changed):
            select.set_options(self._options(name, selected))
            select.value = selected
        if self._default_source and name != old:
            self._source(selected)

    def _refresh_env(self) -> None:
        name = self.query_one(f"#{self.prefix}-key", Input).value.strip()
        value = os.environ.get(name)
        contents = self.query_one(".credential-env-contents", Input)
        show = self.query_one(Checkbox)
        show.disabled = not value
        contents.password = bool(value) and not show.value
        contents.set_class(value is None, "unset")
        with self.prevent(Input.Changed):
            contents.value = (
                "ENV Variable is UNSET"
                if value is None
                else value or "ENV Variable is EMPTY"
            )

    async def _load(self, username: str, generation: int) -> None:
        credential_store = get_keyring()
        secret = await asyncio.to_thread(
            _quiet,
            credential_store.get_password,
            KEYRING_SERVICE,
            username,
        )
        if generation != self.generation:
            return
        self.loaded = secret
        key = self.query_one(f"#{self.prefix}-key", Input)
        key.value = secret or ""
        key.placeholder = f"Enter the API Key for the {self.subject}"

    def values(self) -> CredentialValue:
        source = self.query_one(".credential-source", Select).value
        value = self.query_one(f"#{self.prefix}-key", Input).value.strip()
        if source == MCP_TOKEN_NONE:
            return CredentialValue()
        if source == API_KEY_ENV:
            if not _ENV_NAME.fullmatch(value):
                raise SetupError("Enter a valid environment variable name.")
            return CredentialValue(SecretReference(env=value))
        username = str(source)
        keyring = username if username != self.entry_name else True
        pending = value if value and value != self.loaded else None
        return CredentialValue(
            SecretReference(keyring=keyring), pending, username
        )

    @on(Select.Changed)
    def source_changed(self, event: Select.Changed) -> None:
        self._default_source = event.value == self.entry_name
        self._source(event.value)
        if self._on_change is not None:
            self._on_change()

    @on(Input.Changed)
    def key_changed(self, event: Input.Changed) -> None:
        if event.input.id == f"{self.prefix}-env-contents":
            event.stop()
            return
        if self.query_one(".credential-source", Select).value == API_KEY_ENV:
            self._refresh_env()
        if self._on_change is not None:
            self._on_change()

    @on(Checkbox.Changed)
    def show_changed(self, event: Checkbox.Changed) -> None:
        if self.query_one(".credential-source", Select).value == API_KEY_ENV:
            self._refresh_env()
        else:
            self.query_one(
                f"#{self.prefix}-key", Input
            ).password = not event.value


class EntryCandidate(NamedTuple):
    kind: str
    draft_id: str
    original_name: str | None
    name: str
    stored: InferenceProviderConfig | ServerParameters
    runtime: InferenceProviderConfig | ServerParameters
    credential: CredentialValue


class EntryDraftEditor(Vertical):
    """A named draft whose form and complete YAML stay in sync."""

    YAML_DELAY = 0.5

    class Changed(Message):
        def __init__(self, editor: EntryDraftEditor) -> None:
            super().__init__()
            self.editor = editor

    def __init__(
        self,
        kind: str,
        draft_id: str,
        original_name: str | None,
        config: InferenceProviderConfig | ServerParameters | dict | None,
        known_keys: list[str],
    ) -> None:
        super().__init__(id=f"{draft_id}-editor", classes="entry-draft-editor")
        self.kind = kind
        self.draft_id = self.prefix = draft_id
        self.original_name = original_name
        self.initial_name = original_name or ""
        self.known_keys, self._initial = known_keys, config
        self._syncing = False
        self._yaml_timer: Timer | None = None
        self.header, self.template = "Authorization", "Bearer %s"
        self._values: dict[str, Any] = {}
        if config is not None and self.kind == "provider":
            self._values = config.model_dump(mode="json", exclude_none=True)
            self._values.pop("ssl_verify", None)
        elif config is not None:
            server = self._initial = parse_server_parameters(config)
            self._values = dump_mcp(server, exclude_defaults=False)
            self.header, reference = _auth(server)
            if reference is not None:
                self.template = reference.template

    def _input(self, field: str) -> Input:
        return self.query_one(f"#{self.prefix}-{field}", Input)

    def _help(self, field: str, label: str) -> HelpLabel:
        help_text = ENTRY_HELP[f"{self.kind}-{field}"]
        return HelpLabel(label, help_text, id=f"{self.prefix}-{field}-label")

    def compose(self) -> ComposeResult:
        yield self._help("name", "Name")
        yield Input(
            value=self.initial_name,
            max_length=15,
            id=f"{self.prefix}-name",
            classes="entry-name",
        )
        if self.kind == "provider":
            yield from self._provider_fields()
        else:
            yield from self._mcp_fields()
        yield AdvancedYamlEditor(
            self.prefix,
            yaml.safe_dump(self._values, sort_keys=False, allow_unicode=True),
            editor_classes=f"{self.kind}-draft-yaml",
        )
        yield Static("", classes="draft-message form-message", markup=False)

    def _provider_fields(self) -> ComposeResult:
        base = self._values.get("base_url")
        selected = _provider_url_choice(base, new=self._initial is None)
        custom = selected == CUSTOM_PROVIDER_URL
        yield self._help("url", "Base URL")
        yield Horizontal(
            FuzzySelect(
                PROVIDER_URL_OPTIONS,
                value=selected,
                allow_blank=False,
                id=f"{self.prefix}-url",
                classes="provider-url",
            ),
            Input(
                value=(base or "") if custom else "",
                placeholder="Provider base URL",
                id=f"{self.prefix}-url-custom",
                classes="provider-url-custom" + ("" if custom else " hidden"),
            ),
            classes="provider-url-row" + (" custom-url" if custom else ""),
        )
        yield ApiKeyEntry(
            f"{self.prefix}-key",
            "inference provider",
            on_change=self._credential_changed,
        )

    def _mcp_fields(self) -> ComposeResult:
        kind = self._values.get("transport", "streamable_http")
        yield self._help("transport", "Transport")
        yield Select(
            [
                ("Remote HTTP", "streamable_http"),
                ("Remote SSE", "sse"),
                ("Local command", "stdio"),
            ],
            value=kind,
            allow_blank=False,
            id=f"{self.prefix}-transport",
        )
        yield Vertical(
            self._help("url", "Server URL"),
            Input(value=self._values.get("url", ""), id=f"{self.prefix}-url"),
            ApiKeyEntry(
                f"{self.prefix}-token",
                "MCP server",
                on_change=self._credential_changed,
            ),
            classes="mcp-remote-fields"
            + (" hidden" if kind == "stdio" else ""),
        )
        yield Vertical(
            self._help("command", "Command"),
            Input(self._values.get("command", ""), id=f"{self.prefix}-command"),
            self._help("args", "Arguments"),
            Input(
                shlex.join(self._values.get("args", [])),
                id=f"{self.prefix}-args",
            ),
            classes="mcp-local-fields" + (" hidden" if kind != "stdio" else ""),
        )

    def on_mount(self) -> None:
        reference = None
        no_key = self.kind != "provider"
        if self._initial is not None:
            if self.kind == "provider":
                reference = getattr(self._initial, "api_key", None)
            else:
                reference = _auth(cast(ServerParameters, self._initial))[1]
                no_key = reference is None
        self.credential.configure(
            self.initial_name,
            reference if isinstance(reference, SecretReference) else None,
            self.known_keys,
            no_key,
        )
        self._write_yaml_from_form()
        self._validate_yaml(update_controls=False)

    def on_unmount(self) -> None:
        if self._yaml_timer is not None:
            self._yaml_timer.stop()
            self._yaml_timer = None

    @property
    def credential(self) -> ApiKeyEntry:
        suffix = "key" if self.kind == "provider" else "token"
        return self.query_one(f"#{self.prefix}-{suffix}-api-key", ApiKeyEntry)

    @property
    def yaml_editor(self) -> AdvancedYamlEditor:
        return self.query_one(f"#{self.prefix}-advanced", AdvancedYamlEditor)

    def raw_name(self) -> str:
        field = self.query_one_optional(f"#{self.prefix}-name", Input)
        return (field.value if field is not None else self.initial_name).strip()

    def set_status(self, text: str, failed: bool = False) -> None:
        widget = self.query_one(".draft-message", Static)
        widget.update(text)
        widget.set_class(failed, "error")

    def _form_values(self) -> tuple[dict[str, Any], CredentialValue, Any]:
        values = self._yaml_values()
        if self.kind == "provider":
            values, credential = self._provider_form_values(values)
        else:
            values, credential = self._mcp_form_values(values)
        return values, credential, self._parse(values)

    def _provider_form_values(self, values: dict[str, Any]) -> EntryValues:
        selected = self.query_one(f"#{self.prefix}-url", Select).value
        raw = self._input("url-custom").value
        base = (
            None
            if selected == PROVIDER_DEFAULT_URL
            else validate_setup_url(
                raw if selected == CUSTOM_PROVIDER_URL else str(selected),
                "Base URL",
            )
        )
        _set_optional(values, "base_url", base)
        credential = self.credential.values()
        reference = credential.reference
        api_key = (
            reference.model_dump(mode="json", exclude_none=True)
            if reference
            else None
        )
        _set_optional(values, "api_key", api_key)
        return values, credential

    def _mcp_form_values(self, values: dict[str, Any]) -> EntryValues:
        kind = str(self.query_one(f"#{self.prefix}-transport", Select).value)
        values["transport"] = kind
        if kind == "stdio":
            values.update(
                command=self._input("command").value.strip(),
                args=shlex.split(self._input("args").value),
            )
            for field in ("url", "headers"):
                values.pop(field, None)
            return values, CredentialValue()
        values["url"] = validate_setup_url(self._input("url").value, "MCP URL")
        for field in ("command", "args"):
            values.pop(field, None)
        credential = self.credential.values()
        headers = dict(values.get("headers") or {})
        if credential.reference is None:
            headers.pop(self.header, None)
        else:
            headers[self.header] = {
                **credential.reference.model_dump(exclude_none=True),
                "template": self.template,
            }
        _set_optional(values, "headers", headers or None)
        return values, credential

    def _parse(self, values: dict[str, Any]) -> Any:
        if self.kind == "mcp":
            reject_literal_secrets(values)
            return parse_server_parameters(values)
        values.pop("ssl_verify", None)
        parsed = InferenceProviderConfig.model_validate(values)
        if isinstance(parsed.api_key, SecretStr):
            raise SetupError("API keys must use an ENV or keyring reference.")
        return parsed

    def _validated(self, callback: Callable[[], Any]) -> Any:
        try:
            result = callback()
        except (SetupError, ValidationError, ValueError) as exc:
            self.yaml_editor.set_validation("invalid", str(exc))
            return None
        self.yaml_editor.set_validation("valid")
        return result

    def _yaml_values(self) -> dict[str, Any]:
        return _yaml_mapping(self.query_one(TextArea).text)

    def _write_yaml_from_form(self) -> None:
        result = self._validated(self._form_values)
        if result is None:
            return
        values, _, _ = result
        self.yaml_editor.set_text(
            yaml.safe_dump(values, sort_keys=False, allow_unicode=True)
        )

    def _credential_changed(self) -> None:
        if self._syncing:
            return
        self._write_yaml_from_form()
        self.post_message(self.Changed(self))

    def _validate_yaml(self, *, update_controls: bool = True) -> None:
        parsed = self._validated(lambda: self._parse(self._yaml_values()))
        if parsed is None:
            return
        if update_controls:
            self._syncing = True
            try:
                self._sync_controls(parsed)
            finally:
                self._syncing = False

    def _sync_controls(self, parsed: Any) -> None:
        if self.kind == "provider":
            base = parsed.base_url
            select = self.query_one(f"#{self.prefix}-url", Select)
            select.value = _provider_url_choice(base)
            if select.value == CUSTOM_PROVIDER_URL:
                self._input("url-custom").value = base
            self._toggle_fields(select.value)
            reference = (
                parsed.api_key
                if isinstance(parsed.api_key, SecretReference)
                else None
            )
            self.credential.configure(
                self.raw_name(), reference, self.known_keys, reference is None
            )
            return
        kind = transport(parsed)
        self.query_one(f"#{self.prefix}-transport", Select).value = kind
        if kind == "stdio":
            self._input("command").value = getattr(parsed, "command", "")
            self._input("args").value = shlex.join(getattr(parsed, "args", []))
        else:
            self._input("url").value = getattr(parsed, "url", "")
            self.header, reference = _auth(parsed)
            if reference is not None:
                self.template = reference.template
            self.credential.configure(
                self.raw_name(), reference, self.known_keys, reference is None
            )
        self._toggle_fields(kind)

    def _toggle_fields(self, value: object) -> None:
        if self.kind == "provider":
            custom = value == CUSTOM_PROVIDER_URL
            self._input("url-custom").set_class(not custom, "hidden")
            self.query_one(".provider-url-row").set_class(custom, "custom-url")
            return
        local = value == "stdio"
        self.query_one(".mcp-local-fields").set_class(not local, "hidden")
        self.query_one(".mcp-remote-fields").set_class(local, "hidden")

    def candidate(self) -> EntryCandidate:
        name = validate_setup_name(self.raw_name(), _NAME_LABEL[self.kind])
        _, credential, stored = self._form_values()
        identity = (self.draft_id, self.original_name, name)
        if self.kind == "provider":
            key = stored.api_key
            if credential.pending:
                key = SecretStr(credential.pending)
            elif isinstance(key, SecretReference):
                key = _quiet(key.resolve, name)
            runtime = stored.model_copy(update={"api_key": key}).resolve(name)
            return EntryCandidate(
                self.kind, *identity, stored, runtime, credential
            )
        runtime = parse_server_parameters(deep_interp_env(dump_mcp(stored)))
        headers = dict(getattr(runtime, "headers", None) or {})
        if credential.pending:
            headers[self.header] = self.template % credential.pending
        if headers:
            runtime = runtime.model_copy(update={"headers": headers})
        return EntryCandidate(self.kind, *identity, stored, runtime, credential)

    @on(Input.Changed)
    @on(Select.Changed)
    def control_changed(self, event: Input.Changed | Select.Changed) -> None:
        if self._syncing:
            return
        if isinstance(event, Input.Changed):
            if event.input.id == f"{self.prefix}-name":
                self.credential.rename(event.value.strip())
            else:
                self._write_yaml_from_form()
        else:
            expected = "url" if self.kind == "provider" else "transport"
            if event.select.id == f"{self.prefix}-{expected}":
                self._toggle_fields(event.value)
            self._write_yaml_from_form()
        self.post_message(self.Changed(self))

    @on(TextArea.Changed, ".advanced-yaml-editor")
    def yaml_changed(self) -> None:
        if self._syncing:
            return
        self.yaml_editor.set_validation("neutral")
        if self._yaml_timer is not None:
            self._yaml_timer.stop()
        self._yaml_timer = self.set_timer(self.YAML_DELAY, self._validate_yaml)
        self.post_message(self.Changed(self))


class DynamicEntryTabs(Vertical):
    """Shared tab/add/remove shell for provider and MCP configuration."""

    def __init__(
        self,
        kind: str,
        entries: Mapping[str, Any],
        known_keys: list[str],
    ) -> None:
        super().__init__(id=f"{kind}-entries", classes="dynamic-entry-tabs")
        self.kind = kind
        self.known_keys = known_keys
        self._counter = 0
        self._editors: dict[str, EntryDraftEditor] = {}
        for name, config in entries.items():
            self._make_editor(name, config)
        if kind == "provider" and not self._editors:
            self._make_editor(None, None)

    def _make_editor(self, name: str | None, config: Any) -> EntryDraftEditor:
        self._counter += 1
        draft_id = f"{self.kind}-draft-{self._counter}"
        editor = EntryDraftEditor(
            self.kind, draft_id, name, config, self.known_keys
        )
        self._editors[draft_id] = editor
        return editor

    def _button(self, label: str, action: str, **kwargs: Any) -> Button:
        return Button(
            label,
            id=f"{self.kind}-{action}",
            classes=f"entry-{action}",
            compact=True,
            **kwargs,
        )

    def compose(self) -> ComposeResult:
        tabs = [
            Tab(self._label(editor), id=f"{draft_id}-tab")
            for draft_id, editor in self._editors.items()
        ]
        yield Horizontal(
            Tabs(*tabs, id=f"{self.kind}-tabs", classes="entry-tabs"),
            self._button("+", "add"),
            self._button("Remove", "remove", variant="error"),
            classes="entry-tab-row",
        )
        empty_id = f"{self.kind}-empty"
        empty = Static(
            "No MCP servers configured.", id=empty_id, classes="entry-empty"
        )
        yield ContentSwitcher(
            empty,
            *self._editors.values(),
            initial=f"{next(iter(self._editors))}-editor"
            if self._editors
            else empty_id,
            id=f"{self.kind}-drafts",
            classes="entry-drafts",
        )

    def on_mount(self) -> None:
        self._sync_remove()

    @staticmethod
    def _label(editor: EntryDraftEditor, status: str = "") -> str:
        return f"{status}{editor.raw_name() or 'New'}"

    def editors(self) -> list[EntryDraftEditor]:
        return list(self._editors.values())

    def _tabs(self) -> Tabs:
        return self.query_one(f"#{self.kind}-tabs", Tabs)

    def _drafts(self) -> ContentSwitcher:
        return self.query_one(f"#{self.kind}-drafts", ContentSwitcher)

    def raw_names(self) -> set[str]:
        return {name for e in self._editors.values() if (name := e.raw_name())}

    def active_editor(self) -> EntryDraftEditor | None:
        active = self._tabs().active
        draft_id = active.removesuffix("-tab") if active else ""
        return self._editors.get(draft_id)

    def select(self, draft_id: str) -> None:
        if draft_id not in self._editors:
            return
        self._tabs().active = f"{draft_id}-tab"
        self._drafts().current = f"{draft_id}-editor"

    def select_name(self, name: str | None) -> None:
        target = next(
            (e.draft_id for e in self.editors() if e.original_name == name),
            next(iter(self._editors), ""),
        )
        self.select(target)

    def set_draft_status(
        self,
        draft_id: str,
        message: str,
        *,
        marker: str = "",
        failed: bool = False,
    ) -> None:
        """Update a draft's inline message and tab marker together."""
        editor = self._editors[draft_id]
        editor.set_status(message, failed)
        tab = self.query_one(f"#{draft_id}-tab", Tab)
        tab.label = self._label(editor, marker)

    def focus_error(self, draft_id: str) -> None:
        self.select(draft_id)
        name = self._editors[draft_id].query_one(".entry-name", Input)
        self.call_after_refresh(name.focus)

    def _sync_remove(self) -> None:
        minimum = int(self.kind == "provider")
        remove = self.query_one(f"#{self.kind}-remove", Button)
        remove.disabled = len(self._editors) <= minimum

    async def _add(self) -> None:
        editor = self._make_editor(None, None)
        await self._drafts().mount(editor)
        tab = Tab(self._label(editor), id=f"{editor.draft_id}-tab")
        await self._tabs().add_tab(tab)
        self.select(editor.draft_id)
        self._sync_remove()
        editor.query_one(".entry-name", Input).focus()

    async def _remove(self) -> None:
        editor = self.active_editor()
        last_provider = self.kind == "provider" and len(self._editors) == 1
        if editor is None or last_provider:
            return
        draft_id = editor.draft_id
        index = list(self._editors).index(draft_id)
        del self._editors[draft_id]
        await self._tabs().remove_tab(f"{draft_id}-tab")
        await editor.remove()
        if self._editors:
            remaining = list(self._editors)
            self.select(remaining[min(index, len(remaining) - 1)])
        else:
            self._drafts().current = f"{self.kind}-empty"
        self._sync_remove()

    def candidates(
        self, reserved_names: set[str]
    ) -> list[EntryCandidate] | None:
        results: list[EntryCandidate] = []
        failures: list[str] = []
        names: set[str] = set()
        for editor in self.editors():
            self.set_draft_status(editor.draft_id, "")
            try:
                candidate = editor.candidate()
                if candidate.name in reserved_names:
                    raise SetupError(
                        f"The name '{candidate.name}' is already configured."
                    )
                if candidate.name in names:
                    raise SetupError(
                        f"The name '{candidate.name}' is duplicated on this page."
                    )
                names.add(candidate.name)
                results.append(candidate)
            except Exception as exc:
                self.set_draft_status(
                    editor.draft_id, str(exc), marker="✗ ", failed=True
                )
                failures.append(editor.draft_id)
        if failures:
            self.focus_error(failures[0])
            return None
        return results

    @on(Tabs.TabActivated)
    def tab_activated(self, event: Tabs.TabActivated) -> None:
        if event.tabs.id == f"{self.kind}-tabs":
            self.select((event.tab.id or "").removesuffix("-tab"))

    @on(EntryDraftEditor.Changed)
    def editor_changed(self, event: EntryDraftEditor.Changed) -> None:
        event.stop()
        self.set_draft_status(event.editor.draft_id, "")

    @on(Button.Pressed)
    async def button_pressed(self, event: Button.Pressed) -> None:
        action = (event.button.id or "").removeprefix(f"{self.kind}-")
        if action not in {"add", "remove"}:
            return
        event.stop()
        await (self._add() if action == "add" else self._remove())
