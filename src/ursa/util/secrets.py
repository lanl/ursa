"""Secret references and keyring access."""

import json
import os
import stat
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from functools import cache
from os import environ
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Self, TextIO
from warnings import warn

import keyring
from filelock import FileLock
from keyring.backend import KeyringBackend
from keyring.backends.null import Keyring as NullKeyring
from keyring.errors import (
    InitError,
    KeyringError,
    NoKeyringError,
    PasswordDeleteError,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    SecretStr,
    ValidationError,
    model_validator,
)

from ursa.util.crossplatform import default_user_config_path
from ursa.util.fileio import atomic_write_text

_ALLOWED_MODE = 0o600
_SECRET_NAME_SECTIONS = {("inference_providers",), ("mcp_servers",)}
KEYRING_SERVICE = "ursa"


class FileKeyring(KeyringBackend):
    """Store keyring entries in a permission-checked JSON file."""

    priority = 0

    def __init__(self, path: Path | None = None) -> None:
        super().__init__()
        self.path = path or default_user_config_path().with_name("keyring.json")
        self.selection_path = Path(f"{self.path}.selected")

    def _lock(self, selection: bool = False) -> FileLock:
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        path = self.selection_path if selection else self.path
        return FileLock(f"{path}.lock", mode=_ALLOWED_MODE)

    def mark_selected(self) -> None:
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        os.close(os.open(self.selection_path, flags, _ALLOWED_MODE))

    def _error(self, message: str) -> KeyringError:
        return KeyringError(f"Keyring file {self.path} {message}")

    def _open(self) -> TextIO:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.path, flags)
        except FileNotFoundError:
            raise
        except OSError as e:
            raise self._error(f"could not be opened: {e}") from e
        try:
            result = os.fstat(descriptor)
            mode = stat.S_IMODE(result.st_mode)
            if not stat.S_ISREG(result.st_mode):
                problem = "is not a regular file"
            elif hasattr(os, "getuid") and result.st_uid != os.getuid():
                problem = f"is owned by uid {result.st_uid}; current uid is {os.getuid()}"
            elif os.name == "posix" and mode & ~_ALLOWED_MODE:
                problem = f"has permissions {mode:03o}; permissions must be 600 or more restrictive"
            else:
                return os.fdopen(descriptor, "r", encoding="utf-8")
            raise self._error(problem)
        except BaseException:
            os.close(descriptor)
            raise

    def _read(self) -> dict[str, dict[str, str]]:
        try:
            with self._open() as stream:
                data = json.load(stream)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError as e:
            raise self._error("is not valid JSON") from e

        if not isinstance(data, dict) or any(
            not isinstance(passwords, dict)
            or any(not isinstance(value, str) for value in passwords.values())
            for passwords in data.values()
        ):
            raise self._error("has an invalid entry")
        return data

    def _write(self, data: dict[str, dict[str, str]]) -> None:
        mode = _ALLOWED_MODE
        with suppress(FileNotFoundError):
            with self._open() as current:
                mode = stat.S_IMODE(os.fstat(current.fileno()).st_mode)

        text = f"{json.dumps(data, indent=2, sort_keys=True)}\n"
        atomic_write_text(self.path, text, mode)

    @contextmanager
    def _edit(self) -> Generator[dict[str, dict[str, str]], None, None]:
        with self._lock():
            data = self._read()
            yield data
            self._write(data)

    def get_password(self, service: str, username: str) -> str | None:
        return self._read().get(service, {}).get(username)

    def set_password(self, service: str, username: str, password: str) -> None:
        with self._edit() as data:
            data.setdefault(service, {})[username] = password

    def delete_password(self, service: str, username: str) -> None:
        with self._edit() as data:
            passwords = data.get(service)
            if passwords is None or username not in passwords:
                raise PasswordDeleteError("Password not found")
            del passwords[username]
            if not passwords:
                del data[service]


class FallbackKeyring(KeyringBackend):
    """Use one native keyring, falling back permanently when unavailable."""

    priority = 0

    def __init__(
        self,
        system: KeyringBackend,
        fallback: KeyringBackend | None = None,
    ) -> None:
        super().__init__()
        self.system = system
        self.fallback = FileKeyring() if fallback is None else fallback
        self._file = (
            self.fallback if isinstance(self.fallback, FileKeyring) else None
        )
        selected = self._file is not None and self._file.selection_path.exists()
        self._backend = (
            self.fallback
            if isinstance(system, NullKeyring) or selected
            else system
        )
        self._lock = Lock()

    def _call(self, method: str, *args: str) -> Any:
        selection_lock = (
            self._file._lock(selection=True) if self._file else nullcontext()
        )
        with self._lock, selection_lock:
            if self._file and self._file.selection_path.exists():
                self._backend = self.fallback
            backend = self._backend
            if backend is self.fallback and self._file:
                self._file.mark_selected()
            try:
                return getattr(backend, method)(*args)
            except (InitError, NoKeyringError):
                if backend is self.fallback:
                    raise
                self._backend = self.fallback
                if self._file:
                    self._file.mark_selected()
                return getattr(self.fallback, method)(*args)

    def get_password(self, service: str, username: str) -> str | None:
        return self._call("get_password", service, username)

    def set_password(self, service: str, username: str, password: str) -> None:
        self._call("set_password", service, username, password)

    def delete_password(self, service: str, username: str) -> None:
        self._call("delete_password", service, username)


@cache
def get_keyring() -> FallbackKeyring:
    """Return URSA's native-first keyring without changing global state."""
    return FallbackKeyring(keyring.get_keyring())


def unlock_keychain(config: Any) -> None:
    """Unlock with one configured entry, or a placeholder when none exists."""
    usernames = keyring_usernames(config)
    username = usernames[0] if usernames else "__unlock__"
    get_keyring().get_password(KEYRING_SERVICE, username)


def _non_blank(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        raise ValueError("secret reference values cannot be blank")
    return value


class SecretReference(BaseModel):
    """A reference to a secret in the environment or keyring."""

    model_config = ConfigDict(extra="forbid")

    env: Annotated[str | None, AfterValidator(_non_blank)] = None
    keyring: bool | Annotated[str, AfterValidator(_non_blank)] | None = None
    template: str = "%s"

    @classmethod
    def maybe_validate(cls, value: Any, **kwargs) -> Any:
        """Type a secret mapping while leaving unrelated values unchanged."""
        try:
            return cls.model_validate(value, **kwargs)
        except ValidationError:
            return value

    @model_validator(mode="after")
    def _validate_source(self):
        sources = int(self.env is not None) + int(
            self.keyring not in (None, False)
        )
        if sources != 1:
            raise ValueError("a secret reference requires exactly one source")
        return self

    @model_validator(mode="after")
    def _validate_template(self):
        if self.template.count("%s") != 1:
            raise ValueError("secret template must contain exactly one '%s'")
        return self

    def resolve(
        self, default_keyring_username: str | None = None
    ) -> SecretStr | None:
        """Resolve the reference, returning ``None`` for a missing env value."""
        secret = self._resolve_raw(default_keyring_username)
        if secret is None:
            return None
        return SecretStr(self.template % secret.get_secret_value())

    def _resolve_raw(
        self, default_keyring_username: str | None = None
    ) -> SecretStr | None:
        """Resolve the unformatted secret for safe externalization."""
        if self.env is not None:
            value = environ.get(self.env)
            return SecretStr(value) if value is not None else None

        username = self.keyring_username(default_keyring_username)
        if not username:
            raise ValueError("keyring=true requires a default username")
        value = get_keyring().get_password(KEYRING_SERVICE, username)
        if value is None:
            raise ValueError(f"No secret found in the keyring for '{username}'")
        return SecretStr(value)

    def keyring_username(
        self, default_username: str | None = None
    ) -> str | None:
        """Return the effective keyring username, if this source uses one."""
        if isinstance(self.keyring, str):
            return self.keyring
        return default_username if self.keyring else None

    def bind_keyring_name(self, name: str) -> Self:
        """Bind the contextual ``keyring: true`` shorthand to one account."""
        if self.keyring is not True:
            return self
        normalized = _non_blank(name)
        assert normalized is not None
        return self.model_copy(update={"keyring": normalized})

    def get_secret_value(
        self, default_keyring_username: str | None = None
    ) -> str | None:
        """Resolve and unwrap the referenced secret value."""
        secret = self.resolve(default_keyring_username)
        return secret.get_secret_value() if secret is not None else None


class SecretTemplate(SecretReference):
    """Deprecated compatibility name for :class:`SecretReference`."""

    def __init__(self, **data: Any) -> None:
        warn(
            "SecretTemplate is deprecated; use SecretReference instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(**data)


def _transform_secrets(
    value: Any,
    transform: Callable[[SecretReference, tuple[str, ...], str | None], Any],
    *,
    transform_literal: Callable[[SecretStr, tuple[str, ...]], Any]
    | None = None,
    path: tuple[str, ...] = (),
    default_username: str | None = None,
) -> Any:
    """Recursively transform secret values using URSA's naming rules."""
    if isinstance(value, SecretTemplate) or (
        isinstance(value, Mapping) and "template" in value
    ):
        reference = SecretTemplate.maybe_validate(value)
    else:
        reference = SecretReference.maybe_validate(value)
    if isinstance(reference, SecretReference):
        return transform(reference, path, default_username)
    if isinstance(value, SecretStr):
        return transform_literal(value, path) if transform_literal else value
    if isinstance(value, BaseModel):
        value = dict(value)
    if isinstance(value, Mapping):
        provider, model = value.get("inference_provider"), value.get("model")
        default_username = (
            provider
            if isinstance(provider, str)
            else model.split(":", 1)[0]
            if isinstance(model, str) and ":" in model
            else default_username
        )
        transformed = {}
        for name, child in value.items():
            child_username = (
                str(name)
                if path in _SECRET_NAME_SECTIONS
                else default_username or str(name)
            )
            if name == "api_key_env" and isinstance(child, str):
                name, child = "api_key", SecretReference(env=child)
            transformed[name] = _transform_secrets(
                child,
                transform,
                transform_literal=transform_literal,
                path=(*path, str(name)),
                default_username=child_username,
            )
        return transformed
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [
            _transform_secrets(
                child,
                transform,
                transform_literal=transform_literal,
                path=(*path, str(index)),
                default_username=default_username,
            )
            for index, child in enumerate(value)
        ]
    return value


def iter_secret_references(
    value: Any,
) -> Iterator[tuple[tuple[str, ...], SecretReference, str | None]]:
    """Yield every external secret reference in a loaded URSA config."""
    references: list[tuple[tuple[str, ...], SecretReference, str | None]] = []
    _transform_secrets(
        value,
        lambda reference, path, username: references.append((
            path,
            reference,
            username,
        ))
        or reference,
    )
    yield from references


def keyring_usernames(value: Any) -> list[str]:
    """Return the unique keyring usernames referenced by a config value."""
    return sorted({
        username
        for _, reference, default in iter_secret_references(value)
        if (username := reference.keyring_username(default)) is not None
    })


def externalize_secret_references(
    value: Any,
    default_username: str | None = None,
) -> tuple[Any, dict[str, str]]:
    """Resolve secrets here and replace them with isolated environment refs."""
    secret_env: dict[str, str] = {}

    def externalize(secret: str, template: str | None = None) -> dict[str, str]:
        name = f"URSA_HARBOR_SECRET_{len(secret_env)}"
        secret_env[name] = secret
        return {"env": name, **({"template": template} if template else {})}

    def resolve_reference(
        reference: SecretReference,
        path: tuple[str, ...],
        username: str | None,
    ) -> dict[str, str]:
        if (resolved := reference._resolve_raw(username)) is None:
            assert reference.env is not None
            location = ".".join(path) or "config"
            raise ValueError(
                f"Secret at {location} uses unset environment variable "
                f"'{reference.env}'"
            )
        template = reference.template
        return externalize(
            resolved.get_secret_value(),
            template if template != "%s" else None,
        )

    projected = _transform_secrets(
        value,
        resolve_reference,
        transform_literal=lambda secret, _path: externalize(
            secret.get_secret_value()
        ),
        default_username=default_username,
    )
    return projected, secret_env
