"""A Dockerfile and singularity-compose environment for Harbor tasks."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
from collections.abc import (
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, contextmanager, suppress
from copy import deepcopy
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, cast, override
from urllib.parse import urlsplit

import archspec.cpu
import yaml
from filelock import AsyncFileLock
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.compose_service_ops import (
    ComposeServiceOpsMixin,
    ComposeServiceTransport,
)
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import (
    NetworkMode,
    NetworkPolicy,
    normalize_allowed_hosts,
)
from harbor.models.trial.paths import EnvironmentPaths
from harbor.utils.env import resolve_env_vars
from pathspec import GitIgnoreSpec

from ursa.integrations.harbor import network_proxy
from ursa.util.http import OpenSSLContext

_COMPOSE_SERVICE_FIELDS = frozenset({
    "build",
    "command",
    "depends_on",
    "deploy",
    "env_file",
    "environment",
    "expose",
    "image",
    "ports",
    "volumes",
})
_COMPOSE_BUILD_FIELDS = frozenset({"args", "context", "dockerfile", "target"})
_HOST_CA_CERTIFICATES_FILENAME = "host-ca-certificates.crt"
_PROXY_CONTAINER_DIR = "/run/ursa-proxy"
_HARBOR_WRITABLE_BIND_TARGETS = (
    ("installed-agent", PurePosixPath("/installed-agent")),
    ("solution", EnvironmentPaths.solution_dir),
    ("tests", EnvironmentPaths.tests_dir),
    ("skills", EnvironmentPaths.default_skills_dir),
)
_HARBOR_WRITABLE_IMAGE_TARGETS = (
    EnvironmentPaths.agent_dir,
    EnvironmentPaths.user_agent_dir,
    EnvironmentPaths.verifier_dir,
    EnvironmentPaths.artifacts_dir,
)


def _host_ca_certificates_pem() -> str:
    """Serialize the host OpenSSL trust anchors as one PEM bundle."""
    context = OpenSSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    paths = ssl.get_default_verify_paths()
    if paths.cafile is not None:
        context.load_verify_locations(cafile=paths.cafile)
    if paths.capath is not None:
        loaded: set[Path] = set()
        for entry in sorted(Path(paths.capath).iterdir()):
            if re.fullmatch(r"[0-9a-fA-F]{8}\.\d+", entry.name) is None:
                continue
            try:
                resolved = entry.resolve(strict=True)
                if resolved in loaded or not resolved.is_file():
                    continue
                context.load_verify_locations(cafile=str(resolved))
            except (OSError, ssl.SSLError):
                continue
            loaded.add(resolved)
    return "".join(
        ssl.DER_cert_to_PEM_cert(certificate)
        for certificate in context.get_ca_certs(binary_form=True)
    )


def _merge_compose(base: dict[str, Any], overlay: dict[str, Any]) -> None:
    for key, value in overlay.items():
        current = base.get(key)
        if (
            key == "volumes"
            and isinstance(current, list)
            and isinstance(value, list)
        ):
            merged = list(current)
            positions = {
                volume.split(":", 1)[1]: index
                for index, volume in enumerate(merged)
            }
            for volume in value:
                target = volume.split(":", 1)[1]
                if target in positions:
                    merged[positions[target]] = volume
                else:
                    positions[target] = len(merged)
                    merged.append(volume)
            base[key] = merged
        elif isinstance(current, dict) and isinstance(value, dict):
            _merge_compose(current, value)
        else:
            base[key] = value


def _compose_path(value: str, base_dir: Path) -> str:
    if "$" in value:
        raise ValueError(
            "singularity-compose cannot interpolate variables in paths: "
            f"{value!r}"
        )
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base_dir / path).resolve())


def _is_compose_port(value: Any) -> bool:
    """Return whether a Compose port endpoint has a supported scalar form."""
    return (type(value) is int and value >= 0) or (
        isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None
    )


def _normalize_build(name: str, build: Any, base_dir: Path) -> Any:
    if isinstance(build, str):
        return _compose_path(build, base_dir)
    if build is None:
        return build
    if not isinstance(build, dict):
        raise ValueError(
            f"Docker Compose build on service {name!r} must be a path or mapping"
        )
    unsupported = set(build) - _COMPOSE_BUILD_FIELDS
    if unsupported:
        raise ValueError(
            "singularity-compose does not support these build fields on "
            f"service {name!r}: {', '.join(sorted(unsupported))}"
        )
    context = build.get("context", ".")
    if not isinstance(context, str):
        raise ValueError(
            f"Docker Compose build context on service {name!r} must be a string"
        )
    build["context"] = _compose_path(context, base_dir)
    for field, default in (("dockerfile", "Dockerfile"), ("target", "")):
        if not isinstance(build.get(field, default), str):
            raise ValueError(
                f"Docker Compose build {field} on service {name!r} must be a string"
            )
    args = build.get("args", {})
    if not isinstance(args, (dict, list)) or not all(
        isinstance(item, str) for item in args
    ):
        raise ValueError(
            f"Docker Compose build args on service {name!r} must be a mapping "
            "or list using string names"
        )
    return build


def _normalize_env_files(name: str, entries: Any, base_dir: Path) -> list[str]:
    normalized = []
    for entry in entries if isinstance(entries, list) else [entries]:
        required = True
        if isinstance(entry, dict):
            if (
                set(entry) - {"path", "required"}
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("required", True), bool)
            ):
                raise ValueError(
                    "singularity-compose cannot represent env_file options "
                    f"on service {name!r}: {entry!r}"
                )
            required, entry = entry.get("required", True), entry["path"]
        if not isinstance(entry, str):
            raise ValueError(
                f"Docker Compose env_file on service {name!r} must contain paths"
            )
        path = _compose_path(entry, base_dir)
        if required or Path(path).is_file():
            normalized.append(path)
    return normalized


def _normalize_depends_on(name: str, value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list) and all(
        isinstance(dependency, str) for dependency in value
    ):
        return value
    if not isinstance(value, dict):
        raise ValueError(
            f"Docker Compose depends_on on service {name!r} must be a list of names"
        )
    if not all(isinstance(dependency, str) for dependency in value):
        raise ValueError(
            f"Docker Compose depends_on on service {name!r} must use string names"
        )
    for options in value.values():
        options = options or {}
        if (
            not isinstance(options, dict)
            or set(options) - {"condition", "required", "restart"}
            or options.get("condition", "service_started") != "service_started"
            or options.get("required", True) is not True
            or options.get("restart", False) is not False
        ):
            raise ValueError(
                "singularity-compose supports only service_started "
                f"depends_on conditions on service {name!r}"
            )
    return list(value)


def _normalize_volumes(
    name: str, volumes: Any, base_dir: Path
) -> list[str] | None:
    if volumes is None:
        return None
    if not isinstance(volumes, list):
        raise ValueError(
            f"Docker Compose volumes on service {name!r} must be a list"
        )
    normalized = []
    for volume in volumes:
        error = (
            "singularity-compose supports only writable bind mounts "
            f"on service {name!r}: {volume!r}"
        )
        if isinstance(volume, dict):
            if (
                set(volume) - {"read_only", "source", "target", "type"}
                or volume.get("type") != "bind"
                or volume.get("read_only", False) is not False
                or not all(
                    isinstance(volume.get(field), str)
                    for field in ("source", "target")
                )
            ):
                raise ValueError(error)
            volume = f"{volume['source']}:{volume['target']}"
        if not isinstance(volume, str) or volume.count(":") != 1:
            raise ValueError(error)
        source, target = volume.split(":", 1)
        if not source.startswith(("/", ".", "~")) or not target.startswith("/"):
            raise ValueError(error)
        normalized.append(f"{_compose_path(source, base_dir)}:{target}")
    return normalized


def _normalize_ports(name: str, ports: Any) -> list[str] | None:
    if ports is None:
        return None
    if not isinstance(ports, list):
        raise ValueError(
            f"Docker Compose ports on service {name!r} must be a list"
        )
    normalized = []
    for port in ports:
        if isinstance(port, dict):
            valid = (
                not (set(port) - {"protocol", "published", "target"})
                and port.get("protocol", "tcp") == "tcp"
                and all(
                    _is_compose_port(port.get(field))
                    for field in ("published", "target")
                )
            )
            port = f"{port['published']}:{port['target']}" if valid else port
        elif (
            not isinstance(port, str)
            or re.fullmatch(r"[0-9]+:[0-9]+", port) is None
        ):
            valid = False
        else:
            valid = True
        if not valid:
            raise ValueError(
                "singularity-compose supports only TCP published ports "
                f"on service {name!r}: {port!r}"
            )
        normalized.append(port)
    return normalized


def _normalize_compose_service(
    name: str, service: dict[str, Any], base_dir: Path
) -> None:
    unsupported = set(service) - _COMPOSE_SERVICE_FIELDS
    if unsupported:
        raise ValueError(
            "singularity-compose does not support these fields on service "
            f"{name!r}: {', '.join(sorted(unsupported))}"
        )
    normalizers = {
        "build": lambda value: _normalize_build(name, value, base_dir),
        "env_file": lambda value: _normalize_env_files(name, value, base_dir),
        "volumes": lambda value: _normalize_volumes(name, value, base_dir),
        "ports": lambda value: _normalize_ports(name, value),
    }
    for field, normalize in normalizers.items():
        if field in service and (
            field != "env_file" or service[field] is not None
        ):
            service[field] = normalize(service[field])
    command, environment = (
        service.get("command", ""),
        service.get("environment", {}),
    )
    if not isinstance(command, (str, list)) or (
        isinstance(command, list)
        and not all(isinstance(argument, str) for argument in command)
    ):
        raise ValueError(
            f"Docker Compose command on service {name!r} must contain only strings"
        )
    if not isinstance(environment, (dict, list)) or not all(
        isinstance(item, str) for item in environment
    ):
        raise ValueError(
            f"Docker Compose environment on service {name!r} must contain only strings"
        )
    deploy = service.get("deploy")
    if deploy is not None:
        replicas = (
            deploy.get("replicas", 1) if isinstance(deploy, dict) else None
        )
        if not isinstance(deploy, dict) or set(deploy) - {"replicas"}:
            raise ValueError(
                "singularity-compose supports only deploy.replicas on service "
                f"{name!r}"
            )
        if type(replicas) is not int or replicas < 1:
            raise ValueError(
                f"Docker Compose replicas on service {name!r} must be a positive integer"
            )
    service["depends_on"] = _normalize_depends_on(
        name, service.get("depends_on")
    )


def _load_docker_compose(paths: list[Path]) -> dict[str, Any]:
    config: dict[str, Any] = {"services": {}}
    for path in paths:
        try:
            overlay = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ValueError(
                f"Invalid Docker Compose file {path}: {exc}"
            ) from exc
        if not isinstance(overlay, dict):
            raise ValueError(f"Docker Compose file must be a mapping: {path}")
        unsupported = set(overlay) - {"name", "services", "version"}
        if unsupported:
            raise ValueError(
                "singularity-compose does not support these top-level Docker "
                f"Compose fields: {', '.join(sorted(unsupported))}"
            )
        services = overlay.get("services", {})
        if not isinstance(services, dict):
            raise ValueError("Docker Compose 'services' must be a mapping")
        for name, service in services.items():
            if not isinstance(name, str) or not isinstance(service, dict):
                raise ValueError(
                    "Docker Compose services must be named mappings"
                )
            _normalize_compose_service(name, service, path.parent)
        _merge_compose(config, overlay)
    config["services"].setdefault("main", {})
    services = config["services"]
    for name, service in services.items():
        unknown = set(service.get("depends_on", [])) - set(services)
        if unknown:
            raise ValueError(
                f"Docker Compose service {name!r} depends on unknown services: "
                + ", ".join(sorted(unknown))
            )

    visiting: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            cycle = visiting[visiting.index(name) :] + [name]
            raise ValueError(
                "Docker Compose dependency cycle: " + " -> ".join(cycle)
            )
        if name in visited:
            return
        visiting.append(name)
        for dependency in services[name].get("depends_on", []):
            visit(dependency)
        visiting.pop()
        visited.add(name)

    for name in services:
        visit(name)
    return config


def _compose_key(identity: str, service: str) -> str:
    service_hash = hashlib.sha256(service.encode()).hexdigest()[:6]
    safe_service = re.sub(r"[^a-z0-9-]", "-", service.lower())[:24].rstrip("-")
    return f"u{identity}-{safe_service}-{service_hash}"


def _resolve_compose_value(key: str, value: Any) -> str:
    if value is None:
        try:
            return os.environ[key]
        except KeyError as exc:
            raise ValueError(
                f"Environment variable {key!r} is not set on the host"
            ) from exc
    scalar = str(value).lower() if isinstance(value, bool) else str(value)
    literal_marker = "\0URSA_COMPOSE_DOLLAR\0"
    template = scalar.replace("$$", literal_marker)
    resolved = resolve_env_vars({key: template})[key]
    if "$" in template and resolved == template:
        raise ValueError(
            "Compose interpolation is supported only when the whole value "
            f"is a ${{VARIABLE}} template: {scalar!r}"
        )
    return resolved.replace(literal_marker, "$")


def _resolve_compose_mapping(
    values: dict[str, Any] | list[str],
) -> dict[str, str]:
    """Resolve Compose environment/build arguments in mapping or list form."""
    if isinstance(values, dict):
        return {
            key: _resolve_compose_value(key, value)
            for key, value in values.items()
        }
    resolved = {}
    for entry in values:
        key, separator, value = entry.partition("=")
        resolved[key] = _resolve_compose_value(
            key, value if separator else None
        )
    return resolved


def _read_compose_env_file(path: Path) -> dict[str, str]:
    environment = {}
    for number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        key, separator, value = line.partition("=")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(
                f"Invalid environment entry at {path}:{number}: {raw_line!r}"
            )
        if not separator:
            environment[key] = _resolve_compose_value(key, None)
        elif len(value) >= 2 and value[0] == value[-1] == "'":
            environment[key] = value[1:-1]
        else:
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            environment[key] = _resolve_compose_value(key, value)
    return environment


def _compose_environment(
    service_name: str,
    service: dict[str, Any],
    main_environment: Mapping[str, str],
) -> dict[str, str]:
    environment = {}
    for path in service.get("env_file", []):
        environment.update(_read_compose_env_file(Path(path)))
    environment.update(_resolve_compose_mapping(service.get("environment", {})))
    if service_name == "main":
        environment.update(main_environment)
    return environment


def _shell_exports(environment: dict[str, str], *, context: str) -> str:
    """Validate shell variable names and quote values without interpolation."""
    invalid = [
        key
        for key in environment
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None
    ]
    if invalid:
        raise ValueError(
            f"Invalid {context} environment variable names: "
            + ", ".join(sorted(invalid))
        )
    return "".join(
        f"export {key}={shlex.quote(value)}\n"
        for key, value in sorted(environment.items())
    )


def _write_compose_environment(
    project_dir: Path,
    identity: str,
    service_name: str,
    environment: dict[str, str],
) -> Path | None:
    if not environment:
        return None
    contents = _shell_exports(environment, context="Compose")
    path = project_dir / f"{_compose_key(identity, service_name)}.env.sh"
    path.write_text(contents)
    path.chmod(0o600)
    return path


def _compose_volumes(
    service_name: str,
    service: dict[str, Any],
    *,
    staging_dir: Path,
    environment_file: Path | None,
    main_mounts: Sequence[Mapping[str, Any]],
) -> list[str]:
    volumes = list(service.get("volumes", []))
    targets = {volume.split(":", 1)[1] for volume in volumes}
    if "/staging" in targets:
        raise ValueError("/staging is reserved by the Harbor environment")
    volumes.append(f"{staging_dir}:/staging")
    targets.add("/staging")
    if service_name == "main":
        for mount in main_mounts:
            if mount.get("type") != "bind":
                raise ValueError(
                    "Singularity supports only Harbor bind mounts, got "
                    f"{mount.get('type')!r}"
                )
            if mount.get("read_only"):
                raise ValueError(
                    "singularity-compose cannot preserve read-only Harbor mounts"
                )
            target = str(mount["target"])
            if target == "/staging":
                raise ValueError(
                    f"Duplicate or reserved main service mount target: {target}"
                )
            if target in targets:
                volumes = [
                    volume
                    for volume in volumes
                    if volume.split(":", 1)[1] != target
                ]
            targets.add(target)
            volumes.append(f"{mount['source']}:{target}")
    if environment_file is not None:
        target = "/.singularity.d/env/91-ursa-compose.sh"
        if target in targets:
            raise ValueError(
                f"Compose environment mount conflicts on service {service_name!r}"
            )
        volumes.append(f"{environment_file}:{target}")
    return volumes


async def docker_compose_to_singularity_compose(
    docker_compose_paths: Path | Sequence[Path],
    singularity_compose_path: Path,
    *,
    identity: str,
    image_resolver: Callable[[str, dict[str, Any]], Awaitable[str]],
    staging_dir: Path,
    main_environment: Mapping[str, str] | None = None,
    main_mounts: Sequence[Mapping[str, Any]] = (),
    network_mode: NetworkMode = NetworkMode.PUBLIC,
    fakeroot: bool | None = None,
    main_agent_layer: Path | None = None,
    main_overlay: Path | None = None,
    service_workdirs: Mapping[str, Sequence[Path]] | None = None,
) -> dict[str, list[str]]:
    """Convert one or more Docker Compose files into a singularity-compose file."""
    if fakeroot is None:
        fakeroot = (
            Path(DockerfileSingularityEnvironment._runtime()).name
            == "apptainer"
        )
    paths = (
        [docker_compose_paths]
        if isinstance(docker_compose_paths, Path)
        else list(docker_compose_paths)
    )
    config = _load_docker_compose(paths)
    service_keys = {
        name: _compose_key(identity, name) for name in config["services"]
    }
    replicas_by_service = {
        name: service.get("deploy", {}).get("replicas", 1)
        for name, service in config["services"].items()
    }
    instance_keys = {
        name: (
            [service_keys[name]]
            if replicas == 1 or service_workdirs is None
            else [
                f"{service_keys[name]}-r{replica}"
                for replica in range(1, replicas + 1)
            ]
        )
        for name, replicas in replicas_by_service.items()
    }
    if service_workdirs is not None:
        for name, replicas in replicas_by_service.items():
            if name not in service_workdirs:
                raise ValueError(
                    f"Missing Singularity workdir for service {name!r}"
                )
            workdirs = service_workdirs[name]
            if len(workdirs) != replicas:
                raise ValueError(
                    f"Expected {replicas} Singularity workdir(s) for service {name!r}, got {len(workdirs)}"
                )
    instances = {}
    instance_names = {}
    project_dir = singularity_compose_path.parent
    project_dir.mkdir(parents=True, exist_ok=True)
    for name, service in config["services"].items():
        key = service_keys[name]
        environment_file = _write_compose_environment(
            project_dir,
            identity,
            name,
            _compose_environment(name, service, main_environment or {}),
        )
        start_options = ["containall", "no-home"]
        if fakeroot:
            start_options.insert(0, "fakeroot")
        if name == "main" and main_agent_layer is not None:
            start_options.append(f"overlay={main_agent_layer}:ro")
        if name == "main" and main_overlay is not None:
            start_options.append(f"overlay={main_overlay}")
        elif main_overlay is not None:
            start_options.append("writable-tmpfs")
        network: dict[str, Any] = {
            "allocate_ip": network_mode == NetworkMode.PUBLIC,
            "enable": True,
        }
        start: dict[str, Any] = {"options": start_options}
        instance: dict[str, Any] = {
            "image": await image_resolver(name, service),
            "network": network,
            "start": start,
        }
        if network_mode != NetworkMode.PUBLIC:
            network["type"] = "none"
        volumes = _compose_volumes(
            name,
            service,
            staging_dir=staging_dir,
            environment_file=environment_file,
            main_mounts=main_mounts,
        )
        if volumes:
            instance["volumes"] = volumes
        if depends_on := service.get("depends_on", []):
            instance["depends_on"] = [
                key
                for dependency in depends_on
                for key in instance_keys[dependency]
            ]
        if ports := service.get("ports", []):
            instance["ports"] = ports
        if command := service.get("command"):
            start["args"] = (
                shlex.join(command) if isinstance(command, list) else command
            )
        replicas = replicas_by_service[name]
        if service_workdirs is None and replicas != 1:
            instance["deploy"] = {"replicas": replicas}
        if service_workdirs is None:
            instances[key] = instance
            instance_names[name] = [
                f"{key}{replica}" for replica in range(1, replicas + 1)
            ]
        else:
            for instance_key, workdir in zip(
                instance_keys[name], service_workdirs[name], strict=True
            ):
                replica = deepcopy(instance)
                replica["start"]["options"].append(f"workdir={workdir}")
                instances[instance_key] = replica
            instance_names[name] = [
                f"{instance_key}1" for instance_key in instance_keys[name]
            ]
    singularity_compose_path.write_text(
        yaml.safe_dump(
            {"version": "2.0", "instances": instances}, sort_keys=False
        )
    )
    return instance_names


class _SingularityComposeServiceTransport:
    """Route Harbor's generic Compose operations to Singularity instances."""

    def __init__(self, environment: DockerfileSingularityEnvironment) -> None:
        self.environment = environment

    def _execute(self, service: str) -> Callable[..., Awaitable[ExecResult]]:
        return partial(
            self.environment._exec_instance,
            cwd=None,
            env=None,
            timeout_sec=None,
            user=None,
            instance_name=self.environment._compose_instance(service),
            default_cwd="/",
            merge_persistent=False,
        )

    async def service_exec(
        self,
        command: str,
        *,
        service: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self._execute(service)(
            command,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=user,
        )

    async def service_download_file(
        self, source_path: str, target_path: Path | str, *, service: str
    ) -> None:
        await self.environment._download(
            source_path, target_path, self._execute(service), directory=False
        )

    async def service_download_dir(
        self, source_dir: str, target_dir: Path | str, *, service: str
    ) -> None:
        await self.environment._download(
            source_dir, target_dir, self._execute(service), directory=True
        )

    async def stop_service(self, service: str) -> None:
        async with self.environment._lifecycle_lock:
            await self.environment._stop_service(service)


class DockerfileSingularityEnvironment(ComposeServiceOpsMixin, BaseEnvironment):
    """Run Dockerfile and supported Compose tasks with Singularity or Apptainer."""

    _compose_filename = "docker-compose.yaml"

    def __init__(
        self,
        *args,
        singularity_image_cache_dir: Path | str | None = None,
        singularity_agent: str | None = None,
        singularity_agent_kwargs: dict | str | None = None,
        singularity_agent_cache_dir: Path | str | None = None,
        singularity_force_pull: bool = False,
        singularity_fakeroot: bool | None = None,
        singularity_overlay: bool = True,
        singularity_no_mount: str | None = None,
        singularity_startup_timeout_sec: float = 300,
        singularity_upstream_proxy: str | None = None,
        **kwargs,
    ) -> None:
        if (
            not math.isfinite(singularity_startup_timeout_sec)
            or singularity_startup_timeout_sec <= 0
        ):
            raise ValueError(
                "singularity_startup_timeout_sec must be positive and finite"
            )
        if singularity_no_mount is not None:
            raise ValueError(
                "singularity_no_mount is not configurable; this environment "
                "always isolates mounts with --containall and --no-home"
            )

        self._image_cache_dir = (
            Path(singularity_image_cache_dir)
            if singularity_image_cache_dir
            else self._default_image_cache_dir()
        )
        self._force_pull = singularity_force_pull
        # Harbor 0.25 forwards environment kwargs to separate verifiers too.
        # Their explicit auto-mount list contains only the verifier log mount;
        # they must use their own image without an agent installation layer.
        verifier_only = {
            PurePosixPath(mount["target"])
            for mount in kwargs.get("auto_mounts") or []
        } == {EnvironmentPaths.verifier_dir}
        self._agent_spec = None if verifier_only else singularity_agent
        if isinstance(singularity_agent_kwargs, str):
            singularity_agent_kwargs = json.loads(singularity_agent_kwargs)
        self._agent_kwargs = (
            {} if singularity_agent_kwargs is None else singularity_agent_kwargs
        )
        if not isinstance(self._agent_kwargs, dict):
            raise ValueError("singularity_agent_kwargs must be a JSON object")
        self._agent_install_key: str | None = None
        self._agent_cache_dir = (
            Path(
                singularity_agent_cache_dir
                or os.environ.get("URSA_HARBOR_AGENT_CACHE")
                or self._cache_root() / "agents"
            )
            .expanduser()
            .resolve()
        )
        self._agent_layer_path: Path | None = None
        if self._agent_spec is not None and not singularity_overlay:
            raise ValueError(
                "An agent install layer requires a writable trial overlay"
            )
        self._fakeroot = singularity_fakeroot
        self._upstream_proxy = (
            os.environ.get("URSA_HARBOR_UPSTREAM_PROXY")
            if singularity_upstream_proxy is None
            else singularity_upstream_proxy
        )
        if self._upstream_proxy:
            network_proxy.SocksProxy(self._upstream_proxy)
        self._overlay_enabled = singularity_overlay
        self._runtime_path: str | None = None
        super().__init__(*args, **kwargs)
        self._startup_timeout_sec = singularity_startup_timeout_sec
        self._lifecycle_lock = asyncio.Lock()
        self._scratch_dir: Path | None = None
        self._staging_dir: Path | None = None
        self._runtime_workdir_temp: tempfile.TemporaryDirectory[str] | None = (
            None
        )
        self._runtime_workdir_root: Path | None = None
        self._sif_path: Path | None = None
        self._overlay_path: Path | None = None
        self._workdir = self._resolve_workdir()
        identity = hashlib.sha256(self.session_id.encode()).hexdigest()[:16]
        self._instance_name = f"ursa{identity}{secrets.token_hex(4)}"
        self._compose_identity = f"{identity[:8]}{secrets.token_hex(4)}"
        self._instance_started = False
        self._instance_start_attempted = False
        self._warned_user_switch_without_fakeroot = False
        self._compose_project_dir: Path | None = None
        self._compose_file: Path | None = None
        self._compose_instances: dict[str, list[str]] = {}
        self._compose_uses_sudo = False
        self._sif_use_token = f"{os.getpid()}-{secrets.token_hex(16)}"
        self._sifs_in_use: set[Path] = set()
        self._proxy_temp: tempfile.TemporaryDirectory[str] | None = None
        self._proxy_stack: AsyncExitStack | None = None
        self._proxy_process: asyncio.subprocess.Process | None = None
        self._proxy_env: dict[str, str] = {}
        self._model_forwards: dict[tuple[str, int], int] = {}

    @staticmethod
    @override
    def type() -> EnvironmentType:
        return EnvironmentType.SINGULARITY

    @classmethod
    @override
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        return EnvironmentResourceCapabilities()

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        # Restricted phases use an isolated namespace; allowlisted HTTP(S)
        # travels through a host-owned Unix-socket proxy. Phase changes restart
        # the instance while retaining its writable overlay.
        return EnvironmentCapabilities(
            mounted=True,
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            network_allowlist_wildcard_hostnames=True,
            network_allowlist_ipv4_addresses=True,
            network_allowlist_ipv6_addresses=True,
            dynamic_network_policy=self._overlay_enabled,
            docker_compose=True,
        )

    @property
    def _dockerfile_path(self) -> Path:
        return self.environment_dir / "Dockerfile"

    @property
    def _staging(self) -> Path:
        if self._staging_dir is None:
            raise RuntimeError(
                "Staging directory not initialized — call start() first"
            )
        return self._staging_dir

    @property
    @override
    def _uses_compose(self) -> bool:
        environment_dir = getattr(self, "environment_dir", None)
        task_compose = bool(
            environment_dir
            and (environment_dir / self._compose_filename).is_file()
        )
        return task_compose or bool(
            getattr(self, "extra_docker_compose_paths", [])
        )

    @staticmethod
    def _cache_root() -> Path:
        cache_home = os.environ.get("XDG_CACHE_HOME")
        return (
            (
                Path(cache_home).expanduser()
                if cache_home
                else Path.home() / ".cache"
            )
            / "ursa"
            / "harbor"
        )

    @classmethod
    def _default_image_cache_dir(cls) -> Path:
        configured = os.environ.get("URSA_HARBOR_SIF_CACHE")
        return (
            Path(configured).expanduser()
            if configured
            else cls._cache_root() / "sif"
        )

    @classmethod
    def _compose_start_lock_path(cls) -> Path:
        return cls._cache_root() / "singularity-compose.lock"

    @staticmethod
    def _runtime() -> str:
        runtime = shutil.which("apptainer") or shutil.which("singularity")
        if runtime is None:
            raise RuntimeError("Apptainer or Singularity is required")
        return runtime

    def _instance_runtime(self) -> str:
        runtime = getattr(self, "_runtime_path", None)
        if runtime is None:
            runtime = self._runtime()
            self._runtime_path = runtime
        if self._fakeroot is None:
            self._fakeroot = Path(runtime).name == "apptainer"
        return runtime

    @override
    def _startup_env(self) -> dict[str, str]:
        return {
            **self._host_ca_certificates_env(),
            **super()._startup_env(),
        }

    @classmethod
    @override
    def preflight(cls) -> None:
        """Verify that a Singularity-compatible runtime is installed."""
        try:
            cls._runtime()
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc

    @override
    def _validate_definition(self) -> None:
        unsupported_mounts = [
            mount for mount in self._mounts if mount.get("type") != "bind"
        ]
        if unsupported_mounts:
            raise ValueError("Singularity supports only Harbor bind mounts")
        if any(
            PurePosixPath(mount["target"]).is_relative_to(_PROXY_CONTAINER_DIR)
            for mount in self._mounts
        ):
            raise ValueError(
                f"{_PROXY_CONTAINER_DIR} is reserved for network access"
            )
        if self._uses_compose and any(
            mount.get("read_only") for mount in self._mounts
        ):
            raise ValueError(
                "singularity-compose cannot preserve read-only Harbor mounts"
            )
        config = None
        if self._uses_compose:
            config = self._load_compose_config()
            sidecars = set(config["services"]) - {"main"}
            if sidecars and any(
                self._isolates_network(policy)
                for policy in (
                    self._network_policy,
                    *self._phase_network_policies,
                )
            ):
                raise ValueError(
                    "singularity-compose cannot provide sidecar networking "
                    "during a restricted Harbor network phase or SOCKS proxying"
                )
        if not self._overlay_enabled and any(
            policy != self._network_policy
            for policy in self._phase_network_policies
        ):
            raise ValueError(
                "Singularity network policy changes require a writable overlay"
            )
        main = config["services"]["main"] if config is not None else {}
        if (
            not ({"build", "image"} & set(main))
            and not self._dockerfile_path.is_file()
        ):
            raise FileNotFoundError(
                f"Singularity environment requires {self._dockerfile_path}"
            )

    def _compose_paths(self) -> list[Path]:
        paths = []
        task_compose = self.environment_dir / self._compose_filename
        if task_compose.is_file():
            paths.append(task_compose)
        paths.extend(self.extra_docker_compose_paths)
        return paths

    def _load_compose_config(self) -> dict[str, Any]:
        return _load_docker_compose(self._compose_paths())

    def _resolve_workdir(self) -> str:
        """Resolve task overrides and Dockerfile WORKDIR instructions."""
        if self.task_env_config.workdir is not None:
            return self.task_env_config.workdir
        dockerfile_path = self._dockerfile_path
        build = self._main_compose_build_inputs()
        if build is not None:
            dockerfile_path = build[0]
        elif (
            self._uses_compose
            and "image" in self._load_compose_config()["services"]["main"]
        ):
            raise ValueError(
                "Singularity cannot determine the WORKDIR for a Compose "
                "main image; set [environment].workdir"
            )
        elif not dockerfile_path.is_file():
            return "/"
        workdir = PurePosixPath("/")
        for line in dockerfile_path.read_text().splitlines():
            instruction = line.strip()
            if instruction.upper().startswith("FROM "):
                workdir = PurePosixPath("/")
            elif instruction.upper().startswith("WORKDIR "):
                value = line.split(None, 1)[1].strip()
                if "$" in value:
                    raise ValueError(
                        "Singularity cannot resolve variables in Dockerfile "
                        f"WORKDIR: {value}"
                    )
                path = PurePosixPath(value)
                workdir = path if path.is_absolute() else workdir / path
        return str(workdir)

    def _dockerfile_cache_path_sync(
        self,
        dockerfile_path: Path,
        context_dir: Path,
        build_args: tuple[str, ...],
        target: str | None,
    ) -> Path:
        dockerfile_path = dockerfile_path.resolve()
        context_dir = context_dir.resolve()
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                {
                    "architecture": platform.machine(),
                    "build_args": build_args,
                    "microarchitecture": archspec.cpu.host().name,
                    "target": target,
                },
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
        )
        ignore_path = context_dir / ".dockerignore"
        ignore = (
            GitIgnoreSpec.from_lines(ignore_path.read_text().splitlines())
            if ignore_path.is_file()
            else None
        )
        dockerfile_in_context = None
        with suppress(ValueError):
            dockerfile_in_context = dockerfile_path.relative_to(
                context_dir
            ).as_posix()
        for path in sorted(context_dir.rglob("*")):
            relative = path.relative_to(context_dir).as_posix()
            if (
                ignore is not None
                and relative not in {dockerfile_in_context, ".dockerignore"}
                and ignore.match_file(relative)
            ):
                continue
            digest.update(relative.encode())
            digest.update(str(path.lstat().st_mode).encode())
            if path.is_symlink():
                digest.update(os.readlink(path).encode())
            elif path.is_file():
                digest.update(path.read_bytes())
        if dockerfile_in_context is None:
            digest.update(str(dockerfile_path).encode())
            digest.update(dockerfile_path.read_bytes())
        return (
            self._image_cache_dir / f"dockerfile-{digest.hexdigest()[:24]}.sif"
        )

    async def _dockerfile_cache_path(
        self,
        dockerfile_path: Path | None = None,
        context_dir: Path | None = None,
        build_args: tuple[str, ...] = (),
        target: str | None = None,
    ) -> Path:
        return await asyncio.to_thread(
            self._dockerfile_cache_path_sync,
            dockerfile_path or self._dockerfile_path,
            context_dir or self.environment_dir,
            build_args,
            target,
        )

    async def _is_valid_sif(self, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        try:
            await self._run(self._instance_runtime(), "sif", "list", str(path))
        except RuntimeError:
            return False
        return True

    @staticmethod
    def _sif_in_use_path(path: Path) -> Path:
        return Path(f"{path}.in-use")

    async def _set_sif_in_use(
        self, path: Path, present: bool | None, *, touch: bool = False
    ) -> None:
        async with AsyncFileLock(path.with_suffix(".lock")):
            if touch:
                os.utime(path)
            if present is None:
                return
            marker = self._sif_in_use_path(path)
            users = (
                set(marker.read_text().splitlines())
                if marker.is_file()
                else set()
            )
            (users.add if present else users.discard)(self._sif_use_token)
            if users:
                marker.write_text(
                    "".join(f"{user}\n" for user in sorted(users))
                )
            else:
                marker.unlink(missing_ok=True)

    async def _mark_sif_in_use(self, path: Path) -> None:
        """Refresh a cached SIF and record this environment as a user."""
        present = True if path not in self._sifs_in_use else None
        await self._set_sif_in_use(path, present=present, touch=True)
        if present:
            self._sifs_in_use.add(path)

    async def _release_sifs_in_use(self) -> None:
        """Remove this environment from each cached SIF's users."""
        for path in tuple(self._sifs_in_use):
            try:
                await self._set_sif_in_use(path, present=False)
            except Exception as exc:
                self.logger.warning(
                    "Failed to release cached Singularity image %s: %s",
                    path,
                    exc,
                )
            else:
                self._sifs_in_use.remove(path)

    @staticmethod
    async def _terminate_host_process(
        process: asyncio.subprocess.Process,
    ) -> None:
        if process.returncode is not None:
            return
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except TimeoutError:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    @staticmethod
    async def _await_cleanup(cleanup: Awaitable[Any]) -> Any:
        """Finish ownership cleanup even if the caller is cancelled again."""
        task = asyncio.ensure_future(cleanup)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        return task.result()

    def _record_command_failure(
        self,
        path: Path | None,
        command: tuple[str, ...],
        *,
        return_code: int | None,
        output: BinaryIO | None = None,
        start_error: OSError | None = None,
    ) -> str:
        if path is None:
            return ""
        absolute = path.absolute()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("ab") as log:
                log.write(b"=== failed build command ===\n")
                log.write(f"command: {shlex.join(command)}\n".encode())
                code = (
                    "not started" if return_code is None else str(return_code)
                )
                log.write(f"exit code: {code}\n".encode())
                log.write(b"--- output ---\n")
                if start_error is not None:
                    log.write(f"{start_error}\n".encode(errors="replace"))
                elif output is not None:
                    output.flush()
                    output.seek(0)
                    shutil.copyfileobj(output, log)
                log.write(b"\n")
            path.chmod(0o600)
        except OSError as exc:
            self.logger.error(
                "Could not write failed build output to %s: %s", absolute, exc
            )
            return f"\nBuild log could not be written to {absolute}: {exc}"
        return f"\nBuild log: {absolute}"

    def _surface_build_log(self, path: Path) -> None:
        try:
            with path.open("rb") as log:
                binary_stream = getattr(sys.stderr, "buffer", None)
                if binary_stream is not None:
                    shutil.copyfileobj(log, binary_stream)
                    binary_stream.flush()
                    return
                while chunk := log.read(64 * 1024):
                    sys.stderr.write(chunk.decode(errors="replace"))
                sys.stderr.flush()
        except (OSError, UnicodeError, ValueError) as exc:
            self.logger.error("Could not display build log %s: %s", path, exc)

    def _warn_root_failure(self, output: Iterable[str]) -> None:
        runtime = (
            self._runtime_path
            or shutil.which("apptainer")
            or shutil.which("singularity")
        )
        if runtime is None or Path(runtime).name != "singularity":
            return
        if any(
            re.search(
                r"\b(?:(?:must|needs? to) be (?:the )?root|requires? (?:root|superuser)|"
                r"(?:must|has to|needs? to) (?:be )?run "
                r"(?:(?:as|by|under) (?:the )?root|with (?:root|superuser) privileges)|"
                r"(?:root|superuser) privileges (?:are )?required|"
                r"are you root|(?:you are|you're) not root)\b",
                line,
                re.IGNORECASE,
            )
            for line in output
        ):
            self.logger.warning(
                "Singularity reported a root-permission failure. Consider "
                "switching to Apptainer, for which this integration enables "
                "fakeroot by default."
            )

    async def _run(
        self,
        *command: str,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        failure_log_path: Path | None = None,
    ) -> None:
        captured = (
            tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix="ursa-harbor-build-",
                suffix=".log",
            )
            if failure_log_path is not None
            else None
        )
        try:
            try:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=(
                        captured
                        if captured is not None
                        else asyncio.subprocess.PIPE
                    ),
                    stderr=(
                        asyncio.subprocess.STDOUT
                        if captured is not None
                        else asyncio.subprocess.PIPE
                    ),
                    start_new_session=True,
                    cwd=cwd,
                    env=env,
                )
            except OSError as exc:
                log_note = self._record_command_failure(
                    failure_log_path,
                    command,
                    return_code=None,
                    start_error=exc,
                )
                raise RuntimeError(
                    f"Could not start command ({shlex.join(command)}): {exc}"
                    f"{log_note}"
                ) from exc
            communication = asyncio.create_task(
                process.wait()
                if captured is not None
                else process.communicate()
            )
            try:
                result = await asyncio.shield(communication)
            except asyncio.CancelledError:
                await self._await_cleanup(self._terminate_host_process(process))
                await self._await_cleanup(communication)
                raise
            if process.returncode:
                if captured is not None:
                    log_note = self._record_command_failure(
                        failure_log_path,
                        command,
                        return_code=process.returncode,
                        output=cast(BinaryIO, captured),
                    )
                    detail = ""
                else:
                    stdout, stderr = cast(tuple[bytes, bytes], result)
                    details = []
                    if stdout:
                        details.append(
                            "stdout:\n" + stdout.decode(errors="replace")
                        )
                    if stderr:
                        details.append(
                            "stderr:\n" + stderr.decode(errors="replace")
                        )
                    detail = "\n" + ("\n".join(details) or "<no output>")
                    log_note = ""
                raise RuntimeError(
                    f"Command failed ({shlex.join(command)}) with exit code "
                    f"{process.returncode}:{detail}{log_note}"
                )
        finally:
            if captured is not None:
                captured.close()

    async def _build_with(
        self,
        builder: str,
        output: Path,
        temporary: Path,
        force_build: bool,
        dockerfile_path: Path,
        context_dir: Path,
        build_args: tuple[str, ...],
        target: str | None,
        build_log_path: Path,
        *,
        build_env: dict[str, str] | None = None,
    ) -> None:
        run = partial(self._run, env=build_env)
        builder_name = Path(builder).name
        builder_command = [builder]
        if builder_name == "podman" and build_env:
            builder_command.append("--remote=false")
        tag = f"ursa-harbor-{output.stem}-{builder_name}-{secrets.token_hex(8)}"
        remove_command = (
            (*builder_command, "rmi", "--force", tag)
            if builder_name == "buildah"
            else (*builder_command, "image", "rm", "--force", tag)
        )
        builder_options = [
            option
            for build_arg in build_args
            for option in ("--build-arg", build_arg)
        ]
        if target is not None:
            builder_options.extend(["--target", target])
        temporary.unlink(missing_ok=True)
        try:
            await run(
                *builder_command,
                "build",
                *(["--pull"] if force_build else []),
                *(["--network=host", "--http-proxy=true"] if build_env else []),
                *builder_options,
                "--tag",
                tag,
                "--file",
                str(dockerfile_path),
                str(context_dir),
                failure_log_path=build_log_path,
            )
            with tempfile.TemporaryDirectory(
                prefix="ursa-harbor-oci-"
            ) as temp_dir:
                archive = Path(temp_dir) / "image.tar"
                export = (
                    ["push", tag, f"docker-archive:{archive}"]
                    if builder_name == "buildah"
                    else ["save", "-o", str(archive), tag]
                )
                await run(
                    *builder_command, *export, failure_log_path=build_log_path
                )
                await run(
                    self._instance_runtime(),
                    "build",
                    str(temporary),
                    f"docker-archive://{archive}",
                    failure_log_path=build_log_path,
                )
                temporary.replace(output)
        finally:
            try:
                await run(*remove_command)
            except RuntimeError as exc:
                self.logger.warning(
                    "Failed to remove build image %s: %s", tag, exc
                )
            finally:
                temporary.unlink(missing_ok=True)

    def _builders(self) -> list[str]:
        selected = os.environ.get("URSA_HARBOR_BUILDER", "").strip()
        names = ("buildah", "podman", "docker")
        if selected and Path(selected).name not in names:
            raise ValueError(
                "URSA_HARBOR_BUILDER must be buildah, podman, docker, "
                "or a path to one of those executables"
            )
        if self._upstream_proxy:
            if selected and Path(selected).name == "docker":
                raise ValueError(
                    "Docker daemon image pulls cannot use URSA's build proxy; "
                    "set URSA_HARBOR_BUILDER=buildah or podman (local)"
                )
            names = ("buildah", "podman")
        builders = [
            path
            for name in ((selected,) if selected else names)
            if (path := shutil.which(name)) is not None
        ]
        if not builders:
            raise RuntimeError(
                f"Selected URSA_HARBOR_BUILDER is not executable: {selected}"
                if selected
                else "Building a Dockerfile requires " + " or ".join(names)
            )
        return builders

    async def _build_dockerfile_sif(
        self,
        force_build: bool,
        *,
        dockerfile_path: Path | None = None,
        context_dir: Path | None = None,
        build_args: tuple[str, ...] = (),
        target: str | None = None,
    ) -> Path:
        dockerfile_path = dockerfile_path or self._dockerfile_path
        context_dir = context_dir or self.environment_dir
        output = await self._dockerfile_cache_path(
            dockerfile_path, context_dir, build_args, target
        )
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)
        if not force_build and await self._is_valid_sif(output):
            return output
        async with AsyncFileLock(output.with_suffix(".lock")):
            if not force_build and await self._is_valid_sif(output):
                return output
            builders = self._builders()
            temporary = output.with_suffix(".tmp.sif")
            build_log_path = output.with_suffix(".build.log")
            build_log_path.unlink(missing_ok=True)
            failures = []
            async with network_proxy.build_environment(
                self._upstream_proxy
            ) as build_env:
                for builder in builders:
                    try:
                        await self._build_with(
                            builder,
                            output,
                            temporary,
                            force_build,
                            dockerfile_path,
                            context_dir,
                            build_args,
                            target,
                            build_log_path,
                            build_env=build_env,
                        )
                        build_log_path.unlink(missing_ok=True)
                        return output
                    except RuntimeError as exc:
                        failures.append(str(exc))
            log_note = (
                f" Build log: {build_log_path.absolute()}"
                if build_log_path.is_file()
                else ""
            )
            if build_log_path.is_file():
                self._surface_build_log(build_log_path)
                with suppress(OSError):
                    with build_log_path.open(errors="replace") as log:
                        self._warn_root_failure(log)
            raise RuntimeError(
                "No container builder succeeded: "
                + "; ".join(failures)
                + log_note
            )

    def _compose_key(self, service: str) -> str:
        identity = getattr(
            self,
            "_compose_identity",
            hashlib.sha256(self.session_id.encode()).hexdigest()[:16],
        )
        return _compose_key(identity, service)

    @staticmethod
    def _image_uri(image: str) -> str:
        if not isinstance(image, str) or not image:
            raise ValueError("Singularity image must be a non-empty string")
        return image if "://" in image else f"docker://{image}"

    async def _pull_image_sif(self, image: str, force_build: bool) -> Path:
        image = self._image_uri(image)
        digest = hashlib.sha256(
            json.dumps([platform.machine(), image]).encode()
        ).hexdigest()[:24]
        output = self._image_cache_dir / f"image-{digest}.sif"
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)
        async with AsyncFileLock(output.with_suffix(".lock")):
            if not force_build and await self._is_valid_sif(output):
                return output
            temporary = output.with_suffix(".tmp.sif")
            temporary.unlink(missing_ok=True)
            try:
                async with network_proxy.build_environment(
                    self._upstream_proxy
                ) as build_env:
                    await self._run(
                        self._instance_runtime(),
                        "pull",
                        *(["--disable-cache"] if force_build else []),
                        str(temporary),
                        image,
                        env=build_env,
                    )
                if not await self._is_valid_sif(temporary):
                    raise RuntimeError(
                        f"Pulled image is not a valid SIF: {image}"
                    )
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
        return output

    def _compose_build_inputs(
        self, build: str | dict[str, Any]
    ) -> tuple[Path, Path, tuple[str, ...], str | None]:
        if isinstance(build, str):
            context = Path(build)
            return context / "Dockerfile", context, (), None
        context = Path(build.get("context", "."))
        resolved_args = _resolve_compose_mapping(build.get("args", {}))
        return (
            context / build.get("dockerfile", "Dockerfile"),
            context,
            tuple(
                f"{key}={value}" for key, value in sorted(resolved_args.items())
            ),
            build.get("target"),
        )

    def _main_compose_build_inputs(
        self,
    ) -> tuple[Path, Path, tuple[str, ...], str | None] | None:
        build = (
            self._load_compose_config()["services"]["main"].get("build")
            if self._uses_compose
            else None
        )
        return self._compose_build_inputs(build) if build is not None else None

    async def _build_sif(
        self,
        build: tuple[Path, Path, tuple[str, ...], str | None],
        force_build: bool,
    ) -> Path:
        dockerfile, context, build_args, target = build
        return await self._build_dockerfile_sif(
            force_build,
            dockerfile_path=dockerfile,
            context_dir=context,
            build_args=build_args,
            target=target,
        )

    async def _build_main_sif(self, force_build: bool) -> Path:
        build = self._main_compose_build_inputs()
        if build is None and self._uses_compose:
            main = self._load_compose_config()["services"]["main"]
            if "image" in main:
                return await self._pull_image_sif(main["image"], force_build)
        if build is None:
            return await self._build_dockerfile_sif(force_build)
        return await self._build_sif(build, force_build)

    async def build_sifs(self, force_build: bool = False) -> list[Path]:
        """Build or pull all environment and Compose SIFs without starting them."""
        force_build = force_build or self._force_pull
        main_path = await self._build_main_sif(force_build)
        paths = [main_path]
        if not self._uses_compose:
            return paths

        compose_config = self._load_compose_config()
        main_build = self._main_compose_build_inputs()
        if (
            main_build is None
            and "image" not in compose_config["services"]["main"]
        ):
            main_build = (
                self._dockerfile_path,
                self.environment_dir,
                (),
                None,
            )
        seen_builds = {main_build} if main_build is not None else set()
        main_image = compose_config["services"]["main"].get("image")
        seen_images = (
            {self._image_uri(main_image)}
            if main_build is None and main_image is not None
            else set()
        )
        for name, service in compose_config["services"].items():
            if name == "main":
                continue
            if "build" in service:
                build = self._compose_build_inputs(service["build"])
                if build in seen_builds:
                    continue
                seen_builds.add(build)
                path = await self._build_sif(build, force_build)
            else:
                image = self._image_uri(service["image"])
                if image in seen_images:
                    continue
                seen_images.add(image)
                path = await self._pull_image_sif(image, force_build)
            if path not in paths:
                paths.append(path)
        return paths

    async def _compose_image(
        self,
        service_name: str,
        service: dict[str, Any],
        force_build: bool,
    ) -> str:
        if service_name == "main":
            if self._sif_path is None:
                raise RuntimeError("Main Singularity image is not prepared")
            path = self._sif_path
        elif "build" in service:
            path = await self._build_sif(
                self._compose_build_inputs(service["build"]), force_build
            )
        else:
            path = await self._pull_image_sif(service["image"], force_build)
        await self._mark_sif_in_use(path)
        return str(path)

    async def _prepare_compose_project(self, force_build: bool) -> None:
        self._compose_project_dir = Path(
            tempfile.mkdtemp(prefix="ursa-harbor-compose-")
        )
        self._compose_project_dir.chmod(0o700)
        runtime_bin = self._compose_project_dir / "bin"
        runtime_bin.mkdir(mode=0o700)
        (runtime_bin / "singularity").symlink_to(self._instance_runtime())
        self._compose_file = (
            self._compose_project_dir / "singularity-compose.yml"
        )
        compose_config = self._load_compose_config()
        self._compose_uses_sudo = not self._fakeroot and any(
            service.get("ports")
            for service in compose_config["services"].values()
        )
        service_workdirs = {
            name: tuple(
                self._runtime_workdir(
                    f"compose-{self._compose_key(name)}-{replica}"
                )
                for replica in range(
                    1, service.get("deploy", {}).get("replicas", 1) + 1
                )
            )
            for name, service in compose_config["services"].items()
        }
        main_mounts = [
            *self._mounts,
            *(
                {
                    "type": "bind",
                    "source": str(source),
                    "target": str(target),
                }
                for source, target in self._harbor_writable_binds()
            ),
        ]
        self._compose_instances = await docker_compose_to_singularity_compose(
            self._compose_paths(),
            self._compose_file,
            identity=self._compose_identity,
            image_resolver=partial(
                self._compose_image, force_build=force_build
            ),
            staging_dir=self._staging,
            main_environment=self._startup_env(),
            main_mounts=main_mounts,
            network_mode=self._network_policy.network_mode,
            fakeroot=self._fakeroot,
            main_agent_layer=self._agent_layer_path,
            main_overlay=self._overlay_path,
            service_workdirs=service_workdirs,
        )
        self._instance_name = self._compose_instances["main"][0]

    def _set_compose_network_policy(
        self, network_policy: NetworkPolicy
    ) -> None:
        if self._compose_file is None:
            raise RuntimeError("Singularity Compose project is not prepared")
        compose = yaml.safe_load(self._compose_file.read_text())
        if not isinstance(compose, dict) or not isinstance(
            compose.get("instances"), dict
        ):
            raise RuntimeError("Invalid generated singularity-compose file")
        isolated = self._isolates_network(network_policy)
        for instance in compose["instances"].values():
            network = instance.setdefault("network", {})
            network.update(allocate_ip=not isolated, enable=True)
            if isolated:
                network["type"] = "none"
            else:
                network.pop("type", None)
            options = instance.setdefault("start", {}).setdefault("options", [])
            options[:] = [
                value
                for value in options
                if value != "userns"
                and (
                    not value.startswith("bind=")
                    or f":{_PROXY_CONTAINER_DIR}:" not in value
                )
            ]
            if isolated and not self._fakeroot:
                options.append("userns")
            if self._uses_network_proxy(network_policy):
                options.append(f"bind={self._proxy_bind()}")
        self._compose_file.write_text(yaml.safe_dump(compose, sort_keys=False))

    async def _run_compose(self, *arguments: str) -> None:
        if self._compose_file is None or self._compose_project_dir is None:
            raise RuntimeError("Singularity Compose project is not prepared")
        executable = shutil.which("singularity-compose")
        if executable is None:
            raise RuntimeError(
                "Docker Compose tasks require singularity-compose; "
                "install `ursa-ai[harbor]`"
            )
        environment = self._clean_host_environment()
        runtime_bin = self._compose_project_dir / "bin"
        environment["PATH"] = os.pathsep.join(
            part for part in (str(runtime_bin), environment.get("PATH")) if part
        )
        await self._run(
            executable,
            "--file",
            str(self._compose_file),
            "--project-name",
            self._compose_key("project"),
            *arguments,
            cwd=self._compose_project_dir,
            env=environment,
        )

    def _add_compose_service_aliases(self) -> None:
        if self._compose_project_dir is None:
            raise RuntimeError("Singularity Compose project is not prepared")
        hosts_path = self._compose_project_dir / "etc.hosts"
        if not hosts_path.is_file():
            raise RuntimeError("singularity-compose did not create etc.hosts")
        lines = hosts_path.read_text().splitlines()
        aliases = []
        for service, instance_names in self._compose_instances.items():
            instance_name = instance_names[0]
            address = next(
                (
                    line.split()[0]
                    for line in lines
                    if len(line.split()) >= 2
                    and line.split()[1] == instance_name
                ),
                None,
            )
            if address is None:
                raise RuntimeError(
                    "singularity-compose did not assign an address to "
                    f"service {service!r}"
                )
            aliases.append(f"{address}\t{service}\n")
        with hosts_path.open("a") as hosts:
            hosts.writelines(aliases)

    def _cleanup_compose_project(self) -> None:
        project_dir = getattr(self, "_compose_project_dir", None)
        if project_dir is not None:
            shutil.rmtree(project_dir, ignore_errors=True)
        self._compose_project_dir = None
        self._compose_file = None
        self._compose_instances = {}
        self._compose_uses_sudo = False

    def _instance_exec_prefix(
        self,
        cwd: str | None = None,
        *,
        instance_name: str | None = None,
        default_cwd: str | None = None,
    ) -> list[str]:
        return [
            self._instance_runtime(),
            "exec",
            "--cleanenv",
            "--pwd",
            cwd or default_cwd or self._workdir,
            f"instance://{instance_name or self._instance_name}",
        ]

    def _instance_start_command(
        self, network_policy: NetworkPolicy | None = None
    ) -> list[str]:
        if self._staging_dir is None or self._sif_path is None:
            raise RuntimeError("Singularity instance is not prepared")
        command = [self._instance_runtime(), "instance", "start"]
        command.extend(
            self._isolated_runtime_args(
                self._runtime_workdir("main"),
                network_policy=network_policy,
                include_overlay=True,
            )
        )
        for source, target in self._harbor_writable_binds():
            command.extend(["-B", f"{source}:{target}"])
        command.extend(["-B", f"{self._staging_dir}:/staging"])
        for mount in self._mounts:
            if mount.get("type") != "bind":
                raise ValueError("Singularity supports only Harbor bind mounts")
            if mount.get("target") == "/staging":
                raise ValueError(
                    "/staging is reserved by the Harbor environment"
                )
            bind = f"{mount['source']}:{mount['target']}"
            if mount.get("read_only"):
                bind += ":ro"
            command.extend(["-B", bind])
        if self._uses_network_proxy(network_policy or self._network_policy):
            command.extend(["-B", self._proxy_bind()])
        command.extend([str(self._sif_path), self._instance_name])
        return command

    def _isolated_runtime_args(
        self,
        workdir: Path,
        *,
        network_policy: NetworkPolicy | None = None,
        include_overlay: bool = False,
        pwd: str | None = None,
    ) -> list[str]:
        """Return the isolation options shared by starts and seed copies."""
        args = ["--containall", "--no-home", "--workdir", str(workdir)]
        if pwd is not None:
            args.extend(["--pwd", pwd])
        if self._fakeroot:
            args.append("--fakeroot")
        if self._agent_layer_path is not None:
            args.extend(["--overlay", f"{self._agent_layer_path}:ro"])
        if include_overlay and self._overlay_path is not None:
            args.extend(["--overlay", str(self._overlay_path)])
        if self._isolates_network(network_policy or self._network_policy):
            if not self._fakeroot:
                args.append("--userns")
            args.extend(["--net", "--network", "none"])
        return args

    def _prepare_host_ca_certificates(self) -> Path | None:
        """Materialize the host OpenSSL trust store in the staging mount."""
        if self._staging_dir is None:
            raise RuntimeError("Singularity staging directory is not prepared")
        source = self._staging_dir / _HOST_CA_CERTIFICATES_FILENAME
        if not source.is_file():
            certificates = _host_ca_certificates_pem()
            if not certificates:
                return None
            source.write_text(certificates, encoding="ascii")
            source.chmod(0o444)
        return source

    def _host_ca_certificates_env(self) -> dict[str, str]:
        if self._staging_dir is None:
            return {}
        source = self._staging_dir / _HOST_CA_CERTIFICATES_FILENAME
        if not source.is_file():
            return {}
        container_path = str(
            PurePosixPath("/staging") / source.relative_to(self._staging_dir)
        )
        return {
            "CURL_CA_BUNDLE": container_path,
            "REQUESTS_CA_BUNDLE": container_path,
            "SSL_CERT_FILE": container_path,
        }

    def _harbor_writable_binds(
        self,
    ) -> tuple[tuple[Path, PurePosixPath], ...]:
        """Return host binds that provide Harbor's writable runtime paths."""
        if self._staging_dir is None:
            raise RuntimeError("Singularity staging directory is not prepared")
        root = self._staging_dir / "harbor-writable"
        candidates = [
            (root / name, target)
            for name, target in _HARBOR_WRITABLE_BIND_TARGETS
        ]
        workdir = PurePosixPath(self._workdir)
        if workdir != PurePosixPath("/"):
            candidates.append((root / "workdir", workdir))
        candidates.extend(
            (root / target.relative_to("/"), target)
            for target in _HARBOR_WRITABLE_IMAGE_TARGETS
        )
        configured_targets = {
            PurePosixPath(mount["target"])
            for mount in self._mounts
            if mount.get("type") == "bind"
        }
        if self._uses_compose:
            configured_targets.update(
                PurePosixPath(volume.split(":", 1)[1])
                for volume in self._load_compose_config()["services"][
                    "main"
                ].get("volumes", [])
            )
        binds: list[tuple[Path, PurePosixPath]] = []
        seen_targets: set[PurePosixPath] = set()
        for source, target in candidates:
            if any(
                target.is_relative_to(path)
                for path in configured_targets | seen_targets
            ):
                continue
            binds.append((source, target))
            seen_targets.add(target)
        return tuple(binds)

    def _prepare_harbor_bind_sources(self) -> None:
        # Harbor 0.25 mirrors /logs/artifacts below artifacts/logs/artifacts.
        # TrialPaths.mkdir() creates only the collection root. Unlike Docker,
        # Singularity requires automatic bind sources to exist at startup.
        for mount in self._mounts:
            if mount["target"] == str(EnvironmentPaths.artifacts_dir):
                source = Path(mount["source"])
                expected = self.trial_paths.host_artifact_path(
                    "main", str(EnvironmentPaths.artifacts_dir)
                )
                if source == expected:
                    source.mkdir(parents=True, exist_ok=True)
                    source.chmod(0o777)
        for source, _target in self._harbor_writable_binds():
            source.mkdir(parents=True, exist_ok=True)
            source.chmod(0o777)

    def _prepare_disk_overlay(self) -> None:
        """Create a sparse overlay with ownership suited to the runtime."""
        if self._scratch_dir is None:
            raise RuntimeError("Singularity scratch directory is not prepared")
        runtime = self._instance_runtime()
        storage_mb = self.task_env_config.storage_mb or 1024
        layout = self._scratch_dir / "overlay-layout"
        overlay = self._scratch_dir / "overlay.img"
        try:
            if self._fakeroot and Path(runtime).name == "apptainer":
                # Let Apptainer map overlay ownership, including on hosts
                # without subordinate UID/GID ranges.
                command = [
                    runtime,
                    "overlay",
                    "create",
                    "--fakeroot",
                    "--sparse",
                    "--size",
                    str(storage_mb),
                    str(overlay),
                ]
            else:
                # Singularity 3.6 has no overlay-create command.
                mkfs_ext3 = shutil.which("mkfs.ext3")
                mkfs = mkfs_ext3 or shutil.which("mke2fs")
                if mkfs is None:
                    raise RuntimeError(
                        "Singularity --overlay requires mkfs.ext3 or mke2fs"
                    )
                for directory in (layout / "upper", layout / "work"):
                    directory.mkdir(parents=True)
                    directory.chmod(0o777)
                overlay.touch(mode=0o600)
                os.truncate(overlay, storage_mb * 1024 * 1024)
                command = [mkfs, "-q"]
                if mkfs_ext3 is None:
                    command.extend(["-t", "ext3"])
                command.extend(["-d", str(layout), str(overlay)])
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            overlay.unlink(missing_ok=True)
            detail = getattr(exc, "stderr", None) or str(exc)
            raise RuntimeError(
                f"Could not create Singularity writable overlay: {detail}"
            ) from exc
        finally:
            shutil.rmtree(layout, ignore_errors=True)
        self._overlay_path = overlay

    def _main_seed_image(self) -> str:
        if self._sif_path is not None:
            return str(self._sif_path)
        main = self._load_compose_config()["services"]["main"]
        image = main.get("image")
        if not isinstance(image, str) or not image:
            raise RuntimeError("Main Singularity image is not prepared")
        return image if "://" in image else f"docker://{image}"

    async def _seed_harbor_bind_sources(self) -> None:
        """Copy existing image content into writable bind sources."""
        if self._staging_dir is None:
            raise RuntimeError("Singularity staging directory is not prepared")
        commands = []
        for source, target in self._harbor_writable_binds():
            destination = PurePosixPath("/staging") / source.relative_to(
                self._staging_dir
            )
            commands.append(
                f"if [ -d {shlex.quote(str(target))} ]; then "
                f"cp -a {shlex.quote(str(target) + '/.')} "
                f"{shlex.quote(str(destination) + '/')}; fi"
            )
        if not commands:
            return
        command = [
            self._instance_runtime(),
            "exec",
            "--cleanenv",
        ]
        command.extend(
            self._isolated_runtime_args(self._runtime_workdir("seed"), pwd="/")
        )
        command.extend([
            "-B",
            f"{self._staging_dir}:/staging",
            self._main_seed_image(),
            "sh",
            "-c",
            "set -e; " + "; ".join(commands),
        ])
        await self._run(*command)
        # ``cp -a source/. destination/`` also copies the source directory's
        # mode onto the bind root. Restore the writable contract after seeding.
        self._prepare_harbor_bind_sources()

    async def _list_instances(self) -> set[str]:
        command = [
            self._instance_runtime(),
            "instance",
            "list",
            "--json",
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Could not list Singularity instances: {exc}"
            ) from exc
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            await self._await_cleanup(self._terminate_host_process(process))
            raise
        if process.returncode:
            detail = stderr.decode(errors="replace") or stdout.decode(
                errors="replace"
            )
            raise RuntimeError(
                f"Could not list Singularity instances: {detail}"
            )
        return self._parse_instance_list(stdout)

    async def _instance_exists(self) -> bool:
        return self._instance_name in await self._list_instances()

    @staticmethod
    def _parse_instance_list(output: bytes) -> set[str]:
        try:
            instances = json.loads(output)["instances"]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "Could not parse Singularity instance list"
            ) from exc
        if not isinstance(instances, list) or any(
            not isinstance(instance, dict)
            or not isinstance(instance.get("instance"), str)
            for instance in instances
        ):
            raise RuntimeError("Could not parse Singularity instance list")
        return {instance["instance"] for instance in instances}

    async def _stop_instance(self, *, warn: bool) -> bool:
        operation = "inspect"
        try:
            if await self._instance_exists():
                operation = "stop"
                await self._run(
                    self._instance_runtime(),
                    "instance",
                    "stop",
                    "--force",
                    self._instance_name,
                )
        except RuntimeError as exc:
            if warn:
                self.logger.warning(
                    "Failed to %s Singularity instance %s: %s",
                    operation,
                    self._instance_name,
                    exc,
                )
                return False
            raise
        self._instance_started = False
        self._instance_start_attempted = False
        return True

    async def _stop_compose(self, *, warn: bool) -> bool:
        try:
            await self._run_compose("down", "--timeout", "0")
        except RuntimeError as exc:
            if self._compose_uses_sudo:
                if warn:
                    self.logger.warning(
                        "Failed to stop privileged singularity-compose "
                        "project; preserving runtime files: %s",
                        exc,
                    )
                    return False
                raise RuntimeError(
                    "Failed to stop privileged singularity-compose project"
                ) from exc
            try:
                existing = await self._list_instances()
            except RuntimeError as list_exc:
                if warn:
                    self.logger.warning(
                        "Failed to stop singularity-compose project (%s) "
                        "or inspect instances (%s)",
                        exc,
                        list_exc,
                    )
                    return False
                raise
            failures = []
            expected = {
                instance
                for instances in self._compose_instances.values()
                for instance in instances
            }
            for instance in expected & existing:
                try:
                    await self._run(
                        self._instance_runtime(),
                        "instance",
                        "stop",
                        "--force",
                        instance,
                    )
                except RuntimeError as stop_exc:
                    failures.append(str(stop_exc))
            if failures:
                if warn:
                    self.logger.warning(
                        "Failed to stop singularity-compose project (%s) and "
                        "instances (%s)",
                        exc,
                        "; ".join(failures),
                    )
                    return False
                raise
        self._instance_started = False
        self._instance_start_attempted = False
        return True

    async def _stop_prepared_runtime(self, *, warn: bool) -> bool:
        await self._stop_network_proxy()
        if self._uses_compose:
            return await self._stop_compose(warn=warn)
        return await self._stop_instance(warn=warn)

    async def _start_prepared_runtime(
        self, network_policy: NetworkPolicy
    ) -> None:
        await self._prepare_network_proxy(network_policy)
        if self._uses_compose:
            self._set_compose_network_policy(network_policy)
            lock_path = self._compose_start_lock_path()
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncFileLock(lock_path):
                compose_arguments = ["up"]
                if self._overlay_path is not None:
                    compose_arguments.append("--read_only")
                self._instance_start_attempted = True
                await self._run_compose(*compose_arguments)
            if not self._isolates_network(network_policy):
                self._add_compose_service_aliases()
        else:
            self._instance_start_attempted = True
            await self._run(*self._instance_start_command(network_policy))
        self._instance_started = True
        await self._run(*self._instance_exec_prefix(), "true")
        if self._uses_network_proxy(network_policy):
            await self._start_proxy_bridge()

    def _isolates_network(self, policy: NetworkPolicy) -> bool:
        return policy.network_mode != NetworkMode.PUBLIC or bool(
            self._upstream_proxy
        )

    def _uses_network_proxy(self, policy: NetworkPolicy) -> bool:
        return policy.network_mode == NetworkMode.ALLOWLIST or (
            policy.network_mode == NetworkMode.PUBLIC
            and bool(self._upstream_proxy)
        )

    @staticmethod
    def _proxy_allowed_hosts(policy: NetworkPolicy) -> list[str] | None:
        if policy.network_mode == NetworkMode.PUBLIC:
            return None
        return normalize_allowed_hosts(policy.allowed_hosts)

    def _proxy_bind(self) -> str:
        if self._proxy_temp is None:
            raise RuntimeError("Network proxy is not prepared")
        mounts = [f"{self._proxy_temp.name}:{_PROXY_CONTAINER_DIR}:ro"]
        if prefix := os.environ.get("URSA_HARBOR_PROXY_PYTHON_PREFIX"):
            prefix = str(Path(prefix).resolve())
            if (
                any(char in prefix for char in ",:\n")
                or not (Path(prefix) / "bin/python3").is_file()
            ):
                raise ValueError(
                    "URSA_HARBOR_PROXY_PYTHON_PREFIX must contain bin/python3 "
                    "and have no commas, colons, or newlines"
                )
            mounts.append(f"{prefix}:{_PROXY_CONTAINER_DIR}/python:ro")
        return ",".join(mounts)

    async def _prepare_network_proxy(self, policy: NetworkPolicy) -> None:
        await self._stop_network_proxy()
        if not self._uses_network_proxy(policy):
            return
        if self._proxy_temp is None:
            # Allow project-local socket state without coupling its short path
            # to deeply nested build scratch directories (AF_UNIX has a limit).
            self._proxy_temp = tempfile.TemporaryDirectory(
                prefix="ursa-net-",
                dir=os.environ.get("URSA_HARBOR_PROXY_TMPDIR", "/tmp"),
            )
            shutil.copyfile(
                network_proxy.__file__,
                Path(self._proxy_temp.name) / "bridge.py",
            )
        self._proxy_stack = AsyncExitStack()
        await self._proxy_stack.enter_async_context(
            network_proxy.host_server(
                Path(self._proxy_temp.name) / "host.sock",
                allowed_hosts=self._proxy_allowed_hosts(policy),
                upstream_proxy=self._upstream_proxy,
                local_targets=self._model_forwards.keys(),
            )
        )

    async def _start_proxy_bridge(self) -> None:
        port, self._proxy_process = await self._launch_proxy_bridge()
        endpoint = f"http://127.0.0.1:{port}"
        bypass = "localhost,localhost.,127.0.0.1,::1"
        self._proxy_env = {"NO_PROXY": bypass, "no_proxy": bypass}
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            self._proxy_env[key] = self._proxy_env[key.lower()] = endpoint

    async def _launch_proxy_bridge(
        self, *, target: str | None = None, host: str = "127.0.0.1"
    ) -> tuple[int, asyncio.subprocess.Process]:
        if self._proxy_stack is None:
            raise RuntimeError("Network proxy is not prepared")
        # Only the stdlib is needed. An installed URSA runtime is a fallback
        # for task images without a system Python interpreter.
        command = (
            "if command -v python3 >/dev/null 2>&1; then python=$(command -v python3); "
            "elif test -x /installed-agent/tools/ursa-ai/bin/python; then "
            "python=/installed-agent/tools/ursa-ai/bin/python; "
            f"elif test -x {_PROXY_CONTAINER_DIR}/python/bin/python3; then "
            f"python={_PROXY_CONTAINER_DIR}/python/bin/python3; "
            f"export PYTHONHOME={_PROXY_CONTAINER_DIR}/python; else "
            "echo 'Proxied networking requires Python 3.8+ in the task image' >&2; exit 1; fi; "
            f'exec "$python" {_PROXY_CONTAINER_DIR}/bridge.py '
            f"--socket {_PROXY_CONTAINER_DIR}/host.sock --port 0"
        )
        if target is not None:
            command += " " + shlex.join(["--host", host, "--target", target])
        log_path = (
            Path(self._proxy_temp.name) / f"bridge-{secrets.token_hex(4)}.log"
        )
        log = self._proxy_stack.enter_context(log_path.open("wb"))
        process = await asyncio.create_subprocess_exec(
            *self._instance_exec_prefix(cwd="/"),
            "sh",
            "-c",
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=log,
            start_new_session=True,
            env=self._runtime_environment({}, merge_persistent=False),
        )
        self._proxy_stack.push_async_callback(
            self._terminate_host_process, process
        )
        line = await asyncio.wait_for(
            process.stdout.readline(), self._startup_timeout_sec
        )
        try:
            port = json.loads(line)["port"]
        except (ValueError, KeyError, TypeError):
            port = None
        if (
            type(port) is not int
            or not 1 <= port <= 65535
            or process.returncode is not None
        ):
            details = log_path.read_text(errors="replace")
            raise RuntimeError(
                f"Could not start network proxy bridge: {details.strip()}"
            )
        return port, process

    async def _forward_model_url(self, url: str) -> str:
        """Forward a host-local model through its own container loopback port."""
        if self._proxy_stack is None:
            return url
        host, port = network_proxy.destination(url)
        if host == "localhost":
            bind_host = "127.0.0.1"
        else:
            try:
                if not ipaddress.ip_address(host).is_loopback:
                    return url
            except ValueError:
                return url
            bind_host = host
        async with self._lifecycle_lock:
            if self._proxy_stack is None:
                raise RuntimeError(
                    "Network proxy stopped while preparing model access"
                )
            if not network_proxy.HostProxy(
                None,
                self._proxy_allowed_hosts(self._network_policy),
            ).permits((host, port)):
                raise ValueError(f"Model host {host!r} is not allowlisted")
            key = (host, port)
            authority = f"[{host}]" if ":" in host else host
            if key not in self._model_forwards:
                forwarded, _process = await self._launch_proxy_bridge(
                    target=f"{authority}:{port}", host=bind_host
                )
                self._model_forwards[key] = forwarded
                bypass = self._proxy_env["NO_PROXY"].split(",")
                if host not in bypass:
                    bypass.append(host)
                    self._proxy_env["NO_PROXY"] = self._proxy_env[
                        "no_proxy"
                    ] = ",".join(bypass)
            # Retain the hostname for HTTPS certificate verification and SNI.
            # Only the port changes; model API paths and query strings survive.
            parsed = urlsplit(url)
            return parsed._replace(
                netloc=f"{authority}:{self._model_forwards[key]}"
            ).geturl()

    async def _stop_network_proxy(self) -> None:
        self._proxy_env = {}
        self._model_forwards.clear()
        self._proxy_process = None
        stack, self._proxy_stack = self._proxy_stack, None
        if stack is not None:
            await stack.aclose()

    async def _restart_prepared_runtime(
        self, network_policy: NetworkPolicy, *, warn_stop: bool
    ) -> None:
        if self._instance_started or self._instance_start_attempted:
            stopped = await self._stop_prepared_runtime(warn=warn_stop)
            if warn_stop and not stopped:
                return
        async with asyncio.timeout(self._startup_timeout_sec):
            await self._start_prepared_runtime(network_policy)

    async def _restore_prepared_runtime(
        self, network_policy: NetworkPolicy
    ) -> None:
        try:
            await self._restart_prepared_runtime(network_policy, warn_stop=True)
        except Exception as exc:
            self.logger.warning(
                "Failed to restore Singularity network policy %s: %s",
                network_policy.network_mode.value,
                exc,
            )

    @override
    async def _apply_network_policy(
        self, network_policy: NetworkPolicy
    ) -> None:
        if self._overlay_path is None:
            raise RuntimeError(
                "Singularity network policy changes require a writable overlay"
            )
        if (
            self._isolates_network(network_policy)
            and self._uses_compose
            and set(self._load_compose_config()["services"]) - {"main"}
        ):
            raise ValueError(
                "singularity-compose cannot provide sidecar networking "
                "during a restricted Harbor network phase or SOCKS proxying"
            )
        async with self._lifecycle_lock:
            if not self._instance_started:
                raise RuntimeError("Singularity environment is not running")
            previous_policy = self._network_policy
            try:
                await self._restart_prepared_runtime(
                    network_policy, warn_stop=False
                )
            except BaseException:
                await self._await_cleanup(
                    self._restore_prepared_runtime(previous_policy)
                )
                raise

    async def _cleanup_failed_start(self) -> None:
        """Best-effort runtime cleanup without masking the startup error."""
        needs_stop = self._instance_start_attempted and (
            not self._uses_compose or self._compose_file is not None
        )
        if needs_stop:
            try:
                if not await self._stop_prepared_runtime(warn=True):
                    return
            except Exception as exc:
                self.logger.warning(
                    "Failed to clean up Singularity startup: %s", exc
                )
                return
        await self._cleanup_runtime_resources()

    @override
    async def start(self, force_build: bool) -> None:
        async with self._lifecycle_lock:
            if self._instance_started:
                raise RuntimeError("Singularity environment is already started")
            if (
                self._instance_start_attempted
                or self._runtime_workdir_temp is not None
            ):
                raise RuntimeError(
                    "Singularity environment requires stop before restart"
                )
            await self._start(force_build)

    async def _start(self, force_build: bool) -> None:
        if sys.platform == "win32":
            raise RuntimeError("Singularity is unavailable on Windows")
        force_build = force_build or self._force_pull
        try:
            self._sif_path = await self._build_main_sif(force_build)
            if self._sif_path is not None:
                await self._mark_sif_in_use(self._sif_path)
            if self._agent_spec is not None:
                from ursa.integrations.harbor.agent_layers import (
                    build_agent_layer,
                )

                self._agent_layer_path = await build_agent_layer(
                    self, self._agent_spec, require_cached=True
                )
            self._prepare_runtime_workdir()
            self._scratch_dir = Path(
                tempfile.mkdtemp(
                    prefix="ursa-harbor-singularity-",
                    dir=self._runtime_tempdir(),
                )
            )
            self._scratch_dir.chmod(0o700)
            self._staging_dir = self._scratch_dir / "staging"
            self._staging_dir.mkdir(mode=0o755)
            self._prepare_host_ca_certificates()
            self._instance_start_attempted = False
            async with asyncio.timeout(self._startup_timeout_sec):
                if self._overlay_enabled:
                    self._prepare_disk_overlay()
                self._prepare_harbor_bind_sources()
                await self._seed_harbor_bind_sources()
                if self._uses_compose:
                    await self._prepare_compose_project(force_build)
                await self._start_prepared_runtime(self._network_policy)
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            # Single-UID namespaces cannot switch to `_apt` or configure the
            # extra service accounts often pulled in by recommended packages.
            if self._fakeroot and self._overlay_enabled:
                result = await self.exec(
                    "if test -d /etc/apt/apt.conf.d && "
                    'test "$(cat /proc/self/setgroups 2>/dev/null)" = deny; '
                    "then printf '%s\\n' 'APT::Sandbox::User \"root\";' "
                    "'APT::Install-Recommends \"false\";' "
                    "> /etc/apt/apt.conf.d/99ursa-single-uid; fi",
                    user=0,
                    timeout_sec=30,
                )
                if result.return_code:
                    raise RuntimeError(
                        f"Cannot configure APT for single-UID fakeroot: {result.stderr}"
                    )
            await self._upload_environment_dir_after_start()
        except TimeoutError as exc:
            await self._await_cleanup(self._cleanup_failed_start())
            raise TimeoutError(
                "Singularity instance did not become ready within "
                f"{self._startup_timeout_sec:g} seconds"
            ) from exc
        except BaseException:
            # An interrupted instance-start command can still leave an instance
            # behind, so cleanup is attempted before start reports success.
            await self._await_cleanup(self._cleanup_failed_start())
            raise

    def _runtime_tempdir(self) -> str | None:
        # Keep writable overlays off shared archive/download filesystems.
        if Path(self._instance_runtime()).name == "apptainer":
            if directory := os.environ.get("APPTAINER_TMPDIR"):
                return directory
        return os.environ.get("SINGULARITY_TMPDIR") or None

    def _prepare_runtime_workdir(self) -> None:
        if self._runtime_workdir_temp is not None:
            raise RuntimeError(
                "Singularity runtime workdir is already prepared"
            )
        temporary = tempfile.TemporaryDirectory(
            prefix="ursa-harbor-singularity-workdir-",
            dir=self._runtime_tempdir(),
            ignore_cleanup_errors=True,
            delete=False,
        )
        self._runtime_workdir_temp = temporary
        self._runtime_workdir_root = Path(temporary.name)

    def _runtime_workdir(self, name: str) -> Path:
        if self._runtime_workdir_root is None:
            raise RuntimeError("Singularity runtime workdir is not prepared")
        workdir = self._runtime_workdir_root / name
        workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return workdir

    def _cleanup_runtime_workdir(self) -> None:
        temporary = self._runtime_workdir_temp
        self._runtime_workdir_temp = None
        self._runtime_workdir_root = None
        if temporary is not None:
            temporary.cleanup()

    def _cleanup_staging(self) -> None:
        scratch_dir = getattr(self, "_scratch_dir", None)
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        elif self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        self._scratch_dir = None
        self._staging_dir = None
        self._overlay_path = None
        if self._agent_layer_path is not None:
            self._agent_layer_path.unlink(missing_ok=True)
        self._agent_layer_path = None
        self._cleanup_runtime_workdir()

    async def _cleanup_runtime_resources(self) -> None:
        await self._stop_network_proxy()
        if self._proxy_temp is not None:
            self._proxy_temp.cleanup()
            self._proxy_temp = None
        self._cleanup_compose_project()
        self._cleanup_staging()
        await self._release_sifs_in_use()

    @override
    async def stop(self, delete: bool) -> None:
        async with self._lifecycle_lock:
            await self._stop(delete)

    async def _stop(self, delete: bool) -> None:
        needs_stop = (
            self._compose_file is not None
            if self._uses_compose
            else self._instance_started or self._instance_start_attempted
        )
        if not needs_stop or await self._stop_prepared_runtime(warn=True):
            await self._cleanup_runtime_resources()
        else:
            self.logger.warning(
                "Preserving Singularity runtime files for a later stop retry"
            )
        if delete:
            self.logger.debug(
                "Singularity image preserved at %s for reuse", self._sif_path
            )

    @override
    async def attach(self) -> None:
        """Open a shell, retaining the host process when it owns a proxy."""
        if not self._instance_started:
            raise RuntimeError("Singularity instance is not running")
        command = [
            self._instance_runtime(),
            "shell",
            "--cleanenv",
            "--pwd",
            self._workdir,
            f"instance://{self._instance_name}",
        ]
        if self._proxy_process is not None:
            process = await asyncio.create_subprocess_exec(
                *command, env=self._runtime_environment(None)
            )
            await process.wait()
        else:
            os.execvpe(command[0], command, self._clean_host_environment())

    @staticmethod
    def _clean_host_environment() -> dict[str, str]:
        return {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("SINGULARITYENV_", "APPTAINERENV_"))
            and key != "URSA_HARBOR_UPSTREAM_PROXY"
        }

    def _exec_shell_command(
        self,
        command: str,
        cwd: str | None,
        user: str | int | None,
        pid_file: str,
        *,
        default_cwd: str | None = None,
        resolve_default_user: bool = True,
        environment_file: str | None = None,
    ) -> str:
        command = f"cd {shlex.quote(cwd or default_cwd or self._workdir)} && {command}"
        requested_user = (
            self._resolve_user(user) if resolve_default_user else user
        )
        resolved_user = requested_user
        if not self._fakeroot:
            # A rootless Singularity instance can only execute as the invoking
            # host user. Attempting to honor Harbor's requested image user with
            # ``su`` prompts for a container password and prevents every
            # command from starting.
            resolved_user = None
            if requested_user is not None and not getattr(
                self, "_warned_user_switch_without_fakeroot", False
            ):
                self.logger.warning(
                    "Singularity fakeroot is disabled; cannot switch to "
                    "requested container user %r, so commands will run as "
                    "the invoking host user",
                    requested_user,
                )
                self._warned_user_switch_without_fakeroot = True
        # Fakeroot already runs as UID 0. `su root` needlessly calls setgroups,
        # which is forbidden in Apptainer's single-UID rootless mapping.
        if self._fakeroot and resolved_user in (0, "0", "root"):
            resolved_user = None
        if resolved_user is not None:
            if isinstance(resolved_user, int):
                user_arg = f"$(getent passwd {resolved_user} | cut -d: -f1)"
            else:
                user_arg = shlex.quote(str(resolved_user))
            command = f"su {user_arg} -s /bin/bash -c {shlex.quote(command)}"
        quoted_pid_file = shlex.quote(pid_file)
        source_environment = (
            f". {shlex.quote(environment_file)}; "
            if environment_file is not None
            else ""
        )
        return (
            f"echo $$ > {quoted_pid_file}; "
            f"trap 'rm -f {quoted_pid_file}' EXIT; "
            f"{source_environment}{command}"
        )

    def _runtime_environment(
        self,
        env: dict[str, str] | None,
        *,
        merge_persistent: bool = True,
    ) -> dict[str, str]:
        from ursa.integrations.harbor.downloads import package_environment

        runtime_env = self._clean_host_environment()
        prefix = (
            "APPTAINERENV_"
            if Path(self._instance_runtime()).name == "apptainer"
            else "SINGULARITYENV_"
        )
        configured = (self._merge_env(env) if merge_persistent else env) or {}
        merged = {
            **package_environment(),
            **self._host_ca_certificates_env(),
            **configured,
            **self._proxy_env,
        }
        for key, value in merged.items():
            if not key or "=" in key or "\0" in key or "\0" in value:
                raise ValueError(f"Invalid environment variable: {key!r}")
            runtime_env[f"{prefix}{key}"] = value
        return runtime_env

    @contextmanager
    def _staged_multiline_environment(
        self, command: str, env: dict[str, str] | None
    ) -> Generator[tuple[str, dict[str, str] | None, str | None], None, None]:
        """Keep multiline values out of Singularity's environment injection."""
        multiline = {
            key: value for key, value in (env or {}).items() if "\n" in value
        }
        if not multiline:
            yield command, env, None
            return
        contents = _shell_exports(multiline, context="multiline")
        with self._staged_transfer("exec-env") as staged:
            staged.write_text(contents)
            staged.chmod(0o600)
            yield (
                command,
                {
                    key: value
                    for key, value in (env or {}).items()
                    if key not in multiline
                },
                f"/staging/{staged.name}",
            )

    async def _cleanup_exec_process(
        self,
        process: asyncio.subprocess.Process,
        pid_file: str,
        *,
        instance_name: str | None = None,
        default_cwd: str | None = None,
    ) -> None:
        cleanup = asyncio.create_task(
            self._run(
                *self._instance_exec_prefix(
                    instance_name=instance_name,
                    default_cwd=default_cwd,
                ),
                "bash",
                "-c",
                self._terminate_process_tree_command(pid_file),
            )
        )
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(cleanup), timeout=10)
        await self._terminate_host_process(process)

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if not self._instance_started:
            raise RuntimeError("Singularity environment not started")
        if (
            self._proxy_process is not None
            and self._proxy_process.returncode is not None
        ):
            raise RuntimeError("The network proxy bridge exited unexpectedly")

        return await self._exec_instance(
            command,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=user,
        )

    async def _exec_instance(
        self,
        command: str,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_sec: int | None,
        user: str | int | None,
        instance_name: str | None = None,
        default_cwd: str | None = None,
        merge_persistent: bool = True,
    ) -> ExecResult:
        configured_env = {
            **((self._merge_env(env) if merge_persistent else env) or {}),
            **self._proxy_env,
        }
        with self._staged_multiline_environment(command, configured_env) as (
            command,
            env,
            environment_file,
        ):
            pid_file = f"/tmp/harbor-exec-{secrets.token_hex(8)}.pid"
            shell_command = self._exec_shell_command(
                command,
                cwd,
                user,
                pid_file,
                default_cwd=default_cwd,
                resolve_default_user=merge_persistent,
                environment_file=environment_file,
            )
            runtime_command = [
                *self._instance_exec_prefix(
                    cwd,
                    instance_name=instance_name,
                    default_cwd=default_cwd,
                ),
                "bash",
                "-c",
                shell_command,
            ]
            try:
                process = await asyncio.create_subprocess_exec(
                    *runtime_command,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                    env=self._runtime_environment(env, merge_persistent=False),
                )
            except OSError as exc:
                raise RuntimeError(
                    f"Could not execute command in Singularity: {exc}"
                ) from exc

            communication = asyncio.create_task(process.communicate())
            timed_out = False
            try:
                if timeout_sec is None:
                    stdout, stderr = await communication
                else:
                    stdout, stderr = await asyncio.wait_for(
                        asyncio.shield(communication), timeout=timeout_sec
                    )
            except TimeoutError:
                timed_out = True
                await self._cleanup_exec_process(
                    process,
                    pid_file,
                    instance_name=instance_name,
                    default_cwd=default_cwd,
                )
                stdout, stderr = await communication
            except asyncio.CancelledError:
                cleanup = asyncio.create_task(
                    self._cleanup_exec_process(
                        process,
                        pid_file,
                        instance_name=instance_name,
                        default_cwd=default_cwd,
                    )
                )
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(cleanup)
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(communication)
                raise

            stdout_text = stdout.decode(errors="replace")
            stderr_text = stderr.decode(errors="replace")
            return_code = (
                process.returncode if process.returncode is not None else 1
            )
            if timed_out:
                return_code = 124
                timeout_message = (
                    f"Command timed out after {timeout_sec} seconds"
                )
                stderr_text = "\n".join(
                    part
                    for part in (stderr_text.rstrip(), timeout_message)
                    if part
                )
            if return_code != 0:
                error_output = stderr_text or stdout_text or "<no output>"
                self.logger.debug(
                    "Command exited with rc=%s: %s", return_code, error_output
                )
                if not timed_out:
                    self._warn_root_failure((stdout_text, stderr_text))
            return ExecResult(
                stdout=stdout_text,
                stderr=stderr_text,
                return_code=return_code,
            )

    def _transfer_staging_path(self, name: str) -> Path:
        return self._staging / (
            f"harbor-transfer-{secrets.token_hex(8)}-{Path(name).name}"
        )

    @staticmethod
    def _remove_staging_path(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    @contextmanager
    def _staged_transfer(self, name: str) -> Generator[Path, None, None]:
        staged = self._transfer_staging_path(name)
        try:
            self._remove_staging_path(staged)
            yield staged
        finally:
            self._remove_staging_path(staged)

    @staticmethod
    def _check_transfer(result: ExecResult, operation: str) -> None:
        if result.return_code != 0:
            error = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to {operation}: {error}")

    @override
    async def upload_file(
        self, source_path: Path | str, target_path: str
    ) -> None:
        await self._upload(source_path, target_path, directory=False)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self._upload(source_dir, target_dir, directory=True)

    @staticmethod
    def _stage_upload_directory(source: Path, destination: Path) -> None:
        """Copy a directory while keeping its relative links usable."""
        shutil.copytree(source, destination, symlinks=True)
        source_root = source.resolve()
        transfer_root = source_root.parent
        for source_link in source.rglob("*"):
            if (
                not source_link.is_symlink()
                or source_link.readlink().is_absolute()
            ):
                continue
            try:
                target = source_link.resolve(strict=True)
            except OSError:
                continue
            if target.is_relative_to(source_root) or not target.is_relative_to(
                transfer_root
            ):
                continue
            staged_link = destination / source_link.relative_to(source)
            staged_link.unlink()
            if target.is_dir():
                shutil.copytree(target, staged_link, symlinks=True)
            else:
                shutil.copy2(target, staged_link)

    async def _upload(
        self, source_path: Path | str, target_path: str, *, directory: bool
    ) -> None:
        source = Path(source_path)
        kind = "directory" if directory else "file"
        if not source.exists():
            raise FileNotFoundError(f"Source {kind} not found: {source}")
        with self._staged_transfer(source.name) as staged:
            if directory:
                self._stage_upload_directory(source, staged)
                result = await self.exec(f"mkdir -p {shlex.quote(target_path)}")
                self._check_transfer(result, "prepare upload directory")
                source = f"/staging/{staged.name}/."
                target = f"{target_path}/"
                command = f"cp -rP {shlex.quote(source)} {shlex.quote(target)}"
            else:
                shutil.copy2(source, staged)
                command = (
                    f"cp {shlex.quote('/staging/' + staged.name)} "
                    f"{shlex.quote(target_path)}"
                )
            self._check_transfer(await self.exec(command), f"upload {kind}")

    @override
    async def download_file(
        self, source_path: str, target_path: Path | str
    ) -> None:
        await self._download(
            source_path, target_path, self.exec, directory=False
        )

    async def _download(
        self,
        source_path: str,
        target_path: Path | str,
        execute: Callable[[str], Awaitable[ExecResult]],
        *,
        directory: bool,
    ) -> None:
        target = Path(target_path)
        kind = "directory" if directory else "file"
        (target.mkdir if directory else target.parent.mkdir)(
            parents=True, exist_ok=True
        )
        with self._staged_transfer(Path(source_path).name) as staged:
            recursive = "-rP " if directory else ""
            command = (
                f"cp {recursive}{shlex.quote(source_path)} "
                f"{shlex.quote('/staging/' + staged.name)}"
            )
            self._check_transfer(await execute(command), f"download {kind}")
            if directory:
                if not staged.is_dir():
                    raise RuntimeError(
                        f"Directory not found in staging: {staged}"
                    )
                for item in staged.iterdir():
                    destination = target / item.name
                    self._remove_staging_path(destination)
                    if item.is_symlink():
                        shutil.copy2(item, destination, follow_symlinks=False)
                    elif item.is_dir():
                        shutil.copytree(item, destination, symlinks=True)
                    else:
                        shutil.copy2(item, destination)
            else:
                if not staged.is_file():
                    raise RuntimeError(f"File not found in staging: {staged}")
                shutil.copy2(staged, target)

    @override
    async def download_dir(
        self, source_dir: str, target_dir: Path | str
    ) -> None:
        await self._download(source_dir, target_dir, self.exec, directory=True)

    def _compose_instance(self, service: str) -> str:
        instances = self._compose_instances.get(service)
        if not instances:
            raise ValueError(f"Unknown Docker Compose service: {service!r}")
        return instances[0]

    @override
    def _compose_service_transport(
        self, service: str | None
    ) -> ComposeServiceTransport:
        del service
        return _SingularityComposeServiceTransport(self)

    async def _stop_service(self, service: str) -> None:
        instances = self._compose_instances.get(service)
        if not instances:
            raise ValueError(f"Unknown Docker Compose service: {service!r}")
        await self._run_compose("stop", "--timeout", "0", *instances)
        if service == "main":
            self._instance_started = False

    @staticmethod
    def _terminate_process_tree_command(pid_file: str) -> str:
        quoted_pid_file = shlex.quote(pid_file)
        return (
            "i=0; "
            f'while [ ! -s {quoted_pid_file} ] && [ "$i" -lt 20 ]; do '
            "sleep 0.1; i=$((i + 1)); done; "
            f"if [ -s {quoted_pid_file} ]; then "
            f"pid=$(cat {quoted_pid_file}); "
            "case $pid in *[!0-9]*|'') exit 0;; esac; "
            "descendants() { for child in "
            '$(cat "/proc/$1/task/$1/children" 2>/dev/null); '
            'do descendants "$child"; echo "$child"; done; }; '
            'children=$(descendants "$pid"); '
            'kill -TERM $children "$pid" 2>/dev/null || true; '
            'i=0; while kill -0 "$pid" 2>/dev/null '
            '&& [ "$i" -lt 20 ]; do '
            "sleep 0.1; i=$((i + 1)); done; "
            'kill -KILL $children "$pid" 2>/dev/null || true; '
            f"rm -f {quoted_pid_file}; fi"
        )


__all__ = [
    "DockerfileSingularityEnvironment",
    "docker_compose_to_singularity_compose",
]
