import asyncio
import os
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

pytest.importorskip("harbor")

from harbor.environments.base import ExecResult
from harbor.models.task.config import (
    EnvironmentConfig,
    NetworkMode,
    NetworkPolicy,
)
from harbor.models.trial.paths import TrialPaths

from ursa.integrations.harbor import singularity as harbor_singularity
from ursa.integrations.harbor.singularity import (
    DockerfileSingularityEnvironment,
    docker_compose_to_singularity_compose,
)


@pytest.fixture
def mock_proxy_readiness(monkeypatch):
    monkeypatch.setattr(
        harbor_singularity.network_proxy.SocksProxy,
        "wait_until_ready",
        AsyncMock(),
    )


def _environment(
    tmp_path: Path,
    *,
    compose: bool = False,
    network_mode: NetworkMode = NetworkMode.PUBLIC,
    allowed_hosts: tuple[str, ...] = (),
    phase_network_modes: tuple[NetworkMode, ...] = (),
    overlay: bool = False,
    workdir: str | None = "/workspace",
    fakeroot: bool | None = False,
    agent: str | None = None,
    separate_verifier: bool = False,
    upstream_proxy: str | None = None,
) -> DockerfileSingularityEnvironment:
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text(
        "FROM ubuntu:24.04\nWORKDIR /workspace\n"
    )
    if compose:
        (environment_dir / "docker-compose.yaml").write_text(
            yaml.safe_dump({
                "services": {
                    "main": {"image": "ubuntu:24.04"},
                    "helper": {"image": "ubuntu:24.04"},
                }
            })
        )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    environment = DockerfileSingularityEnvironment(
        environment_dir=environment_dir,
        environment_name="unit-test",
        session_id=f"{tmp_path.name}__env",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(workdir=workdir),
        mounts=[
            dict(
                type="bind",
                source=str(workspace),
                target="/workspace",
                read_only=False,
            )
        ],
        network_policy=NetworkPolicy(
            network_mode=network_mode, allowed_hosts=list(allowed_hosts)
        ),
        phase_network_policies=[
            NetworkPolicy(network_mode=mode) for mode in phase_network_modes
        ],
        persistent_env={},
        auto_mounts=[
            dict(
                type="bind",
                source=str(trial_paths.verifier_dir),
                target="/logs/verifier",
            )
        ]
        if separate_verifier
        else None,
        singularity_agent=agent,
        singularity_fakeroot=fakeroot,
        singularity_overlay=overlay,
        singularity_upstream_proxy=upstream_proxy,
    )
    environment._runtime_path = str(tmp_path / "fake-singularity")
    return environment


def test_agent_layer_selection_does_not_apply_to_separate_verifiers(tmp_path):
    agent_path = tmp_path / "agent"
    agent_path.mkdir()
    verifier_path = tmp_path / "verifier"
    verifier_path.mkdir()
    agent = _environment(agent_path, agent="goose", overlay=True)
    verifier = _environment(
        verifier_path, agent="goose", separate_verifier=True
    )
    assert agent._agent_spec == "goose"
    assert verifier._agent_spec is None


def _option_value(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


async def _await(value: object) -> object:
    return value


def _prepare_started_environment(
    environment: DockerfileSingularityEnvironment, tmp_path: Path
) -> Path:
    environment._prepare_runtime_workdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    environment._scratch_dir = scratch
    staging = scratch / "staging"
    staging.mkdir()
    environment._staging_dir = staging
    overlay = scratch / "overlay.img"
    overlay.touch()
    environment._overlay_path = overlay
    environment._sif_path = tmp_path / "image.sif"
    environment._instance_started = True
    environment._instance_start_attempted = True
    return overlay


async def _convert_compose(
    tmp_path: Path,
    services: dict[str, object],
    workdirs: dict[str, tuple[Path, ...]],
    fakeroot: bool | None = False,
) -> tuple[dict[str, list[str]], dict[str, object]]:
    compose = tmp_path / "docker-compose.yaml"
    compose.write_text(yaml.safe_dump({"services": services}))
    staging = tmp_path / "staging"
    staging.mkdir()

    async def resolve(_name: str, service: dict[str, object]) -> str:
        return str(service["image"])

    names = await docker_compose_to_singularity_compose(
        compose,
        tmp_path / "singularity-compose.yml",
        identity="unit",
        image_resolver=resolve,
        staging_dir=staging,
        fakeroot=fakeroot,
        service_workdirs=workdirs,
    )
    instances = yaml.safe_load(
        (tmp_path / "singularity-compose.yml").read_text()
    )["instances"]
    return names, instances


@pytest.mark.parametrize("runtime", ["singularity", "apptainer"])
@pytest.mark.parametrize("fakeroot", [None, False, True])
async def test_fakeroot_defaults_and_overrides(
    tmp_path, monkeypatch, runtime, fakeroot
):
    environment = _environment(tmp_path, fakeroot=fakeroot)
    environment._runtime_path = None
    runtime_path = f"/usr/bin/{runtime}"
    runtime_lookup = Mock(return_value=runtime_path)
    monkeypatch.setattr(
        DockerfileSingularityEnvironment,
        "_runtime",
        staticmethod(runtime_lookup),
    )
    expected = runtime == "apptainer" if fakeroot is None else fakeroot
    assert environment._instance_runtime() == runtime_path
    assert environment._fakeroot is expected
    assert environment._instance_runtime() == runtime_path
    runtime_lookup.assert_called_once_with()
    assert (
        "--fakeroot" in environment._isolated_runtime_args(tmp_path)
    ) is expected

    _, instances = await _convert_compose(
        tmp_path,
        {"main": {"image": "ubuntu:24.04"}},
        {"main": (tmp_path / "workdir",)},
        fakeroot=fakeroot,
    )
    assert (
        "fakeroot" in next(iter(instances.values()))["start"]["options"]
    ) is expected


def test_automatic_fakeroot_allows_offline_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor_singularity.shutil, "which", lambda _name: None)
    _environment(tmp_path, fakeroot=None)


@pytest.mark.parametrize("runtime", ["singularity", "apptainer"])
@pytest.mark.parametrize("fakeroot", [None, False, True])
@pytest.mark.parametrize("storage_mb", [None, 64])
def test_overlay_creation_matches_runtime_and_fakeroot(
    tmp_path, monkeypatch, runtime, fakeroot, storage_mb
):
    environment = _environment(tmp_path, fakeroot=fakeroot)
    environment._runtime_path = f"/usr/bin/{runtime}"
    environment._scratch_dir = tmp_path / "scratch"
    environment._scratch_dir.mkdir()
    environment.task_env_config.storage_mb = storage_mb
    overlay = environment._scratch_dir / "overlay.img"
    layout = environment._scratch_dir / "overlay-layout"
    native = runtime == "apptainer" and fakeroot is not False
    formatter = Mock(return_value="/usr/bin/mkfs.ext3")
    monkeypatch.setattr(harbor_singularity.shutil, "which", formatter)

    def create(command, **_kwargs):
        assert command[-1] == str(overlay)
        if native:
            assert command[:3] == ["/usr/bin/apptainer", "overlay", "create"]
            assert {"--fakeroot", "--sparse"} <= set(command)
            assert _option_value(command, "--size") == str(storage_mb or 1024)
            assert not overlay.exists() and not layout.exists()
            overlay.touch()
        else:
            assert command[0] == formatter.return_value
            assert _option_value(command, "-d") == str(layout)
            assert overlay.stat().st_size == (storage_mb or 1024) * 1024**2
            for name in ("upper", "work"):
                assert (layout / name).stat().st_mode & 0o777 == 0o777

    monkeypatch.setattr(harbor_singularity.subprocess, "run", create)
    environment._prepare_disk_overlay()

    assert environment._overlay_path == overlay and overlay.is_file()
    assert not layout.exists()
    if native:
        formatter.assert_not_called()


@pytest.mark.parametrize("runtime", ["singularity", "apptainer"])
@pytest.mark.parametrize("failed_to_start", [False, True])
def test_failed_overlay_creation_removes_partial_files(
    tmp_path, monkeypatch, runtime, failed_to_start
):
    environment = _environment(tmp_path, fakeroot=True)
    environment._runtime_path = f"/usr/bin/{runtime}"
    environment._scratch_dir = tmp_path / "scratch"
    environment._scratch_dir.mkdir()
    monkeypatch.setattr(
        harbor_singularity.shutil, "which", lambda _name: "/usr/bin/mkfs.ext3"
    )

    def fail(command, **_kwargs):
        Path(command[-1]).write_bytes(b"partial overlay")
        if failed_to_start:
            raise OSError("overlay unavailable")
        raise subprocess.CalledProcessError(
            1, command, stderr="overlay unavailable"
        )

    monkeypatch.setattr(harbor_singularity.subprocess, "run", fail)
    with pytest.raises(
        RuntimeError, match="writable overlay: overlay unavailable"
    ):
        environment._prepare_disk_overlay()

    assert environment._overlay_path is None
    assert not list(environment._scratch_dir.iterdir())


def test_compose_image_requires_explicit_workdir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Compose main image.*workdir"):
        _environment(tmp_path, compose=True, workdir=None)


@pytest.mark.parametrize(
    "values",
    [
        {"INHERITED": None, "EMPTY": "", "VALUE": "${INHERITED}", "BOOL": True},
        ["INHERITED", "EMPTY=", "VALUE=old", "VALUE=${INHERITED}", "BOOL=true"],
    ],
)
def test_compose_environment_and_build_arguments(tmp_path, monkeypatch, values):
    monkeypatch.setenv("INHERITED", "host=value")
    env_file = tmp_path / "service.env"
    env_file.write_text("VALUE=file\nFILE_ONLY=preserved\n")
    service = {"environment": values, "env_file": [str(env_file)]}
    expected = {
        "BOOL": "true",
        "EMPTY": "",
        "INHERITED": "host=value",
        "VALUE": "host=value",
    }
    environment = _environment(tmp_path)
    assert environment._compose_build_inputs({"args": values})[2] == tuple(
        f"{key}={value}" for key, value in expected.items()
    )
    assert harbor_singularity._compose_environment("helper", service, {}) == {
        "FILE_ONLY": "preserved",
        **expected,
    }
    assert harbor_singularity._compose_environment(
        "main", service, {"VALUE": "runtime"}
    ) == {"FILE_ONLY": "preserved", **expected, "VALUE": "runtime"}


@pytest.mark.parametrize("hashed_capath", [False, True])
def test_host_ca_certificates_pem(
    tmp_path: Path, monkeypatch, hashed_capath: bool
):
    capath = tmp_path / "certs" if hashed_capath else None
    if capath:
        capath.mkdir()
        (capath / "1234abcd.0").write_bytes(b"certificate")
        (capath / "ignored.pem").write_bytes(b"ignored")
    loaded: list[bytes] = []

    class Context:
        def load_default_certs(self) -> None:
            pass

        def load_verify_locations(self, *, cafile: str) -> None:
            loaded.append(Path(cafile).read_bytes())

        def get_ca_certs(self, *, binary_form: bool) -> list[bytes]:
            assert binary_form
            return loaded if hashed_capath else [b"first", b"second"]

    monkeypatch.setattr(
        harbor_singularity, "OpenSSLContext", lambda protocol: Context()
    )
    monkeypatch.setattr(
        harbor_singularity.ssl,
        "get_default_verify_paths",
        lambda: type(
            "Paths",
            (),
            {"cafile": None, "capath": str(capath) if capath else None},
        )(),
    )
    monkeypatch.setattr(
        harbor_singularity.ssl,
        "DER_cert_to_PEM_cert",
        lambda value: f"PEM:{value.decode()}\n",
    )
    assert harbor_singularity._host_ca_certificates_pem() == (
        "PEM:certificate\n" if hashed_capath else "PEM:first\nPEM:second\n"
    )


@pytest.mark.parametrize("import_first", [False, True])
def test_host_ca_export_with_truststore(import_first):
    # Isolate the process-wide injection and test both Harbor import orders.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import ssl
import sys
import truststore
if {import_first!r}:
    from ursa.integrations.harbor.singularity import _host_ca_certificates_pem
from ursa.util.http import inject_truststore_into_ssl
inject_truststore_into_ssl()
from ursa.integrations.harbor.singularity import _host_ca_certificates_pem
actual = _host_ca_certificates_pem()
assert actual == sys.stdin.read()
assert ssl.SSLContext is truststore.SSLContext
""",
        ],
        capture_output=True,
        text=True,
        input=harbor_singularity._host_ca_certificates_pem(),
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("compose", "overlay", "error"),
    [
        (False, False, "cannot change network policy after start"),
        (False, True, None),
        (True, True, "sidecar networking"),
    ],
)
def test_network_phase_requirements(
    tmp_path: Path, compose: bool, overlay: bool, error: str | None
):
    kwargs = {
        "compose": compose,
        "overlay": overlay,
        "phase_network_modes": (NetworkMode.NO_NETWORK,),
    }
    if error:
        with pytest.raises(ValueError, match=error):
            _environment(tmp_path, **kwargs)
    else:
        assert _environment(
            tmp_path, **kwargs
        ).capabilities.dynamic_network_policy


@pytest.mark.parametrize(
    ("port", "valid"),
    [
        ({"published": 8080, "target": 80}, True),
        ({"published": True, "target": 80}, False),
        ({"published": 8080, "target": False}, False),
        ({"published": [], "target": 80}, False),
        ({"published": 8080, "target": {}}, False),
        ({"published": -1, "target": 80}, False),
        ({"published": 8080, "target": "http"}, False),
    ],
)
def test_compose_parser_normalizes_null_dependencies_and_validates_ports(
    tmp_path: Path, port: dict[str, object], valid: bool
):
    compose = tmp_path / "docker-compose.yaml"
    compose.write_text(
        yaml.safe_dump({
            "services": {
                "main": {
                    "image": "ubuntu:24.04",
                    "depends_on": None,
                    "ports": [port],
                }
            }
        })
    )

    if not valid:
        with pytest.raises(ValueError, match="TCP published ports"):
            harbor_singularity._load_docker_compose([compose])
        return

    config = harbor_singularity._load_docker_compose([compose])
    assert config["services"]["main"]["depends_on"] == []


def test_compose_network_policy_is_rewritten(tmp_path: Path):
    environment = _environment(tmp_path)
    compose_file = tmp_path / "singularity-compose.yml"
    compose_file.write_text(
        "instances:\n"
        "  main:\n"
        "    network:\n"
        "      allocate_ip: true\n"
        "      enable: true\n"
    )
    environment._compose_file = compose_file

    for mode, expected in (
        (
            NetworkMode.NO_NETWORK,
            {"allocate_ip": False, "enable": True, "type": "none"},
        ),
        (NetworkMode.PUBLIC, {"allocate_ip": True, "enable": True}),
    ):
        environment._set_compose_network_policy(
            NetworkPolicy(network_mode=mode)
        )
        assert (
            yaml.safe_load(compose_file.read_text())["instances"]["main"][
                "network"
            ]
            == expected
        )


@pytest.mark.parametrize("fail_isolated_start", [False, True])
async def test_network_policy_change_restarts_or_restores_previous_policy(
    tmp_path: Path, monkeypatch, fail_isolated_start: bool
):
    environment = _environment(
        tmp_path, phase_network_modes=(NetworkMode.NO_NETWORK,), overlay=True
    )
    overlay = _prepare_started_environment(environment, tmp_path)
    starts: list[tuple[str, ...]] = []

    async def stop(*, warn: bool) -> bool:
        environment._instance_started = (
            environment._instance_start_attempted
        ) = False
        return True

    async def run(*command: str, **_kwargs: object) -> None:
        if "start" in command:
            starts.append(command)
        if fail_isolated_start and "--network" in command:
            raise RuntimeError("isolated start failed")

    monkeypatch.setattr(environment, "_stop_instance", stop)
    monkeypatch.setattr(environment, "_run", run)

    if fail_isolated_start:
        with pytest.raises(RuntimeError, match="isolated start failed"):
            await environment.set_network_policy(
                NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
            )
        assert (
            len(starts) == 2
            and "--network" in starts[0]
            and "--network" not in starts[1]
        )
        assert environment.network_policy.network_mode == NetworkMode.PUBLIC
    else:
        await environment.set_network_policy(
            NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
        )
        start = starts[0]
        assert (
            _option_value(list(start), "--overlay"),
            _option_value(list(start), "--network"),
        ) == (str(overlay), "none")
        assert environment.network_policy.network_mode == NetworkMode.NO_NETWORK
    assert environment._instance_started


@pytest.mark.parametrize("fails", [False, True])
async def test_run_build_log_is_retained_only_on_failure(
    tmp_path: Path, capsys, fails: bool
):
    environment = _environment(tmp_path)
    build_log = tmp_path / "cached-image.build.log"
    program = "import sys; print('builder stdout'); print('builder stderr', file=sys.stderr)"
    if fails:
        program += "; raise SystemExit(7)"

    if fails:
        with pytest.raises(RuntimeError) as raised:
            await environment._run(
                sys.executable, "-c", program, failure_log_path=build_log
            )
        message = str(raised.value)
        assert f"Build log: {build_log}" in message
        log = build_log.read_text()
        assert all(
            value in log
            for value in ("exit code: 7", "builder stdout", "builder stderr")
        )
        assert build_log.stat().st_mode & 0o777 == 0o600
    else:
        await environment._run(
            sys.executable, "-c", program, failure_log_path=build_log
        )
    captured = capsys.readouterr()
    assert not captured.out
    assert not captured.err
    assert build_log.exists() is fails


@pytest.mark.parametrize(
    "fallback_succeeds,runtime,error,warning",
    [
        (False, "singularity", "builder failed", False),
        (True, "singularity", "You must be the root user", False),
        (False, "singularity", "You must be the root user", True),
        (False, "apptainer", "You must be the root user", False),
    ],
)
async def test_build_attempt_logs_are_retained_only_after_all_builders_fail(
    tmp_path: Path,
    monkeypatch,
    capsys,
    caplog,
    fallback_succeeds,
    runtime,
    error,
    warning,
):
    environment = _environment(tmp_path)
    environment._runtime_path = f"/usr/bin/{runtime}"
    output = tmp_path / "cached-image.sif"

    attempts = 0

    async def build(*args: object, build_env=None) -> None:
        nonlocal attempts
        attempts += 1
        build_log_path = args[-1]
        assert isinstance(build_log_path, Path)
        if not fallback_succeeds or attempts == 1:
            build_log_path.write_text(f"{error}\n")
            raise RuntimeError("failed")
        output.write_bytes(b"sif")

    monkeypatch.setattr(
        environment,
        "_dockerfile_cache_path",
        lambda *_args, **_kwargs: _await(output),
    )
    monkeypatch.setattr(
        environment, "_is_valid_sif", lambda _path: _await(False)
    )
    monkeypatch.setattr(environment, "_build_with", build)
    monkeypatch.setattr(
        harbor_singularity.shutil,
        "which",
        lambda name: (
            f"/usr/bin/{name}"
            if fallback_succeeds and name != "podman"
            else "/usr/bin/docker"
            if name == "docker"
            else None
        ),
    )

    if fallback_succeeds:
        assert await environment._build_dockerfile_sif(False) == output
    else:
        with pytest.raises(
            RuntimeError, match="No container builder succeeded"
        ):
            await environment._build_dockerfile_sif(False)
    captured = capsys.readouterr()
    assert not captured.out
    assert (error in captured.err) is not fallback_succeeds
    assert output.with_suffix(".build.log").exists() is not fallback_succeeds
    assert ("switching to Apptainer" in caplog.text) is warning


async def test_marking_a_live_sif_twice_keeps_its_usage_marker(
    tmp_path: Path,
) -> None:
    environment = _environment(tmp_path)
    image = tmp_path / "image.sif"
    image.touch()

    await environment._mark_sif_in_use(image)
    await environment._mark_sif_in_use(image)

    marker = environment._sif_in_use_path(image)
    assert marker.read_text().splitlines() == [environment._sif_use_token]


@pytest.mark.parametrize(
    "selected", ["", "buildah", "podman", "docker", "/opt/bin/podman"]
)
def test_builder_selection(tmp_path, monkeypatch, selected):
    environment = _environment(tmp_path)
    monkeypatch.setenv("URSA_HARBOR_BUILDER", selected)
    monkeypatch.setattr(
        harbor_singularity.shutil,
        "which",
        lambda name: name if name.startswith("/") else f"/usr/bin/{name}",
    )
    assert environment._builders() == (
        [selected if selected.startswith("/") else f"/usr/bin/{selected}"]
        if selected
        else ["/usr/bin/buildah", "/usr/bin/podman", "/usr/bin/docker"]
    )


@pytest.mark.parametrize(
    "selected", ["unknown", "podman --remote", "missing/buildah"]
)
def test_invalid_builder_does_not_fall_back(tmp_path, monkeypatch, selected):
    environment = _environment(tmp_path)
    monkeypatch.setenv("URSA_HARBOR_BUILDER", selected)
    monkeypatch.setattr(harbor_singularity.shutil, "which", lambda name: None)
    with pytest.raises((ValueError, RuntimeError), match="URSA_HARBOR_BUILDER"):
        environment._builders()


async def test_selected_builder_failure_does_not_try_other_builders(
    tmp_path, monkeypatch
):
    environment = _environment(tmp_path)
    monkeypatch.setenv("URSA_HARBOR_BUILDER", "podman")
    monkeypatch.setattr(
        harbor_singularity.shutil, "which", lambda name: f"/bin/{name}"
    )
    monkeypatch.setattr(
        environment, "_is_valid_sif", AsyncMock(return_value=False)
    )
    build = AsyncMock(side_effect=RuntimeError("build failed"))
    monkeypatch.setattr(environment, "_build_with", build)
    with pytest.raises(RuntimeError, match="build failed"):
        await environment._build_dockerfile_sif(False)
    assert build.await_count == 1
    assert build.call_args.args[0] == "/bin/podman"


def test_proxied_builder_selection_excludes_docker(tmp_path, monkeypatch):
    environment = _environment(
        tmp_path, upstream_proxy="socks5h://localhost:1080"
    )
    monkeypatch.delenv("URSA_HARBOR_BUILDER", raising=False)
    monkeypatch.setattr(
        harbor_singularity.shutil, "which", lambda name: f"/bin/{name}"
    )
    assert environment._builders() == ["/bin/buildah", "/bin/podman"]
    monkeypatch.setenv("URSA_HARBOR_BUILDER", "docker")
    with pytest.raises(ValueError, match="Docker daemon"):
        environment._builders()


@pytest.mark.parametrize("operation", ["buildah", "podman", "pull"])
@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
async def test_build_and_pull_proxy_lifecycle(
    tmp_path, monkeypatch, operation, outcome
):
    monkeypatch.setattr(
        harbor_singularity.network_proxy.SocksProxy,
        "wait_until_ready",
        AsyncMock(),
    )
    environment = _environment(
        tmp_path,
        network_mode=NetworkMode.NO_NETWORK,
        separate_verifier=True,
        upstream_proxy="socks5h://user:secret@localhost:1080",
    )
    environment._image_cache_dir = tmp_path / "images"
    monkeypatch.setenv("URSA_HARBOR_BUILDER", operation)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(
        harbor_singularity.shutil, "which", lambda name: f"/bin/{name}"
    )
    monkeypatch.setattr(
        environment,
        "_is_valid_sif",
        AsyncMock(side_effect=lambda path: path.is_file()),
    )
    commands, endpoint = [], None

    async def run(*command, env=None, **kwargs):
        nonlocal endpoint
        assert env["NO_PROXY"] == env["no_proxy"] == "localhost,127.0.0.1,::1"
        assert "URSA_HARBOR_UPSTREAM_PROXY" not in env
        assert "secret" not in env["HTTPS_PROXY"]
        endpoint = harbor_singularity.network_proxy.destination(
            "http://" + env["HTTP_PROXY"].split("@", 1)[1]
        )
        _reader, writer = await asyncio.open_connection(*endpoint)
        writer.close()
        await writer.wait_closed()
        commands.append(command)
        if "--tag" in command:
            assert (
                "--network=host" in command and "--http-proxy=true" in command
            )
        if command[0] == "/bin/podman":
            assert command[1] == "--remote=false"
        if "--tag" in command or command[1] == "pull":
            if outcome == "failure":
                raise RuntimeError("build failed")
            if outcome == "cancelled":
                raise asyncio.CancelledError
        if command[0] == environment._runtime_path:
            target = command[-2] if operation == "pull" else command[2]
            Path(target).write_bytes(b"sif")

    monkeypatch.setattr(environment, "_run", run)
    build = (
        environment._pull_image_sif("ubuntu:24.04", False)
        if operation == "pull"
        else environment._build_dockerfile_sif(False)
    )
    if outcome == "success":
        assert (await build).read_bytes() == b"sif"
        if operation != "pull":
            assert any("push" in cmd or "save" in cmd for cmd in commands)
    else:
        error = RuntimeError if outcome == "failure" else asyncio.CancelledError
        with pytest.raises(error):
            await build
    if operation != "pull":
        assert any("rmi" in cmd or "rm" in cmd for cmd in commands)
    assert not list(environment._image_cache_dir.glob("*.tmp.sif"))
    assert os.environ["NO_PROXY"] == "*"
    with pytest.raises(OSError):
        await asyncio.open_connection(*endpoint)


async def test_image_pull_cache_reuses_valid_images_and_refreshes_on_request(
    tmp_path, monkeypatch
):
    environment = _environment(tmp_path)
    environment._image_cache_dir = tmp_path / "cache"
    pulls = []

    async def run(*command, env=None):
        if command[1] == "sif":
            if Path(command[-1]).read_bytes() != b"valid sif":
                raise RuntimeError("invalid SIF")
        else:
            assert command[1] == "pull"
            pulls.append(command)
            await asyncio.sleep(0.01)
            Path(command[-2]).write_bytes(b"valid sif")

    monkeypatch.setattr(environment, "_run", run)
    first, second = await asyncio.gather(
        environment._pull_image_sif("ubuntu:24.04", False),
        environment._pull_image_sif("docker://ubuntu:24.04", False),
    )
    assert first == second and len(pulls) == 1
    assert pulls[0][-1] == "docker://ubuntu:24.04"
    assert await environment._pull_image_sif("ubuntu:24.04", True) == first
    assert len(pulls) == 2 and "--disable-cache" in pulls[-1]

    first.write_bytes(b"corrupt sif")
    assert await environment._pull_image_sif("ubuntu:24.04", False) == first
    assert len(pulls) == 3 and first.read_bytes() == b"valid sif"
    assert await environment._pull_image_sif("ubuntu:22.04", False) != first
    monkeypatch.setattr(harbor_singularity.platform, "machine", lambda: "other")
    assert await environment._pull_image_sif("ubuntu:24.04", False) != first
    assert len(pulls) == 5
    assert not list(environment._image_cache_dir.glob("*.tmp.sif"))


@pytest.mark.parametrize("failure", ["download", "invalid", "cancelled"])
async def test_failed_image_refresh_preserves_cache(
    tmp_path, monkeypatch, failure
):
    environment = _environment(tmp_path)
    environment._image_cache_dir = tmp_path / "cache"
    refreshing = False

    async def run(*command, env=None):
        if command[1] == "sif":
            if Path(command[-1]).read_bytes() != b"valid sif":
                raise RuntimeError("invalid SIF")
            return
        Path(command[-2]).write_bytes(
            b"partial" if refreshing else b"valid sif"
        )
        if refreshing and failure == "download":
            raise RuntimeError("download failed")
        if refreshing and failure == "cancelled":
            raise asyncio.CancelledError

    monkeypatch.setattr(environment, "_run", run)
    cached = await environment._pull_image_sif("ubuntu:24.04", False)
    refreshing = True
    error = asyncio.CancelledError if failure == "cancelled" else RuntimeError
    with pytest.raises(error):
        await environment._pull_image_sif("ubuntu:24.04", True)
    assert cached.read_bytes() == b"valid sif"
    assert not list(environment._image_cache_dir.glob("*.tmp.sif"))
    assert await environment._pull_image_sif("ubuntu:24.04", False) == cached


@pytest.mark.parametrize("scenario", ["simple", "missing", "replicas"])
async def test_compose_conversion_assigns_each_service_a_workdir(
    tmp_path: Path, scenario: str
):
    services: dict[str, object] = {
        "main": {"image": "ubuntu:24.04"},
        "helper": {"image": "redis:7"},
    }
    workdirs = {
        "main": (tmp_path / "workdirs" / "main",),
        "helper": (tmp_path / "workdirs" / "helper",),
    }
    if scenario == "missing":
        with pytest.raises(ValueError, match="workdir.*helper"):
            await _convert_compose(
                tmp_path, services, {"main": workdirs["main"]}
            )
        return
    if scenario == "replicas":
        services["main"] = {"image": "ubuntu:24.04", "depends_on": ["helper"]}
        services["helper"] = {"image": "redis:7", "deploy": {"replicas": 2}}
        workdirs["helper"] = (
            tmp_path / "workdirs" / "helper-1",
            tmp_path / "workdirs" / "helper-2",
        )
    for paths in workdirs.values():
        for path in paths:
            path.mkdir(parents=True)
    names, instances = await _convert_compose(tmp_path, services, workdirs)
    options = [item["start"]["options"] for item in instances.values()]
    configured = {
        option.removeprefix("workdir=")
        for values in options
        for option in values
        if option.startswith("workdir=")
    }
    assert configured == {
        str(path) for paths in workdirs.values() for path in paths
    }
    assert all("containall" in values for values in options)
    if scenario == "simple":
        assert len(instances) == 2
        assert not any(key.endswith("-r1") for key in instances)
        return
    assert len(names["helper"]) == len(set(names["helper"])) == 2
    assert all("deploy" not in instance for instance in instances.values())
    assert (
        len(
            next(v for key, v in instances.items() if "main" in key)[
                "depends_on"
            ]
        )
        == 2
    )


@pytest.mark.parametrize("runtime", ["singularity", "apptainer"])
async def test_prepare_compose_project_wires_runtime_workdirs(
    tmp_path: Path, monkeypatch, runtime
):
    environment = _environment(tmp_path, compose=True, fakeroot=None)
    environment._runtime_path = f"/usr/bin/{runtime}"
    environment._prepare_runtime_workdir()
    environment._staging_dir = tmp_path / "staging"
    environment._staging_dir.mkdir()
    environment._agent_layer_path = tmp_path / "agent-layer.img"
    environment._agent_layer_path.touch()
    monkeypatch.setattr(
        harbor_singularity,
        "_host_ca_certificates_pem",
        lambda: "test host CA bundle\n",
    )
    staged_ca_certificates = environment._prepare_host_ca_certificates()
    observed: dict[str, object] = {}

    async def convert(*_args: object, **kwargs: object) -> dict[str, list[str]]:
        observed.update(kwargs)
        return {"main": ["main1"], "helper": ["helper1"]}

    monkeypatch.setattr(
        harbor_singularity, "docker_compose_to_singularity_compose", convert
    )
    await environment._prepare_compose_project(force_build=False)

    assert observed["fakeroot"] is (runtime == "apptainer")
    assert observed["main_agent_layer"] == environment._agent_layer_path
    workdirs = observed["service_workdirs"]
    assert isinstance(workdirs, dict) and set(workdirs) == {"main", "helper"}
    paths = [path for values in workdirs.values() for path in values]
    assert all(path.is_dir() for path in paths)
    assert environment._runtime_workdir_root and all(
        path.is_relative_to(environment._runtime_workdir_root) for path in paths
    )
    assert (
        staged_ca_certificates
        and staged_ca_certificates.read_text() == "test host CA bundle\n"
        and not staged_ca_certificates.stat().st_mode & 0o222
    )
    assert observed["main_environment"] == dict.fromkeys(
        ("CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"),
        "/staging/host-ca-certificates.crt",
    )
    environment._persistent_env["SSL_CERT_FILE"] = "/task/ca-bundle.pem"
    runtime_environment = environment._runtime_environment(None)
    prefix = f"{runtime.upper()}ENV_"
    assert {
        key.removeprefix(prefix): value
        for key, value in runtime_environment.items()
        if key.startswith(prefix)
    } == {
        "SSL_CERT_FILE": "/task/ca-bundle.pem",
        "REQUESTS_CA_BUNDLE": "/staging/host-ca-certificates.crt",
        "CURL_CA_BUNDLE": "/staging/host-ca-certificates.crt",
    }
    environment._cleanup_compose_project()
    environment._cleanup_staging()


async def test_agent_layer_is_read_only_during_seeding_and_below_trial_overlay(
    tmp_path, monkeypatch
):
    environment = _environment(tmp_path)
    _prepare_started_environment(environment, tmp_path)
    environment._agent_layer_path = tmp_path / "agent-layer.img"
    environment._agent_layer_path.touch()
    command = environment._instance_start_command()
    overlays = [
        command[index + 1]
        for index, item in enumerate(command)
        if item == "--overlay"
    ]
    assert overlays == [
        f"{environment._agent_layer_path}:ro",
        str(environment._overlay_path),
    ]
    run = AsyncMock()
    monkeypatch.setattr(environment, "_run", run)
    await environment._seed_harbor_bind_sources()
    seed_command = run.call_args.args
    assert f"{environment._agent_layer_path}:ro" in seed_command
    assert str(environment._overlay_path) not in seed_command
    environment._cleanup_staging()


@pytest.mark.parametrize(
    ("runtime", "apptainer_override", "expected"),
    [
        ("apptainer", True, "apptainer"),
        ("apptainer", False, "singularity"),
        ("singularity", True, "singularity"),
    ],
)
async def test_start_uses_runtime_scratch_and_cleans_up_on_failure(
    tmp_path, monkeypatch, runtime, apptainer_override, expected
):
    environment = _environment(tmp_path)
    environment._runtime_path = f"/usr/bin/{runtime}"
    for name in ("apptainer", "singularity"):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setenv(f"{name.upper()}_TMPDIR", str(directory))
    if not apptainer_override:
        monkeypatch.delenv("APPTAINER_TMPDIR")
    roots = []

    async def fail_seed():
        roots.extend([
            environment._runtime_workdir_root,
            environment._scratch_dir,
        ])
        assert all(root.parent == tmp_path / expected for root in roots)
        raise RuntimeError("seed failed")

    monkeypatch.setattr(
        environment, "_build_main_sif", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(environment, "_seed_harbor_bind_sources", fail_seed)
    with pytest.raises(RuntimeError, match="seed failed"):
        await environment.start(force_build=False)

    assert len(roots) == 2 and all(not root.exists() for root in roots)
    assert environment._runtime_workdir_root is None
    assert environment._scratch_dir is None


@pytest.mark.parametrize("user", [0, "0", "root"])
def test_fakeroot_root_command_does_not_require_setgroups(tmp_path, user):
    environment = _environment(tmp_path, fakeroot=True)
    # Emulate a single-UID namespace: switching supplementary groups fails.
    binary = tmp_path / "su"
    binary.write_text("#!/bin/sh\necho 'su: cannot set groups' >&2\nexit 1\n")
    binary.chmod(0o755)
    command = environment._exec_shell_command(
        "printf ready", str(tmp_path), user, str(tmp_path / "command.pid")
    )
    result = subprocess.run(
        ["bash", "-c", command],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "ready"


async def test_exec_stages_multiline_environment_values(tmp_path, monkeypatch):
    environment = _environment(tmp_path)
    _prepare_started_environment(environment, tmp_path)
    environment._fakeroot = True
    environment._persistent_env["PERSISTENT"] = "persistent\nsecret"
    observed: dict[str, object] = {}

    class Process:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"ok", b""

    async def create_process(*command: str, **kwargs: object) -> Process:
        observed["command"] = command
        observed["env"] = kwargs["env"]
        staged = next(environment._staging.glob("*exec-env"))
        observed["contents"] = staged.read_text()
        observed["mode"] = staged.stat().st_mode & 0o777
        return Process()

    monkeypatch.setattr(
        harbor_singularity.asyncio, "create_subprocess_exec", create_process
    )
    result = await environment._exec_instance(
        "printf ready",
        cwd=None,
        env={"PROMPT": "private line\nsecond line", "SAFE": "value"},
        timeout_sec=None,
        user="taskuser",
    )

    assert result.stdout == "ok"
    command = " ".join(observed["command"])
    assert "private line" not in command
    assert ". /staging/" in command
    assert command.index(". /staging/") < command.index("su taskuser")
    assert observed["contents"] == (
        "export PERSISTENT='persistent\nsecret'\n"
        "export PROMPT='private line\nsecond line'\n"
    )
    assert observed["mode"] == 0o600
    runtime_env = observed["env"]
    assert isinstance(runtime_env, dict)
    assert runtime_env["SINGULARITYENV_SAFE"] == "value"
    assert "SINGULARITYENV_PROMPT" not in runtime_env
    assert "SINGULARITYENV_PERSISTENT" not in runtime_env
    assert not list(environment._staging.glob("*exec-env"))


@pytest.mark.parametrize(
    "runtime,return_code,stdout,stderr,warning",
    [
        (
            "singularity",
            1,
            b"",
            b"E: Could not open lock file (are you root?)",
            True,
        ),
        (
            "singularity",
            1,
            b"This command has to be run under the root user",
            b"",
            True,
        ),
        ("singularity", 1, b"", b"This command requires root privileges", True),
        (
            "singularity",
            1,
            b"",
            b"You need to be root to perform this command",
            True,
        ),
        ("singularity", 0, b"", b"requires root privileges", False),
        ("singularity", 1, b"", b"Connection refused", False),
        ("singularity", 1, b"", b"Permission denied", False),
        ("singularity", 1, b"", b"This command must not run as root", False),
        ("apptainer", 1, b"", b"requires root privileges", False),
    ],
)
async def test_failed_root_commands_suggest_apptainer(
    tmp_path, monkeypatch, caplog, runtime, return_code, stdout, stderr, warning
):
    environment = _environment(tmp_path)
    environment._runtime_path = f"/usr/bin/{runtime}"
    _prepare_started_environment(environment, tmp_path)

    class Process:
        returncode = return_code

        async def communicate(self):
            return stdout, stderr

    monkeypatch.setattr(
        harbor_singularity.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=Process()),
    )
    result = await environment._exec_instance(
        "build-command", cwd=None, env=None, timeout_sec=None, user=None
    )
    assert result.return_code == return_code
    assert result.stdout == stdout.decode()
    assert result.stderr == stderr.decode()
    assert ("switching to Apptainer" in caplog.text) is warning


async def test_directory_transfers_preserve_symlinks(tmp_path, monkeypatch):
    environment = _environment(tmp_path)
    _prepare_started_environment(environment, tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "target").write_text("data")
    (source / "link").symlink_to("target")
    external = tmp_path / "external"
    external.write_text("fixture")
    (source / "external-link").symlink_to("../external")
    commands: list[str] = []

    async def upload_execute(command: str, **_kwargs: object) -> ExecResult:
        commands.append(command)
        if command.startswith("cp -rP"):
            staged = next(environment._staging.glob("*source"))
            assert (staged / "link").is_symlink()
            assert not (staged / "external-link").is_symlink()
            assert (staged / "external-link").read_text() == "fixture"
        return ExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(environment, "exec", upload_execute)
    await environment.upload_dir(source, "/workspace")
    assert any(command.startswith("cp -rP") for command in commands)

    async def download_execute(command: str) -> ExecResult:
        staged = environment._staging / Path(shlex.split(command)[-1]).name
        staged.mkdir()
        os.symlink("/container-only/path", staged / "link")
        return ExecResult(stdout="", stderr="", return_code=0)

    destination = tmp_path / "download"
    await environment._download(
        "/workspace", destination, download_execute, directory=True
    )
    assert (destination / "link").is_symlink()
    assert os.readlink(destination / "link") == "/container-only/path"


@pytest.mark.parametrize(
    "scenario", ["instance-retry", "compose-fallback", "compose-privileged"]
)
async def test_stop_failure_cleanup_contracts(tmp_path, monkeypatch, scenario):
    compose = scenario.startswith("compose")
    environment = _environment(tmp_path, compose=compose)
    environment._prepare_runtime_workdir()
    root = environment._runtime_workdir_root
    environment._instance_started = environment._instance_start_attempted = True

    if compose:
        environment._compose_file = tmp_path / "singularity-compose.yml"
        environment._compose_instances = {"main": ["main"]}
        environment._compose_uses_sudo = scenario == "compose-privileged"
        monkeypatch.setattr(
            environment,
            "_run_compose",
            AsyncMock(side_effect=RuntimeError("compose unavailable")),
        )
        if scenario == "compose-fallback":
            monkeypatch.setattr(
                environment, "_list_instances", AsyncMock(return_value=set())
            )
    else:
        monkeypatch.setattr(
            environment, "_instance_exists", AsyncMock(return_value=True)
        )
        monkeypatch.setattr(
            environment,
            "_run",
            AsyncMock(side_effect=RuntimeError("stop failed")),
        )

    await environment.stop(delete=False)
    preserved = scenario != "compose-fallback"
    assert (environment._runtime_workdir_root is not None) is preserved

    if scenario == "instance-retry":
        assert (
            root is not None and root.exists() and environment._instance_started
        )
        monkeypatch.setattr(environment, "_run", AsyncMock(return_value=None))
        await environment.stop(delete=False)
        assert not root.exists() and environment._runtime_workdir_root is None


async def test_start_lock_rejects_a_concurrent_start(tmp_path):
    environment = _environment(tmp_path)
    async with environment._lifecycle_lock:
        pending = asyncio.create_task(environment.start(force_build=False))
        await asyncio.sleep(0)
        assert not pending.done()
        environment._instance_started = True
    with pytest.raises(RuntimeError, match="already started"):
        await pending


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (b'{"instances": {}}', None),
        (b'{"instances": "bad"}', None),
        (b'{"instances": [1]}', None),
        (b'{"instances": [{}]}', None),
        (b'{"instances": [{"instance": 1}]}', None),
        (b'{"instances": [{"instance": "first", "pid": 1}]}', {"first"}),
    ],
)
def test_instance_list_parser(output: bytes, expected: set[str] | None):
    if expected is None:
        with pytest.raises(
            RuntimeError, match="parse Singularity instance list"
        ):
            DockerfileSingularityEnvironment._parse_instance_list(output)
    else:
        assert (
            DockerfileSingularityEnvironment._parse_instance_list(output)
            == expected
        )


@pytest.mark.parametrize("mode", ["allowlist", "inferred", "public"])
@pytest.mark.parametrize("fail_bridge", [False, True])
async def test_proxy_automatically_routes_and_revokes_phase_access(
    tmp_path, monkeypatch, mode, fail_bridge, mock_proxy_readiness
):
    from harbor.trial.network_policy import (
        add_inference_hosts,
        inference_endpoint_host,
    )

    proxy_root = tmp_path.parent / "net"
    proxy_root.mkdir(exist_ok=True)
    monkeypatch.setenv("URSA_HARBOR_PROXY_TMPDIR", str(proxy_root))

    offline = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    policy = (
        add_inference_hosts(
            offline, [inference_endpoint_host("http://localhost:11434/v1")]
        )
        if mode == "inferred"
        else NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["localhost"]
        )
    )
    if mode == "public":
        policy = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
    environment = _environment(
        tmp_path,
        network_mode=NetworkMode.NO_NETWORK,
        overlay=True,
        upstream_proxy="socks5h://localhost:1080" if mode == "public" else "",
    )
    _prepare_started_environment(environment, tmp_path)
    starts = []
    sockets = []

    async def run(*command, **kwargs):
        if "start" in command:
            starts.append(command)

    async def stop(*, warn):
        environment._instance_started = False
        environment._instance_start_attempted = False
        return True

    async def bridge():
        path = Path(environment._proxy_temp.name) / "host.sock"
        assert path.parent.parent == proxy_root
        assert path.is_socket()
        sockets.append(path)
        if fail_bridge:
            raise RuntimeError("bridge unavailable")

    monkeypatch.setattr(environment, "_run", run)
    monkeypatch.setattr(environment, "_stop_instance", stop)
    monkeypatch.setattr(environment, "_start_proxy_bridge", bridge)
    try:
        if fail_bridge:
            with pytest.raises(RuntimeError, match="bridge unavailable"):
                await environment.set_network_policy(policy)
        else:
            await environment.set_network_policy(policy)
            assert environment.network_policy == policy
            await environment.set_network_policy(offline)
        assert sockets and not sockets[0].exists()
        assert environment.network_policy == offline
        assert environment._proxy_stack is None
        start = starts[0]
        assert "--userns" in start and "--fakeroot" not in start
        assert _option_value(start, "--network") == "none"
        assert any(":/run/ursa-proxy:ro" in arg for arg in start)
        assert not any(":/run/ursa-proxy:" in arg for arg in starts[-1])
    finally:
        directory = Path(environment._proxy_temp.name)
        await environment.stop(True)
        assert not directory.exists()


@pytest.mark.parametrize("ready", [True, False])
async def test_proxy_bridge_environment_and_startup_failure(
    tmp_path, monkeypatch, ready
):
    environment = _environment(tmp_path)
    environment._runtime_path = "/usr/bin/apptainer"
    environment._instance_started = True
    policy = NetworkPolicy(
        network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["localhost"]
    )
    await environment._prepare_network_proxy(policy)
    process = Mock(returncode=None if ready else 1)
    process.stdout = asyncio.StreamReader()
    process.stdout.feed_data(b'{"port": 12345}\n' if ready else b"")
    process.stdout.feed_eof()
    spawn = AsyncMock(return_value=process)
    terminate = AsyncMock()
    monkeypatch.setenv("UV_FIND_LINKS", "https://mirror.example/wheels/")
    monkeypatch.setenv("UV_CONCURRENT_DOWNLOADS", "4")
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "120")
    monkeypatch.setenv("UV_HTTP_RETRIES", "5")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(environment, "_terminate_host_process", terminate)
    try:
        if ready:
            await environment._start_proxy_bridge()
            env = environment._runtime_environment({
                "NO_PROXY": "*",
                "http_proxy": "invalid",
                "PIP_NO_INDEX": "0",
            })
            assert (
                env["APPTAINERENV_UV_FIND_LINKS"]
                == "https://mirror.example/wheels/"
            )
            assert env["APPTAINERENV_PIP_NO_INDEX"] == "0"
            for name, value in {
                "UV_CONCURRENT_DOWNLOADS": "4",
                "UV_HTTP_TIMEOUT": "120",
                "UV_HTTP_RETRIES": "5",
            }.items():
                assert env[f"APPTAINERENV_{name}"] == value
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                assert env[f"APPTAINERENV_{key}"] == "http://127.0.0.1:12345"
                assert (
                    env[f"APPTAINERENV_{key.lower()}"]
                    == "http://127.0.0.1:12345"
                )
            assert (
                env["APPTAINERENV_NO_PROXY"]
                == env["APPTAINERENV_no_proxy"]
                == "localhost,localhost.,127.0.0.1,::1"
            )
            process.returncode = 1
            with pytest.raises(RuntimeError, match="bridge exited"):
                await environment.exec("true")
        else:
            with pytest.raises(
                RuntimeError, match="Could not start network proxy bridge"
            ):
                await environment._start_proxy_bridge()
            assert not environment._proxy_env
    finally:
        directory = Path(environment._proxy_temp.name)
        await environment._cleanup_runtime_resources()
        terminate.assert_awaited_once_with(process)
        assert not directory.exists()
        assert not environment._proxy_env


async def test_proxy_python_prefix_mount(tmp_path, monkeypatch):
    environment = _environment(tmp_path)
    prefix = tmp_path / "portable python"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin/python3").touch()
    monkeypatch.setenv("URSA_HARBOR_PROXY_PYTHON_PREFIX", str(prefix))
    await environment._prepare_network_proxy(
        NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["localhost"]
        )
    )
    try:
        assert environment._proxy_bind().split(",")[-1] == (
            f"{prefix}:/run/ursa-proxy/python:ro"
        )
        monkeypatch.setenv("URSA_HARBOR_PROXY_PYTHON_PREFIX", str(tmp_path))
        with pytest.raises(ValueError, match="must contain bin/python3"):
            environment._proxy_bind()
    finally:
        await environment._cleanup_runtime_resources()


@pytest.mark.parametrize("host", ["10.0.0.0/8", "::1/128"])
def test_allowlist_rejects_unsupported_cidrs(tmp_path, host):
    with pytest.raises(ValueError, match="CIDR"):
        _environment(
            tmp_path, network_mode=NetworkMode.ALLOWLIST, allowed_hosts=(host,)
        )


def test_allowlist_rejects_compose_sidecars(tmp_path):
    with pytest.raises(ValueError, match="restricted Harbor network phase"):
        _environment(tmp_path, compose=True, network_mode=NetworkMode.ALLOWLIST)


def test_public_socks_rejects_compose_sidecars(tmp_path):
    with pytest.raises(ValueError, match="sidecar networking.*SOCKS"):
        _environment(
            tmp_path, compose=True, upstream_proxy="socks5h://localhost:1080"
        )


@pytest.mark.parametrize("public", [False, True])
async def test_compose_proxy_mount_is_removed_when_policy_changes(
    tmp_path, public, mock_proxy_readiness
):
    environment = _environment(
        tmp_path,
        upstream_proxy="socks5h://localhost:1080" if public else "",
    )
    compose = tmp_path / "compose.yml"
    compose.write_text(
        "instances:\n  main:\n    start:\n      options: [containall]\n"
    )
    environment._compose_file = compose
    policy = NetworkPolicy(
        network_mode=NetworkMode.PUBLIC if public else NetworkMode.ALLOWLIST,
        allowed_hosts=[] if public else ["localhost"],
    )
    try:
        await environment._prepare_network_proxy(policy)
        environment._set_compose_network_policy(policy)
        instance = yaml.safe_load(compose.read_text())["instances"]["main"]
        assert instance["network"]["type"] == "none"
        assert "userns" in instance["start"]["options"]
        assert any(
            ":/run/ursa-proxy:ro" in option
            for option in instance["start"]["options"]
        )
        environment._set_compose_network_policy(
            NetworkPolicy(
                network_mode=NetworkMode.NO_NETWORK
                if public
                else NetworkMode.PUBLIC
            )
        )
        instance = yaml.safe_load(compose.read_text())["instances"]["main"]
        assert instance["start"]["options"] == (
            ["containall", "userns"] if public else ["containall"]
        )
        assert instance["network"] == (
            {"allocate_ip": False, "enable": True, "type": "none"}
            if public
            else {"allocate_ip": True, "enable": True}
        )
    finally:
        await environment._cleanup_runtime_resources()


@pytest.mark.parametrize("public", [False, True])
async def test_model_forwards_are_scoped_to_policy_and_preserve_url_identity(
    tmp_path, monkeypatch, public, mock_proxy_readiness
):
    environment = _environment(
        tmp_path,
        network_mode=NetworkMode.PUBLIC if public else NetworkMode.ALLOWLIST,
        allowed_hosts=() if public else ("localhost", "127.0.0.1", "::1"),
        upstream_proxy="socks5h://localhost:1080" if public else "",
    )
    policy = environment.network_policy
    launch = AsyncMock(
        side_effect=[(12345, Mock()), (12346, Mock()), (12347, Mock())]
    )
    monkeypatch.setattr(environment, "_launch_proxy_bridge", launch)
    try:
        await environment._prepare_network_proxy(policy)
        await environment._start_proxy_bridge()
        url = "https://localhost:8000/v1?mode=test"
        assert (
            await environment._forward_model_url(url)
            == "https://localhost:12346/v1?mode=test"
        )
        assert (
            await environment._forward_model_url(url)
            == "https://localhost:12346/v1?mode=test"
        )
        assert (
            await environment._forward_model_url("https://[::1]:8443/v1")
            == "https://[::1]:12347/v1"
        )
        assert (
            await environment._forward_model_url("https://api.example/v1")
            == "https://api.example/v1"
        )
        assert launch.await_count == 3
        assert launch.await_args_list[1].kwargs == {
            "target": "localhost:8000",
            "host": "127.0.0.1",
        }
        assert launch.await_args_list[2].kwargs == {
            "target": "[::1]:8443",
            "host": "::1",
        }
        if not public:
            with pytest.raises(ValueError, match="not allowlisted"):
                await environment._forward_model_url("http://127.0.0.2:8080/v1")
        await environment._stop_network_proxy()
        assert not environment._model_forwards
        assert await environment._forward_model_url(url) == url
    finally:
        await environment._cleanup_runtime_resources()


@pytest.mark.parametrize(
    "override",
    [None, "socks5h://flag:secret@127.0.0.1:1081", ""],
    ids=["environment", "explicit", "disabled"],
)
@pytest.mark.parametrize("mode", list(NetworkMode))
async def test_upstream_socks_stays_on_host_and_explicit_setting_wins(
    tmp_path, monkeypatch, override, mode, mock_proxy_readiness
):
    upstream = "socks5h://environment:secret@127.0.0.1:1080"
    monkeypatch.setenv("URSA_HARBOR_UPSTREAM_PROXY", upstream)
    environment = _environment(
        tmp_path,
        upstream_proxy=override,
        network_mode=mode,
        allowed_hosts=("example.com",) if mode == NetworkMode.ALLOWLIST else (),
    )
    expected = upstream if override is None else override
    host_server = Mock(wraps=harbor_singularity.network_proxy.host_server)
    monkeypatch.setattr(
        harbor_singularity.network_proxy, "host_server", host_server
    )
    try:
        await environment._prepare_network_proxy(environment.network_policy)
        if mode == NetworkMode.ALLOWLIST or (
            mode == NetworkMode.PUBLIC and expected
        ):
            assert host_server.call_args.kwargs == {
                "upstream_proxy": expected,
                "local_targets": environment._model_forwards.keys(),
                "allowed_hosts": None
                if mode == NetworkMode.PUBLIC
                else ["example.com"],
            }
        else:
            host_server.assert_not_called()
            assert environment._proxy_stack is None
        args = environment._isolated_runtime_args(tmp_path)
        assert ("--network" in args) == (
            mode != NetworkMode.PUBLIC or bool(expected)
        )
        runtime_env = environment._runtime_environment(None)
        assert "URSA_HARBOR_UPSTREAM_PROXY" not in runtime_env
        assert not any("secret@" in value for value in runtime_env.values())
    finally:
        await environment._cleanup_runtime_resources()
