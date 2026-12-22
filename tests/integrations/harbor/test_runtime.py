"""Exercise Singularity builds and trials without a container runtime."""

import asyncio
import os
import shlex
import subprocess
import sys
from contextlib import asynccontextmanager

import pytest
import yaml

from tests.integrations.harbor.helpers import _environment, use_gnu_cp
from ursa.integrations.harbor.singularity import (
    DockerfileSingularityEnvironment,
    docker_compose_to_singularity_compose,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX runtime")


async def test_compose_overrides_and_runtime_mounts(tmp_path, monkeypatch):
    base = tmp_path / "compose.yml"
    base.write_text("""
services:
  main:
    image: app
    volumes: [./input:/data, ./work:/work]
    env_file:
      - defaults.env
      - {path: local.env, required: false}
    environment: {MODE: service}
    command: [run, "case one"]
  queue:
    image: redis
    deploy: {replicas: 2}
    ports: ["8080:80", {published: 8081, target: 81}]
""")
    (tmp_path / "defaults.env").write_text(
        "# job settings\nexport MODE=file\nLABEL='cost $5'\n"
        'HOST_VALUE\nTITLE="Run one"\nCOUNT=3 # trials\n'
    )
    monkeypatch.setenv("HOST_VALUE", "from host")
    overrides = tmp_path / "user" / "override.yml"
    overrides.parent.mkdir()
    overrides.write_text("""
services:
  main:
    depends_on:
      queue: {condition: service_started}
    volumes:
      - {type: bind, source: ./custom, target: /data}
      - ./results:/out
""")

    async def resolve(name, service):
        return service["image"]

    output = tmp_path / "project" / "singularity-compose.yml"
    names = await docker_compose_to_singularity_compose(
        [base, overrides],
        output,
        identity="test",
        image_resolver=resolve,
        staging_dir=tmp_path,
        main_environment={"MODE": "runtime"},
        main_mounts=[{"type": "bind", "source": "/trial", "target": "/work"}],
        main_agent_layer=tmp_path / "agent.img",
        main_overlay=tmp_path / "trial.img",
        fakeroot=False,
    )
    instances = yaml.safe_load(output.read_text())["instances"]
    main = next(item for item in instances.values() if item["image"] == "app")
    (queue_key,) = main["depends_on"]
    queue = instances[queue_key]
    assert queue["image"] == "redis"
    assert queue["ports"] == ["8080:80", "8081:81"]
    assert len(names["queue"]) == queue["deploy"]["replicas"] == 2
    assert shlex.split(main["start"]["args"]) == ["run", "case one"]
    assert [
        opt for opt in main["start"]["options"] if opt.startswith("overlay=")
    ] == [
        f"overlay={tmp_path}/agent.img:ro",
        f"overlay={tmp_path}/trial.img",
    ]
    assert "writable-tmpfs" in queue["start"]["options"]

    mounts = {
        target: source
        for source, target in (v.split(":") for v in main["volumes"])
    }
    assert len(mounts) == len(main["volumes"])
    assert mounts["/work"] == "/trial"
    assert mounts["/data"] == str(overrides.parent / "custom")
    assert mounts["/out"] == str(overrides.parent / "results")
    # Source the generated environment just as the runtime would.
    script = mounts["/.singularity.d/env/91-ursa-compose.sh"]
    values = subprocess.check_output(
        [
            "sh",
            "-c",
            '. "$1"; printf "%s\\n" "$MODE" "$LABEL" "$HOST_VALUE" "$TITLE" "$COUNT"',
            "sh",
            script,
        ],
        text=True,
    )
    assert values.splitlines() == [
        "runtime",
        "cost $5",
        "from host",
        "Run one",
        "3",
    ]


@pytest.fixture
def image_tools(tmp_path, monkeypatch):
    """Stand in for external tools, keeping the actual build cache and locks."""
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("URSA_HARBOR_SIF_CACHE", str(tmp_path / "images"))
    monkeypatch.setenv("URSA_HARBOR_BUILDER", "buildah")
    monkeypatch.delenv("URSA_HARBOR_UPSTREAM_PROXY", raising=False)
    log = tmp_path / "commands"
    monkeypatch.setenv("COMMAND_LOG", str(log))
    for name, script in {
        "buildah": 'echo "$@" >> "$COMMAND_LOG"',
        "apptainer": """
echo "$@" >> "$COMMAND_LOG"
case "$1" in
  pull) echo image > "${@: -2:1}" ;;
  build) echo image > "$2" ;;
  overlay) touch "${@: -1}" ;;
  instance)
    case "$2" in
      start) echo "${@: -1}" > "$COMMAND_LOG.instance" ;;
      list) printf '{"instances":[{"instance":"%s"}]}' "$(cat "$COMMAND_LOG.instance")" ;;
      stop) rm "$COMMAND_LOG.instance" ;;
    esac ;;
esac
""",
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/bash\nset -e\n" + script)
        path.chmod(0o755)
    return log


async def test_prebuild_deduplicates_and_invalidates_by_build_inputs(
    tmp_path, image_tools
):
    env = _environment(tmp_path)
    env._runtime_path = None
    context = env.environment_dir / "app"
    context.mkdir()
    (context / ".dockerignore").write_text("*.log\n")
    (context / "current").symlink_to("version-1")
    dockerfile = env.environment_dir / "Buildfile"
    dockerfile.write_text("FROM scratch AS worker\n")
    (env.environment_dir / "docker-compose.yaml").write_text("""
services:
  main:
    build: &app
      context: ./app
      dockerfile: ../Buildfile
      target: worker
      args: {MODE: release}
  worker: {build: *app}
  db: {image: redis:7}
  replica: {image: "docker://redis:7"}
""")
    first, second = await asyncio.gather(env.build_sifs(), env.build_sifs())
    assert first == second and len(first) == 2
    assert all(image.stat().st_size for image in first)
    commands = image_tools.read_text().splitlines()
    builds = [line for line in commands if "--tag" in line]
    assert len(builds) == 1
    assert (
        "--target worker" in builds[0]
        and "--build-arg MODE=release" in builds[0]
    )
    assert sum(line.startswith("pull ") for line in commands) == 1

    (context / "build.log").write_text("temporary output")
    assert await env.build_sifs() == first
    (context / "current").unlink()
    (context / "current").symlink_to("version-2")
    changed, db = await env.build_sifs()
    assert changed != first[0] and db == first[1]
    dockerfile.write_text("FROM alpine AS worker\n")
    assert (await env.build_sifs())[0] != changed


async def test_compose_services_and_artifact_collection(
    tmp_path, monkeypatch, image_tools
):
    env = _environment(tmp_path, overlay=True, fakeroot=True)
    env._runtime_path = None
    (env.environment_dir / "helper").mkdir()
    (env.environment_dir / "helper/Dockerfile").write_text("FROM scratch\n")
    (env.environment_dir / "docker-compose.yaml").write_text("""
services:
  main: {image: alpine}
  worker: {build: ./helper}
  cache: {image: redis}
""")
    # singularity-compose assigns addresses and leaves a hosts file for
    # the adapter to extend with Docker service names.
    compose = tmp_path / "singularity-compose"
    compose.write_text(f"""#!{sys.executable}
import os, sys, yaml
from pathlib import Path

with open(os.environ["COMMAND_LOG"], "a") as log:
    print(*sys.argv[1:], file=log)
if "up" in sys.argv:
    project = yaml.safe_load(Path(sys.argv[sys.argv.index("--file")+1]).read_text())
    with open("etc.hosts", "w") as hosts:
        for index, name in enumerate(project["instances"], 1):
            print(f"10.1.0.{{index}} {{name}}1", file=hosts)
""")
    compose.chmod(0o755)
    images = await env.build_sifs()
    assert len(images) == 3
    await env.start(force_build=False)
    try:
        project = env._compose_project_dir
        lines = (project / "etc.hosts").read_text().splitlines()
        hosts = {name: ip for ip, name in (line.split() for line in lines)}
        for service in ("worker", "cache", "main"):
            assert hosts[service] == hosts[env._compose_instances[service][0]]
        assert all(env._sif_in_use_path(image).exists() for image in images)

        # Run the adapter's shell commands against temporary storage.
        with monkeypatch.context() as local:
            _local_shell(env, tmp_path, local)
            artifacts = tmp_path / "worker results"
            result = await env.service_exec(
                'mkdir -p "worker results/sub" && printf "%s" "$INSTANCE" > "worker results/sub/report"',
                service="worker",
                cwd=str(tmp_path),
            )
            assert result.return_code == 0, result.stderr
            report = tmp_path / "download" / "report"
            await env.service_download_file(
                str(artifacts / "sub/report"), report, service="worker"
            )
            worker = env._compose_instances["worker"][0]
            assert report.read_text() == worker
            await env.service_download_dir(
                str(artifacts), report.parent, service="worker"
            )
            assert (report.parent / "sub/report").read_text() == worker
        await env.stop_service("worker")
        assert any(
            "stop" in line and worker in line
            for line in image_tools.read_text().splitlines()
        )
    finally:
        await env.stop(delete=True)
    assert not project.exists()
    assert all(
        image.exists() and not env._sif_in_use_path(image).exists()
        for image in images
    )


def _local_shell(env, tmp_path, monkeypatch):
    """Translate the instance and bind arguments for local shell commands."""
    runtime = tmp_path / "local-runtime"
    runtime.write_text(r"""#!/bin/bash
set -eu
while [[ "$1" != instance://* ]]; do shift; done
export INSTANCE="${1#instance://}"
shift
command="${@: -1}"
command="${command//\/staging\//$LOCAL_STAGING/}"
command="${command//\/workspace/$LOCAL_WORKSPACE}"
exec bash -c "$command"
""")
    runtime.chmod(0o755)
    monkeypatch.setattr(env, "_runtime_path", str(runtime))
    monkeypatch.setenv("LOCAL_STAGING", str(env._staging))
    monkeypatch.setenv("LOCAL_WORKSPACE", str(tmp_path / "workspace"))


@asynccontextmanager
async def _running_instance(tmp_path, monkeypatch):
    env = _environment(tmp_path, workdir=None)
    env._runtime_path = None
    await env.start(force_build=False)
    try:
        with monkeypatch.context() as local:
            _local_shell(env, tmp_path, local)
            yield env
    finally:
        await env.stop(delete=True)


async def test_instance_round_trip_and_cleanup(
    tmp_path, image_tools, monkeypatch
):
    DockerfileSingularityEnvironment.preflight()
    async with _running_instance(tmp_path, monkeypatch) as env:
        image = env._sif_path
        source = tmp_path / "sample data"
        source.write_bytes(b"binary\x00sample")
        await env.upload_file(source, "input file")
        output = tmp_path / "output"
        await env.download_file("input file", output)
        assert output.read_bytes() == source.read_bytes()

        shared = tmp_path / "shared"
        shared.mkdir()
        (shared / "data").write_text("shared input")
        task = tmp_path / "task"
        task.mkdir()
        (task / "inputs").symlink_to("../shared")
        (task / "file").symlink_to("../sample data")
        (task / "absolute").symlink_to("/container-only/path")
        (task / "result").write_text("done")
        (task / "latest").symlink_to("result")
        await env.upload_dir(task, "job")
        collected = tmp_path / "collected"
        await env.download_dir("job", collected)
        assert (collected / "inputs/data").read_text() == "shared input"
        assert (collected / "file").read_bytes() == source.read_bytes()
        assert not (collected / "file").is_symlink()
        assert os.readlink(collected / "absolute") == "/container-only/path"
        assert (collected / "latest").is_symlink()
        assert (collected / "latest").read_text() == "done"
        assert not list(env._staging.glob("harbor-transfer-*"))
    assert not image_tools.with_suffix(".instance").exists()
    assert image.is_file() and not env._sif_in_use_path(image).exists()


@pytest.mark.parametrize("interrupt", ["timeout", "cancel"])
async def test_interrupted_command_releases_process_and_keeps_trial_usable(
    tmp_path, monkeypatch, image_tools, interrupt
):
    async with _running_instance(tmp_path, monkeypatch) as env:
        pid = tmp_path / "workspace" / "pid"
        command = "echo $$ > pid && echo working && exec sleep 60"
        if interrupt == "timeout":
            result = await env.exec(command, timeout_sec=1)
            assert result.return_code == 124
            assert result.stdout.strip() == "working"
        else:
            await _cancel_when_running(env.exec(command), pid)

        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
        assert (await env.exec("echo ready")).stdout.strip() == "ready"


async def test_trial_pins_and_releases_prebuilt_agent(
    tmp_path, monkeypatch, image_tools
):
    from harbor.agents.installed.goose import Goose

    from ursa.integrations.harbor.agent_layers import build_agent_layer

    use_gnu_cp(tmp_path, monkeypatch)
    env = _environment(tmp_path, agent="goose", overlay=True, fakeroot=True)
    env._runtime_path = None

    async def install(self, environment):
        environment._overlay_path.write_bytes(b"installed agent")

    monkeypatch.setattr(Goose, "setup", install)
    layer = await build_agent_layer(env, "goose")
    await env.start(force_build=False)
    try:
        pinned = env._agent_layer_path
        assert not pinned.samefile(layer)
        assert pinned.read_bytes() == b"installed agent"
        assert f"{pinned}:ro" in image_tools.read_text()
    finally:
        await env.stop(delete=True)
    assert not pinned.exists()
    assert layer.read_bytes() == b"installed agent"


@pytest.mark.parametrize("failure", ["download", "invalid", "cancelled"])
async def test_failed_image_refresh_preserves_cache(
    tmp_path, image_tools, failure, monkeypatch
):
    monkeypatch.setenv("PULL_FAILURE", failure)
    env = _environment(tmp_path, compose=True)
    env._runtime_path = None
    (cached,) = await env.build_sifs()
    content = cached.read_bytes()
    runtime = tmp_path / "apptainer"
    runtime.write_text("""#!/bin/bash
case "$1" in
    sif) grep -q image "${@: -1}" ;;
    pull)
        echo incomplete > "${@: -2:1}"
        echo $$ > "$COMMAND_LOG.pid"
        case "$PULL_FAILURE" in
            download) echo 'registry unavailable' >&2; exit 1 ;;
            cancelled) exec sleep 60 ;;
        esac ;;
esac
""")
    if failure == "cancelled":
        pid = image_tools.with_suffix(".pid")
        await _cancel_when_running(env.build_sifs(force_build=True), pid)
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
    else:
        reason = (
            "registry unavailable" if failure == "download" else "valid SIF"
        )
        with pytest.raises(RuntimeError, match=reason):
            await env.build_sifs(force_build=True)
    assert await env.build_sifs() == [cached]
    assert cached.read_bytes() == content
    assert not list(cached.parent.glob("*.tmp.sif"))


async def _cancel_when_running(operation, pid):
    process = asyncio.create_task(operation)
    try:
        async with asyncio.timeout(10):
            while not pid.exists() or not pid.read_text().strip():
                if process.done():
                    await process
                    pytest.fail("Process exited before cancellation")
                await asyncio.sleep(0.01)
    finally:
        process.cancel()
        await asyncio.gather(process, return_exceptions=True)
    assert process.cancelled()
