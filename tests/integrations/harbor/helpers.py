"""Build local trial directories for Singularity adapter tests."""

import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from harbor.models.task.config import (
    EnvironmentConfig,
    NetworkMode,
    NetworkPolicy,
)
from harbor.models.trial.paths import TrialPaths

from ursa.integrations.harbor.singularity import (
    DockerfileSingularityEnvironment,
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


def use_gnu_cp(tmp_path, monkeypatch):
    # Publishing and pinning layers use GNU cp's sparse/reflink options.
    if sys.platform != "linux":
        if not (gnu_cp := shutil.which("gcp")):
            pytest.skip("Layer publication requires GNU cp")
        (tmp_path / "cp").symlink_to(gnu_cp)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
