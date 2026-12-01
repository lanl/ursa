"""Integration coverage for self-management against an isolated uv store."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


def _run(
    argv: list[str | Path], *, env: dict[str, str]
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(value) for value in argv],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.slow
def test_self_commands_with_real_isolated_uv(tmp_path):
    """Exercise uv itself without reading or writing the user's tool store."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")

    repository = Path(__file__).resolve().parents[2]
    tool_dir = tmp_path / "tools"
    bin_dir = tmp_path / "bin"
    env = {
        **os.environ,
        "UV_TOOL_DIR": str(tool_dir),
        "UV_TOOL_BIN_DIR": str(bin_dir),
        "UV_PYTHON_DOWNLOADS": "never",
    }

    _run(
        [uv, "tool", "install", repository, "--python", sys.executable],
        env=env,
    )
    ursa = bin_dir / ("ursa.exe" if os.name == "nt" else "ursa")

    status = _run([ursa, "self", "status"], env=env).stdout
    assert re.search(r"^Version: .+", status, re.MULTILINE)
    assert re.search(r"^Repository: .+", status, re.MULTILINE)
    assert re.search(r"^Python: \d+\.\d+\.\d+ \([^)]+\)$", status, re.MULTILINE)
    assert re.search(r"^Python path: .+", status, re.MULTILINE)
    assert re.search(r"^Extras: none$", status, re.MULTILINE)
    assert re.search(r"^Additional packages: none$", status, re.MULTILINE)

    _run([ursa, "self", "update"], env=env)
    updated_status = _run([ursa, "self", "status"], env=env).stdout
    assert re.search(
        r"^Additional packages: none$", updated_status, re.MULTILINE
    )

    _run([ursa, "self", "modify", "--with", "pytest"], env=env)
    modified_status = _run([ursa, "self", "status"], env=env).stdout
    if os.name != "nt":
        assert re.search(
            r"^Additional packages: pytest$", modified_status, re.MULTILINE
        )

    _run([ursa, "self", "modify", "--clean"], env=env)
    cleaned_status = _run([ursa, "self", "status"], env=env).stdout
    assert re.search(
        r"^Additional packages: none$", cleaned_status, re.MULTILINE
    )


@pytest.mark.slow
@pytest.mark.parametrize("mailbox", [False, True])
def test_patched_source_survives_real_uv_reinstalls(tmp_path, mailbox):
    """Use the real command implementation in a small, isolated tool package."""
    uv = shutil.which("uv")
    if uv is None or shutil.which("git") is None:
        pytest.skip("uv and git are required")

    repository = tmp_path / "local repo"
    cli = repository / "ursa" / "cli"
    cli.mkdir(parents=True)
    (cli.parent / "__init__.py").touch()
    (cli / "__init__.py").write_text(
        "from jsonargparse import ArgumentParser\n"
        "from .self import add_self_subcommands\n"
        "def main():\n"
        "    parser = ArgumentParser()\n"
        "    add_self_subcommands(parser.add_subcommands(required=True))\n"
        "    cfg = parser.parse_args()['self']\n"
        "    command = cfg[cfg.subcommand].as_dict()\n"
        "    command.pop('action')(**command)\n"
    )
    source = (
        Path(__file__).resolve().parents[2] / "src" / "ursa" / "cli" / "self.py"
    )
    shutil.copyfile(source, cli / "self.py")
    (repository / "pyproject.toml").write_text(
        '[project]\nname = "ursa-ai"\nversion = "0.0.0"\n'
        'dependencies = ["jsonargparse>=4.45.0"]\n'
        '[project.scripts]\nursa = "ursa.cli:main"\n'
        "[project.optional-dependencies]\ntest-extra = []\n"
        '[build-system]\nrequires = ["setuptools"]\n'
        'build-backend = "setuptools.build_meta"\n'
    )
    tool_dir = tmp_path / "tools"
    bin_dir = tmp_path / "bin"
    env = {
        **os.environ,
        "UV_TOOL_DIR": str(tool_dir),
        "UV_TOOL_BIN_DIR": str(bin_dir),
        "UV_PYTHON_DOWNLOADS": "never",
    }
    git = [
        "git",
        "-C",
        repository,
        "-c",
        "user.name=URSA tests",
        "-c",
        "user.email=ursa@example.test",
        "-c",
        "commit.gpgsign=false",
    ]
    _run([*git, "init", "-b", "main"], env=env)
    _run([*git, "config", "core.autocrlf", "false"], env=env)
    _run([*git, "add", "."], env=env)
    _run([*git, "commit", "-m", "Base"], env=env)
    original_source = (cli / "self.py").read_text()
    (cli / "self.py").write_text(
        original_source.replace(
            'print(f"Version: {installed}")',
            'print(f"Patched version: {installed}")',
        )
    )
    patch = tmp_path / "change.patch"
    if mailbox:
        _run([*git, "checkout", "-b", "patch-series"], env=env)
        _run([*git, "commit", "-am", "Change the version label"], env=env)
        patch.write_bytes(
            _run(
                [
                    *git,
                    "format-patch",
                    "--cover-letter",
                    "--stdout",
                    "--base=main",
                    "main..patch-series",
                ],
                env=env,
            ).stdout.encode()
        )
        _run([*git, "checkout", "main"], env=env)
    else:
        patch.write_bytes(_run([*git, "diff"], env=env).stdout.encode())
        (cli / "self.py").write_text(original_source)

    _run(
        [uv, "tool", "install", repository, "--python", sys.executable], env=env
    )
    ursa = bin_dir / ("ursa.exe" if os.name == "nt" else "ursa")
    _run(
        [ursa, "self", "modify", "--git-repo", repository, "--ref", "main"],
        env=env,
    )
    receipt = tool_dir / "ursa-ai" / "uv-receipt.toml"
    assert (
        "directory"
        in tomllib.loads(receipt.read_text())["tool"]["requirements"][0]
    )
    status = _run([ursa, "self", "status"], env=env).stdout
    assert f"Repository: {repository}\n" in status
    assert "Patches: none\n" in status
    # Unpatched Git installs still follow their selected branch on update.
    (repository / "upstream.txt").write_text("new upstream file\n")
    _run([*git, "add", "upstream.txt"], env=env)
    _run([*git, "commit", "-m", "Advance upstream"], env=env)
    _run([ursa, "self", "update"], env=env)
    updated_source = Path(
        tomllib.loads(receipt.read_text())["tool"]["requirements"][0][
            "directory"
        ]
    )
    assert (
        updated_source / "upstream.txt"
    ).read_text() == "new upstream file\n"
    # Reuse the alternate Git source recorded by the previous command.
    _run([ursa, "self", "modify", "--patch", patch], env=env)
    patch.unlink()
    assert (
        "Patched version: 0.0.0"
        in _run([ursa, "self", "status"], env=env).stdout
    )
    requirement = tomllib.loads(receipt.read_text())["tool"]["requirements"][0]
    checkout = Path(requirement["directory"])
    assert checkout.is_dir()
    assert not checkout.is_relative_to(tool_dir)
    assert (
        f"Repository: {repository}\n"
        in _run([ursa, "self", "status"], env=env).stdout
    )

    for arguments in (["update"], ["modify", "--extra", "test-extra"]):
        _run([ursa, "self", *arguments], env=env)
        status = _run([ursa, "self", "status"], env=env).stdout
        assert "Patched version: 0.0.0" in status
        assert "Patches: change.patch\n" in status
    # Cleaning must retain the patch's base even if the upstream branch moves.
    project = repository / "pyproject.toml"
    project.write_text(
        project.read_text().replace('version = "0.0.0"', 'version = "0.0.1"')
    )
    _run([*git, "commit", "-am", "New upstream version"], env=env)
    _run([ursa, "self", "modify", "--clean"], env=env)
    status = _run([ursa, "self", "status"], env=env).stdout
    assert status.startswith("Version: 0.0.0\n")
    assert f"Repository: {repository}\n" in status
    assert "Extras: none\n" in status
    assert "Additional packages: none\n" in status
    assert "Patches: none\n" in status
    assert (
        "Patched version:"
        in (checkout / "ursa" / "cli" / "self.py").read_text()
    )
    assert (cli / "self.py").read_text() == original_source
