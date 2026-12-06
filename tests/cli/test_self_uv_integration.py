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
    try:
        return subprocess.run(
            [str(value) for value in argv],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        exc.add_note(exc.stderr)
        raise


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


@pytest.fixture
def local_git_tool(tmp_path):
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
    return uv, repository, cli, env, git, tool_dir, bin_dir


@pytest.mark.slow
@pytest.mark.parametrize("mailbox", [False, True])
def test_patched_source_survives_real_uv_reinstalls(
    tmp_path, local_git_tool, mailbox
):
    uv, repository, cli, env, git, tool_dir, bin_dir = local_git_tool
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
    initial_source = Path(
        tomllib.loads(receipt.read_text())["tool"]["requirements"][0][
            "directory"
        ]
    )
    assert list(initial_source.parent.iterdir()) == [initial_source]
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
    assert updated_source == initial_source
    assert list(updated_source.parent.iterdir()) == [updated_source]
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
    assert not updated_source.exists()
    assert list(checkout.parent.iterdir()) == [checkout]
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
        assert list(checkout.parent.iterdir()) == [checkout]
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
    cleaned_source = Path(
        tomllib.loads(receipt.read_text())["tool"]["requirements"][0][
            "directory"
        ]
    )
    assert not checkout.exists()
    assert list(cleaned_source.parent.iterdir()) == [cleaned_source]
    assert (cli / "self.py").read_text() == original_source


@pytest.mark.slow
def test_git_update_preserves_uv_options_and_rolls_back_on_failure(
    tmp_path, local_git_tool
):
    uv, repository, _, env, git, tool_dir, bin_dir = local_git_tool
    _run(
        [uv, "tool", "install", repository, "--python", sys.executable], env=env
    )
    ursa = bin_dir / ("ursa.exe" if os.name == "nt" else "ursa")
    _run(
        [ursa, "self", "modify", "--git-repo", repository, "--ref", "main"],
        env=env,
    )
    receipt = tool_dir / "ursa-ai" / "uv-receipt.toml"
    checkout = Path(
        tomllib.loads(receipt.read_text())["tool"]["requirements"][0][
            "directory"
        ]
    )

    # This dependency exists only in the saved find-links directory.
    dependency = tmp_path / "dependency"
    dependency.mkdir()
    (dependency / "local_only_ursa_dep.py").write_text("VALUE = 42\n")
    (dependency / "pyproject.toml").write_text(
        '[project]\nname = "local-only-ursa-dep"\nversion = "0.0.1"\n'
        '[build-system]\nrequires = ["setuptools"]\n'
        'build-backend = "setuptools.build_meta"\n'
    )
    wheels = tmp_path / "wheels"
    _run([uv, "build", "--wheel", dependency, "--out-dir", wheels], env=env)
    _run(
        [
            uv,
            "tool",
            "install",
            "--force",
            checkout,
            "--with",
            "local-only-ursa-dep",
            "--find-links",
            wheels,
            "--resolution",
            "lowest-direct",
            "--python",
            sys.executable,
        ],
        env=env,
    )
    options = tomllib.loads(receipt.read_text())["tool"]["options"]
    assert options["find-links"]
    assert options["resolution"] == "lowest-direct"
    (repository / "new.txt").write_text("upstream change\n")
    _run([*git, "add", "new.txt"], env=env)
    _run([*git, "commit", "-m", "Advance upstream"], env=env)

    for _ in range(2):
        _run([ursa, "self", "update"], env=env)
        recorded = tomllib.loads(receipt.read_text())["tool"]
        assert recorded["options"] == options
        assert Path(recorded["requirements"][0]["directory"]) == checkout
        assert list(checkout.parent.iterdir()) == [checkout]
        assert (checkout / "new.txt").read_text() == "upstream change\n"
        assert (
            "local-only-ursa-dep"
            in _run([ursa, "self", "status"], env=env).stdout
        )

    # A failed build must leave the installed version and its source usable.
    old_commit = _run(
        ["git", "-C", checkout, "rev-parse", "HEAD"], env=env
    ).stdout
    project = repository / "pyproject.toml"
    original_project = project.read_text()
    project.write_text(
        original_project.replace(
            '"setuptools.build_meta"', '"missing_build_backend"'
        )
    )
    _run([*git, "commit", "-am", "Introduce a broken build"], env=env)
    with pytest.raises(subprocess.CalledProcessError):
        _run([ursa, "self", "update"], env=env)
    assert (
        _run(["git", "-C", checkout, "rev-parse", "HEAD"], env=env).stdout
        == old_commit
    )
    assert (checkout / "pyproject.toml").read_text() == original_project
    assert list(checkout.parent.iterdir()) == [checkout]
    assert _run([ursa, "self", "status"], env=env).stdout.startswith(
        "Version: 0.0.0\n"
    )
    assert tomllib.loads(receipt.read_text())["tool"]["options"] == options

    project.write_text(original_project)
    _run([*git, "commit", "-am", "Repair the build"], env=env)
    _run([ursa, "self", "update"], env=env)
    assert list(checkout.parent.iterdir()) == [checkout]
