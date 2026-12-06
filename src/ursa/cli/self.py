"""Inspect and manage the running URSA installation."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from argparse import SUPPRESS
from importlib.metadata import PackageNotFoundError, distribution, metadata
from importlib.metadata import version as package_version
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

TOOL_PACKAGE = "ursa-ai"
DEFAULT_GIT_REPOSITORY = "https://github.com/lanl/ursa"
_PATCH_MANIFEST = "ursa-patches.json"
_SOURCE_REF = "ursa-source-ref"
_INVALID_RECEIPT = "Cannot update: uv's URSA installation receipt is invalid."
_NOT_UV_TOOL = (
    "Cannot update: this copy of URSA was not installed with `uv tool install`.\n"
    "Update it using the same mechanism that installed it."
)


def _command(commands, name, help, action):
    from jsonargparse import ArgumentParser

    parser = ArgumentParser(description=help)
    parser.add_argument(
        "--_action", dest="action", default=action, help=SUPPRESS
    )
    commands.add_subcommand(name, parser, help=help).default_env = False
    return parser


def _doctor(args, *, cfg, env_overrides, cli_overrides) -> None:
    from ursa.cli.config import merge_ursa_config
    from ursa.cli.doctor import run_doctor

    try:
        config = merge_ursa_config(
            cfg,
            env_overrides=env_overrides,
            cli_overrides=cli_overrides,
        ).resolve()
        config_error = None
    except (Exception, SystemExit) as exc:
        config = None
        config_error = exc
    raise SystemExit(run_doctor(args, config=config, config_error=config_error))


def add_self_subcommands(subparsers) -> None:
    """Register commands without inspecting the installation."""
    from jsonargparse import ArgumentParser

    parser = ArgumentParser(
        description="Inspect and manage this URSA installation.",
        epilog=(
            "Self update and modification require a uv tool installation: "
            f"`uv tool install {TOOL_PACKAGE}`"
        ),
    )
    subparsers.add_subcommand(
        "self", parser, help=parser.description, dest="subcommand"
    ).default_env = False
    commands = parser.add_subcommands(required=True)
    setup = _command(
        commands,
        "setup",
        "Interactively configure providers, models, and MCP servers",
        _setup,
    )
    setup.add_argument(
        "--config",
        type=Path,
        help="Configuration path (default: platform user config path)",
    )
    setup.add_argument(
        "--defaults-json",
        type=Path,
        help="Non-secret provider and MCP defaults from an installer payload",
    )
    _command(commands, "status", "Show installation details", show_status)
    doctor = _command(
        commands,
        "doctor",
        "Check the health of this URSA installation and its services",
        _doctor,
    )
    doctor.add_argument(
        "--json",
        action="store_true",
        help="Write the complete check result as JSON",
    )
    _command(
        commands,
        "update",
        "Update URSA while preserving its recipe. Use `ursa self modify` to change the recipe.",
        upgrade,
    )
    modify = _command(
        commands, "modify", "Modify the URSA installation", upgrade
    )
    modify.add_argument(
        "--extra",
        dest="extras",
        action="extend",
        nargs="+",
        help="Install optional ursa-ai extras.",
    )
    modify.add_argument(
        "--with",
        dest="with_packages",
        action="append",
        help="Install additional third-party packages with URSA",
    )
    modify.add_argument(
        "--clean",
        action="store_true",
        help="Drop existing extras, additional packages, and applied patches",
    )
    source = modify.add_mutually_exclusive_group()
    source.add_argument("--version", help="Install an exact registry version")
    source.add_argument("--ref", help="Install a Git branch, tag, or commit")
    modify.add_argument(
        "--git-repo",
        help="Git repository URL or local path (overrides upstream)",
    )
    modify.add_argument(
        "--patch",
        dest="patches",
        nargs="+",
        action="extend",
        help=(
            "Apply patch files or globs in order (repeatable). Infer the base from patch "
            "metadata when possible; --ref overrides the inferred base."
        ),
    )


def _setup(
    config: Path | None = None, defaults_json: Path | None = None
) -> None:
    """Load Textual only when the interactive setup command is selected."""
    from ursa.cli.setup.config import SetupError
    from ursa.cli.setup.setup import SetupAction, run_setup

    try:
        action = run_setup(config, defaults_json)
    except SetupError as exc:
        raise SystemExit(f"Could not start guided setup: {exc}") from None

    if executable := {
        SetupAction.TERMINAL: "ursa",
        SetupAction.DASHBOARD: "ursa-dashboard",
    }.get(action):
        try:
            os.execvp(executable, [executable])
        except OSError as exc:
            raise SystemExit(f"Could not launch {executable}: {exc}") from None


def _read_receipt(receipt: Path) -> tuple[dict, list[dict]]:
    try:
        with receipt.open("rb") as stream:
            requirements = tomllib.load(stream)["tool"]["requirements"]
        if not isinstance(requirements, list):
            raise TypeError
        package = next(
            item for item in requirements if item.get("name") == TOOL_PACKAGE
        )
        return package, requirements
    except (
        AttributeError,
        OSError,
        KeyError,
        StopIteration,
        TypeError,
        tomllib.TOMLDecodeError,
    ):
        raise SystemExit(_INVALID_RECEIPT) from None


def _running_uv_receipt(prefix: Path | None = None) -> Path | None:
    receipt = (prefix or Path(sys.prefix)) / "uv-receipt.toml"
    if not receipt.is_file():
        return None
    try:
        _read_receipt(receipt)
        return receipt
    except SystemExit:
        return None


def _uv_install() -> tuple[Path, Path]:
    if not (executable := shutil.which("uv")):
        raise SystemExit("Cannot update: uv was not found on PATH.")
    uv = Path(executable)
    result = subprocess.run(
        [str(uv), "tool", "dir"], capture_output=True, text=True, check=False
    )
    if result.returncode:
        detail = f"\n{result.stderr.strip()}" if result.stderr.strip() else ""
        raise SystemExit(
            f"Cannot update: failed to determine uv's tool directory.{detail}"
        )
    if not (tool_dir := result.stdout.strip()):
        raise SystemExit("Cannot update: uv returned an empty tool directory.")
    current = Path(sys.prefix)
    receipt = current / "uv-receipt.toml"
    try:
        valid = (
            current.samefile(Path(tool_dir) / TOOL_PACKAGE)
            and receipt.is_file()
        )
    except OSError:
        valid = False
    if not valid:
        raise SystemExit(_NOT_UV_TOOL)
    _read_receipt(receipt)
    return uv, receipt


def _source(requirement: dict) -> str:
    if git := requirement.get("git"):
        # uv stores a resolved Git revision as ``?rev=...`` in its receipt,
        # while a direct requirement spells the same source as ``@REV``.
        repository, _, receipt_ref = git.partition("?rev=")
        ref = receipt_ref or next(
            filter(None, map(requirement.get, ("branch", "tag", "rev"))),
            None,
        )
        return f" @ git+{repository}{f'@{ref}' if ref else ''}"
    if url := requirement.get("url"):
        return f" @ {url}"
    if path := requirement.get("directory") or requirement.get("path"):
        return f" @ {Path(path).resolve().as_uri()}"
    return requirement.get("specifier", "")


def _format_requirement(requirement: dict) -> str:
    extras = requirement.get("extras", [])
    name = requirement["name"] + (f"[{','.join(extras)}]" if extras else "")
    return name + _source(requirement)


def _checkout_repository(path: Path) -> str | None:
    """Read a local checkout's origin without contacting the remote."""
    if not (path / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=path,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode:
        return None
    return result.stdout.strip() or None


def _installed_repository(receipt: Path | None) -> str:
    """Report recorded sources, without guessing from project homepage URLs."""
    if receipt is not None:
        package, _ = _read_receipt(receipt)
        if git := package.get("git"):
            return git.partition("?rev=")[0]
        if path := package.get("directory") or package.get("path"):
            return _checkout_repository(Path(path)) or "unknown (local source)"
        if url := package.get("url"):
            return url
        with receipt.open("rb") as stream:
            options = tomllib.load(stream)["tool"].get("options", {})
        indexes = options.get("index", [])
        if (
            len(indexes) == 1
            and indexes[0].get("default")
            and not any(
                options.get(key)
                for key in ("index-url", "extra-index-url", "find-links")
            )
        ):
            return indexes[0]["url"]
        if (
            indexes
            or options.get("extra-index-url")
            or options.get("find-links")
        ):
            return "unknown (multiple package sources)"
        return options.get("index-url") or "https://pypi.org/simple"
    try:
        direct = json.loads(
            distribution(TOOL_PACKAGE).read_text("direct_url.json") or "{}"
        )
        url = direct.get("url")
        if url and "dir_info" in direct:
            path = Path(url2pathname(urlsplit(url).path))
            return _checkout_repository(path) or "unknown (local source)"
        return url or "unknown"
    except (PackageNotFoundError, OSError, ValueError, AttributeError):
        return "unknown"


def _installed_patches(receipt: Path | None) -> str:
    if receipt is None:
        return "unavailable (not a uv tool installation)"
    package, _ = _read_receipt(receipt)
    if not (directory := package.get("directory")):
        return "none"
    try:
        manifest = Path(directory) / ".git" / _PATCH_MANIFEST
        patches = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "none"
    except (OSError, ValueError):
        return "unknown"
    if not isinstance(patches, list) or any(
        not isinstance(patch, str) or not patch for patch in patches
    ):
        return "unknown"
    return ", ".join(patches) if patches else "none"


def show_status() -> None:
    try:
        installed = package_version(TOOL_PACKAGE)
    except PackageNotFoundError:
        installed = "unknown"
    print(f"Version: {installed}")  # noqa: T201
    receipt = _running_uv_receipt()
    print(f"Repository: {_installed_repository(receipt)}")  # noqa: T201
    print(  # noqa: T201
        f"Python: {sys.version.split()[0]} ({sys.implementation.name})"
    )
    print(f"Python path: {Path(sys.executable).resolve()}")  # noqa: T201
    print(f"Platform: {sys.platform}")  # noqa: T201
    if receipt is None:
        unavailable = "unavailable (not a uv tool installation)"
        print(f"Extras: {unavailable}")  # noqa: T201
        print(f"Additional packages: {unavailable}")  # noqa: T201
        print(f"Patches: {unavailable}")  # noqa: T201
        return
    package, requirements = _read_receipt(receipt)
    extras = package.get("extras", [])
    additional = [
        _format_requirement(item)
        for item in requirements
        if item.get("name") != TOOL_PACKAGE
    ]
    print(f"Extras: {', '.join(extras) if extras else 'none'}")  # noqa: T201
    value = ", ".join(additional) if additional else "none"
    print(f"Additional packages: {value}")  # noqa: T201
    print(f"Patches: {_installed_patches(receipt)}")  # noqa: T201


def _merge(
    existing: list[str], additions: list[str] | None, clean: bool
) -> list[str]:
    if any(not item for item in additions or []):
        raise SystemExit(
            "Cannot update: names and requirements cannot be empty."
        )
    return list(
        dict.fromkeys([*([] if clean else existing), *(additions or [])])
    )


def get_package_repository() -> str:
    try:
        urls = metadata(TOOL_PACKAGE).get_all("Project-URL") or []
    except PackageNotFoundError:
        return DEFAULT_GIT_REPOSITORY
    parsed = {
        label.strip().casefold(): url.strip()
        for value in urls
        for label, separator, url in [value.partition(",")]
        if separator and url.strip()
    }
    return next(
        (
            parsed[key]
            for key in ("repository", "source", "source code", "homepage")
            if key in parsed
        ),
        DEFAULT_GIT_REPOSITORY,
    )


def _git_repository(original: dict, override: str | None) -> str:
    repository = override
    if repository is None and original.get("git"):
        repository = original["git"].partition("?rev=")[0]
    if repository is None:
        if path := original.get("directory"):
            repository = _checkout_repository(Path(path))
        repository = repository or get_package_repository()
    if not repository.strip():
        raise SystemExit("Cannot update: git repository cannot be empty.")
    return repository


def _git(
    *args: str, cwd: Path, check: bool = True, stdin: int | None = None
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            stdin=stdin,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise SystemExit(
            f"Cannot update: Git could not be started: {exc}"
        ) from None
    if check and result.returncode:
        raise SystemExit(
            f"Cannot update: git {args[0]} failed.\n{result.stderr.strip()}"
        )
    return result


def _resolve_git_ref(checkout: Path, ref: str) -> str | None:
    for candidate in (ref, f"refs/remotes/origin/{ref}"):
        result = _git(
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{candidate}^{{commit}}",
            cwd=checkout,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    # A patch may name a commit reachable only through a pull request ref.
    result = _git("fetch", "--", "origin", ref, cwd=checkout, check=False)
    if result.returncode == 0:
        return _git(
            "rev-parse", "FETCH_HEAD^{commit}", cwd=checkout
        ).stdout.strip()
    return None


def _checkout_ref(requirement: dict) -> str | None:
    if directory := requirement.get("directory"):
        try:
            return (Path(directory) / ".git" / _SOURCE_REF).read_text(
                encoding="utf-8"
            ).strip() or None
        except (OSError, UnicodeError):
            pass
    return None


def _patch_messages(path: Path) -> list[tuple[bytes, bytes]]:
    """Use Git's mail readers for mailbox boundaries and patch payloads."""
    with tempfile.TemporaryDirectory(prefix="ursa-mail-") as directory:
        scratch = Path(directory)
        with path.open("rb") as stream:
            _git(
                "mailsplit",
                "--keep-cr",
                "-b",
                f"-o{directory}",
                cwd=scratch,
                stdin=stream.fileno(),
            )
        messages = sorted(scratch.iterdir(), key=lambda item: int(item.name))
        payloads = []
        for message in messages:
            with message.open("rb") as stream:
                info = _git(
                    "mailinfo",
                    "--no-scissors",
                    str(scratch / "log"),
                    str(scratch / "patch"),
                    cwd=scratch,
                    stdin=stream.fileno(),
                )
            patch = (scratch / "patch").read_bytes()
            if not patch and not info.stdout.strip():
                raise SystemExit(
                    f"Cannot update: {path} contains no patch or mail message."
                )
            payloads.append((message.read_bytes(), patch))
        return payloads


def _git_checkout(
    receipt: Path,
    original: dict,
    patches: list[str | Path],
    *,
    ref: str | None,
    git_repo: str | None,
) -> Path:
    """Let Git prepare a source outside the tool environment uv will replace."""
    paths = []
    for value in patches:
        path = Path(value).expanduser()
        matches = sorted(glob.glob(str(path))) if not path.exists() else []
        paths.extend(Path(match).resolve() for match in matches or [path])
    bases: set[str] = set()
    first_commit = None
    messages: list[tuple[Path, bytes]] = []
    for path in paths:
        try:
            payloads = _patch_messages(path)
        except OSError as exc:
            raise SystemExit(
                f"Cannot update: cannot read patch {path}: {exc}"
            ) from None
        for content, patch in payloads:
            bases.update(
                match.decode("ascii")
                for match in re.findall(
                    rb"^base-commit: ([0-9a-f]{40}|[0-9a-f]{64})\r?$",
                    content,
                    re.MULTILINE,
                )
            )
            # mailinfo emits no patch for cover letters and empty messages.
            if not patch:
                continue
            messages.append((path, patch))
            if len(messages) == 1 and (
                match := re.search(
                    rb"^From ([0-9a-f]{40}|[0-9a-f]{64}) Mon Sep 17 00:00:00 2001\r?$",
                    content,
                    re.MULTILINE,
                )
            ):
                first_commit = match[1].decode("ascii")
    if paths and not messages:
        raise SystemExit(
            "Cannot update: the supplied files contain no patches to apply."
        )
    if ref is None and len(bases) > 1:
        raise SystemExit(
            "Cannot update: patches specify different base commits. "
            "Select a base with --ref."
        )

    repository = _git_repository(original, git_repo)
    checkout = None
    try:
        sources = receipt.parent.parent.with_name("ursa-sources")
        sources.mkdir(parents=True, exist_ok=True)
        checkout = Path(tempfile.mkdtemp(prefix="checkout-", dir=sources))
        _git(
            "clone",
            "--no-checkout",
            "--",
            repository,
            str(checkout),
            cwd=Path.cwd(),
        )
        selected_ref = ref or next(iter(bases), None)
        if selected_ref is None and first_commit and int(first_commit, 16):
            if commit := _resolve_git_ref(checkout, first_commit):
                parent = _git(
                    "rev-parse",
                    "--verify",
                    f"{commit}^",
                    cwd=checkout,
                    check=False,
                )
                if parent.returncode == 0:
                    selected_ref = parent.stdout.strip()
        if selected_ref is None and git_repo is None:
            selected_ref = (
                unquote(original.get("git", "").partition("?rev=")[2])
                or next(
                    filter(None, map(original.get, ("branch", "tag", "rev"))),
                    None,
                )
                or _checkout_ref(original)
            )
        selected_ref = selected_ref or "HEAD"
        commit = _resolve_git_ref(checkout, selected_ref)
        if commit is None:
            raise SystemExit(
                f"Cannot update: Git ref {selected_ref!r} was not found in {repository}. "
                "Select a base with --ref."
            )
        _git("checkout", "--detach", commit, cwd=checkout)
        with tempfile.TemporaryDirectory(prefix="ursa-apply-") as directory:
            message_path = Path(directory) / "patch"
            for path, patch in messages:
                message_path.write_bytes(patch)
                result = _git(
                    "apply",
                    "--index",
                    "--",
                    str(message_path),
                    cwd=checkout,
                    check=False,
                )
                if result.returncode:
                    raise SystemExit(
                        f"Cannot update: patch {path} could not be applied to {selected_ref}.\n"
                        f"{result.stderr.strip()}\nSelect the patch's base with --ref."
                    )
        (checkout / ".git" / _SOURCE_REF).write_text(
            selected_ref, encoding="utf-8"
        )
        if messages:
            applied_paths = {path for path, _ in messages}
            (checkout / ".git" / _PATCH_MANIFEST).write_text(
                json.dumps([
                    path.name for path in paths if path in applied_paths
                ]),
                encoding="utf-8",
            )
    except OSError as exc:
        if checkout is not None:
            shutil.rmtree(checkout, ignore_errors=True)
        raise SystemExit(
            f"Cannot update: cannot prepare Git checkout: {exc}"
        ) from None
    except BaseException:
        if checkout is not None:
            shutil.rmtree(checkout, ignore_errors=True)
        raise
    print(f"URSA checkout: {checkout} (base {commit})", file=sys.stderr)  # noqa: T201
    return checkout


def build_upgrade_requirement(
    receipt: Path,
    *,
    extras: list[str] | None = None,
    version: str | None = None,
    ref: str | None = None,
    git_repo: str | None = None,
    patches: list[str | Path] | None = None,
    clean: bool = False,
) -> str:
    original, _ = _read_receipt(receipt)
    selected = original.get("extras", []) if extras is None else extras
    name = TOOL_PACKAGE + (f"[{','.join(selected)}]" if selected else "")
    if version is not None and (
        ref is not None or git_repo is not None or patches
    ):
        raise SystemExit(
            "Cannot update: --version cannot be combined with --ref, --git-repo, or --patch."
        )
    if ref is not None and not ref.strip():
        raise SystemExit("Cannot update: ref cannot be empty.")
    if version is not None:
        if not version.strip():
            raise SystemExit("Cannot update: version cannot be empty.")
        return f"{name}=={version}"
    if clean and not patches and ref is None and git_repo is None:
        directory = original.get("directory")
        if directory and (Path(directory) / ".git" / _PATCH_MANIFEST).is_file():
            checkout = Path(directory)
            git_repo = _checkout_repository(checkout)
            if git_repo is None:
                raise SystemExit(
                    "Cannot update: the patched checkout's Git origin is unavailable. "
                    "Select an unpatched source with --git-repo or --version."
                )
            ref = _git(
                "rev-parse", "--verify", "HEAD^{commit}", cwd=checkout
            ).stdout.strip()
    if patches or ref is not None or git_repo is not None:
        checkout = _git_checkout(
            receipt, original, patches or [], ref=ref, git_repo=git_repo
        )
        return f"{name} @ {checkout.as_uri()}"
    return name + _source(original)


def _uv_argv(
    uv: Path, action: str, *args: str, force: bool = False
) -> list[str]:
    return [
        str(uv),
        "tool",
        action,
        *(["--force"] if force else []),
        "--reinstall",
        "--compile-bytecode",
        *args,
    ]


def _managed_checkouts(receipt: Path) -> set[Path]:
    """Only URSA-created checkouts in its source directory belong to us."""
    sources = receipt.parent.parent.with_name("ursa-sources")
    if not sources.is_dir():
        return set()
    return {
        path
        for path in sources.glob("checkout-*")
        if not path.is_symlink()
        and (path / ".git").is_dir()
        and not (path / ".git").is_symlink()
        and any(
            (path / ".git" / name).is_file()
            for name in (_SOURCE_REF, _PATCH_MANIFEST)
        )
    }


def _run_uv(argv: list[str]) -> int:
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        return subprocess.run(argv, check=False).returncode
    except OSError as exc:
        raise SystemExit(
            f"Cannot update: uv could not be started: {exc}"
        ) from None


def upgrade(
    *,
    extras: list[str] | None = None,
    with_packages: list[str] | None = None,
    version: str | None = None,
    ref: str | None = None,
    git_repo: str | None = None,
    patches: list[str | Path] | None = None,
    clean: bool = False,
) -> None:
    """Run uv, retaining only the installed source after a successful update."""
    uv, receipt = _uv_install()
    changed = clean or any(
        value is not None
        for value in (extras, with_packages, version, ref, git_repo, patches)
    )
    original, requirements = _read_receipt(receipt)
    previous = _managed_checkouts(receipt)
    checkout = (
        Path(original["directory"]) if original.get("directory") else None
    )
    old_commit = None
    try:
        if (
            not changed
            and checkout in previous
            and not (checkout / ".git" / _PATCH_MANIFEST).exists()
            and (saved_ref := _checkout_ref(original))
        ):
            # Keep the source path stable so uv's receipt-aware upgrade retains
            # saved indexes, find-links, and other resolver/build options.
            old_commit = _git("rev-parse", "HEAD", cwd=checkout).stdout.strip()
            _git("fetch", "--", "origin", saved_ref, cwd=checkout)
            commit = _git(
                "rev-parse", "--verify", "FETCH_HEAD^{commit}", cwd=checkout
            ).stdout.strip()
            _git("checkout", "--detach", commit, cwd=checkout)
        if changed:
            selected = _merge(original.get("extras", []), extras, clean)
            packages = _merge(
                [
                    _format_requirement(item)
                    for item in requirements
                    if item.get("name") != TOOL_PACKAGE
                ],
                with_packages,
                clean,
            )
            requirement = build_upgrade_requirement(
                receipt,
                extras=selected,
                version=version,
                ref=ref,
                git_repo=git_repo,
                patches=patches,
                clean=clean,
            )
            argv = _uv_argv(
                uv,
                "install",
                "--python",
                str(Path(sys.executable).resolve()),
                force=True,
            )
            for package in packages:
                argv += ["--with", package]
            argv.append(requirement)
        else:
            argv = _uv_argv(uv, "upgrade", TOOL_PACKAGE)
        if status := _run_uv(argv):
            raise SystemExit(status)
    except BaseException:
        if old_commit is not None:
            _git("checkout", "--detach", old_commit, cwd=checkout)
        for path in _managed_checkouts(receipt) - previous:
            shutil.rmtree(path)
        raise
    installed, _ = _read_receipt(receipt)
    active = (
        Path(installed["directory"]) if installed.get("directory") else None
    )
    for path in _managed_checkouts(receipt) - {active}:
        shutil.rmtree(path)
    raise SystemExit(0)
