import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

import pytest

from ursa.cli import main
from ursa.cli.self import (
    TOOL_PACKAGE,
    build_upgrade_requirement,
)


def _receipt(path: Path, requirement: str) -> Path:
    path.write_text(f"[tool]\nrequirements = [{requirement}]\n")
    return path


@pytest.fixture
def isolated_uv_tool(monkeypatch, tmp_path):
    environment = tmp_path / "tools" / TOOL_PACKAGE
    environment.mkdir(parents=True)
    source = tmp_path / "source"
    source.mkdir()
    receipt = _receipt(
        environment / "uv-receipt.toml",
        f'{{ name = "ursa-ai", extras = ["dashboard"], '
        f'directory = "{source.as_posix()}" }}, '
        '{ name = "pytest", specifier = ">=8" }',
    )
    uv = tmp_path / "bin" / "uv"

    def install(argv):
        if argv[2] == "install":
            requirement = argv[-1]
            if " @ file:" in requirement:
                directory = _checkout_from_requirement(requirement)
                _receipt(
                    receipt,
                    f'{{ name = "ursa-ai", directory = "{directory.as_posix()}" }}',
                )
            else:
                _receipt(receipt, '{ name = "ursa-ai" }')
        return 0

    run_uv = MagicMock(side_effect=install)
    monkeypatch.setattr("ursa.cli.inject_truststore_into_ssl", lambda: None)
    monkeypatch.setattr(
        "ursa.cli.self._uv_install",
        lambda: (uv, receipt),
    )
    monkeypatch.setattr(
        "ursa.cli.self.get_package_repository",
        lambda: "https://example.test/ursa.git",
    )
    monkeypatch.setattr("ursa.cli.self._run_uv", run_uv)
    return {"run_uv": run_uv, "receipt": receipt, "source": source, "uv": uv}


@pytest.mark.parametrize("option", ["--config", "--defaults-json"])
def test_self_setup_routes_paths(monkeypatch, tmp_path, option):
    called = MagicMock(return_value=True)
    monkeypatch.setattr("ursa.cli.inject_truststore_into_ssl", lambda: None)
    monkeypatch.setattr("ursa.cli.setup.setup.run_setup", called)
    path = tmp_path / "input"
    main(["self", "setup", option, str(path)])
    called.assert_called_once_with(
        path if option == "--config" else None,
        path if option == "--defaults-json" else None,
    )


def test_self_setup_launches_selected_action(monkeypatch):
    from ursa.cli.setup.setup import SetupAction

    monkeypatch.setattr("ursa.cli.inject_truststore_into_ssl", lambda: None)
    monkeypatch.setattr(
        "ursa.cli.setup.setup.run_setup",
        MagicMock(return_value=SetupAction.TERMINAL),
    )
    execvp = MagicMock(side_effect=SystemExit(0))
    monkeypatch.setattr("ursa.cli.self.os.execvp", execvp)
    with pytest.raises(SystemExit, match="0"):
        main(["self", "setup"])
    execvp.assert_called_once_with("ursa", ["ursa"])


@pytest.mark.parametrize(
    ("arguments", "expected_tail"),
    [
        (
            ["modify", "--ref", "main"],
            [
                "--with",
                "pytest>=8",
                "ursa-ai[dashboard] @ {source}",
            ],
        ),
        (
            ["modify", "--extra", "fm", "--with", "tox"],
            [
                "--with",
                "pytest>=8",
                "--with",
                "tox",
                "ursa-ai[dashboard,fm] @ {source}",
            ],
        ),
        (
            ["modify", "--clean", "--extra", "fm", "--with", "tox"],
            ["--with", "tox", "ursa-ai[fm] @ {source}"],
        ),
        (
            ["modify", "--git-repo", "https://example.test/fork.git"],
            [
                "--with",
                "pytest>=8",
                "ursa-ai[dashboard] @ {source}",
            ],
        ),
        (
            [
                "modify",
                "--git-repo",
                "git@example.test:fork.git",
                "--ref",
                "fix",
            ],
            [
                "--with",
                "pytest>=8",
                "ursa-ai[dashboard] @ {source}",
            ],
        ),
    ],
)
def test_self_modify_commands_are_isolated(
    isolated_uv_tool, monkeypatch, arguments, expected_tail
):
    monkeypatch.setattr(
        "ursa.cli.self._git_checkout",
        MagicMock(return_value=isolated_uv_tool["source"]),
    )
    source_uri = isolated_uv_tool["source"].as_uri()
    expected_tail = [value.format(source=source_uri) for value in expected_tail]

    with pytest.raises(SystemExit, match="0"):
        main(["self", *arguments])

    uv = str(isolated_uv_tool["uv"])
    isolated_uv_tool["run_uv"].assert_called_once()
    (argv,) = isolated_uv_tool["run_uv"].call_args.args
    assert argv[0] == uv and argv[-len(expected_tail) :] == expected_tail


def test_self_update_command_is_isolated(isolated_uv_tool):
    with pytest.raises(SystemExit, match="0"):
        main(["self", "update"])

    uv = str(isolated_uv_tool["uv"])
    (argv,) = isolated_uv_tool["run_uv"].call_args.args
    assert argv[0] == uv and argv[-2:] == [
        "--compile-bytecode",
        TOOL_PACKAGE,
    ]


def test_self_management_rejects_non_uv_install_without_running_uv(
    monkeypatch, tmp_path
):
    run_uv = MagicMock(side_effect=AssertionError("uv started"))
    monkeypatch.setattr("ursa.cli.inject_truststore_into_ssl", lambda: None)
    monkeypatch.setattr(
        "ursa.cli.self._uv_install",
        MagicMock(side_effect=SystemExit("not installed with uv tool install")),
    )
    monkeypatch.setattr("ursa.cli.self._run_uv", run_uv)

    with pytest.raises(SystemExit, match="not installed with"):
        main(["self", "update"])

    run_uv.assert_not_called()


def test_upgrade_requirement_uses_selected_extras(tmp_path):
    receipt = _receipt(
        tmp_path / "receipt.toml",
        '{ name = "ursa-ai", extras = ["dashboard", "fm"], specifier = ">=1" }',
    )
    assert build_upgrade_requirement(receipt, extras=["office_readers"]) == (
        "ursa-ai[office_readers]>=1"
    )


def test_version_and_ref_requirements(monkeypatch, tmp_path, patch_repository):
    registry = _receipt(
        tmp_path / "registry.toml",
        '{ name = "ursa-ai", extras = ["dashboard"] }',
    )
    assert build_upgrade_requirement(registry, version="1.2.3") == (
        "ursa-ai[dashboard]==1.2.3"
    )
    monkeypatch.setattr(
        "ursa.cli.self.get_package_repository",
        lambda: patch_repository.as_uri(),
    )
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(registry, ref="main")
    )
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        patch_repository, "rev-parse", "main"
    )

    git = _receipt(
        tmp_path / "git.toml",
        f'{{ name = "ursa-ai", git = "{patch_repository.as_uri()}" }}',
    )
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(git, ref="base")
    )
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        patch_repository, "rev-parse", "base"
    )


def _git(repository: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=URSA tests",
            "-c",
            "user.email=ursa@example.test",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def patch_repository(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repository = tmp_path / "git repository"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "core.autocrlf", "false")
    (repository / "message.txt").write_text("original\n")
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "Base")
    _git(repository, "tag", "base")
    _git(repository, "checkout", "-b", "patches")
    (repository / "message.txt").write_text("first\n")
    _git(repository, "commit", "-am", "First patch")
    _git(repository, "tag", "first")
    (repository / "message.txt").write_text("second\n")
    (repository / "new.txt").write_text("new file\n")
    (repository / "binary.dat").write_bytes(bytes(range(256)))
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "Second patch")
    _git(repository, "checkout", "main")
    (repository / "later.txt").write_text("not in patch base\n")
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "Later upstream change")
    return repository


def _checkout_from_requirement(requirement: str) -> Path:
    url = requirement.partition(" @ ")[2]
    assert url.startswith("file://")
    return Path(url2pathname(unquote(urlsplit(url).path)))


@pytest.mark.parametrize(
    "kind",
    [
        "base-metadata",
        "commit-header",
        "diff",
        "explicit-ref",
        "mbox",
        "glob",
        "mixed",
    ],
)
def test_patch_checkout_uses_base_and_applies_in_order(
    isolated_uv_tool, patch_repository, tmp_path, monkeypatch, capsys, kind
):
    repository = patch_repository
    arguments = ["--git-repo", str(repository)]
    if kind == "mbox":
        contents = [
            _git(
                repository,
                "format-patch",
                "--stdout",
                "--base=base",
                "base..patches",
            )
        ]
    elif kind in {"base-metadata", "commit-header"}:
        base_option = ["--base=base"] if kind == "base-metadata" else []
        contents = [
            _git(
                repository,
                "format-patch",
                "--stdout",
                *base_option,
                "base..first",
            ),
            _git(repository, "format-patch", "--stdout", "first..patches"),
        ]
        if kind == "base-metadata":
            # Explicit base metadata also works for unpublished patch commits.
            contents[0] = contents[0].replace(
                _git(repository, "rev-parse", "first").strip(), "a" * 40
            )
    else:
        contents = [
            _git(repository, "diff", "--binary", "base", "first"),
            _git(repository, "diff", "--binary", "first", "patches"),
        ]
        if kind == "mixed":
            contents[1] = _git(
                repository,
                "format-patch",
                "--stdout",
                "--no-base",
                "first..patches",
            )
        if kind == "explicit-ref":
            arguments += ["--ref", "base"]
    paths = []
    for index, content in enumerate(contents):
        path = tmp_path / f"patch {index}.patch"
        path.write_bytes(content.encode())
        paths.append(str(path))
    # Cover both --patch a b and --patch a --patch b.
    if kind == "glob":
        arguments += ["--patch", str(tmp_path / "*.patch")]
    elif kind == "commit-header":
        for path in paths:
            arguments += ["--patch", path]
    else:
        arguments += ["--patch", *paths]

    with pytest.raises(SystemExit) as exited:
        main(["self", "modify", *arguments, "--extra", "fm", "--with", "tox"])
    assert exited.value.code == 0

    argv = isolated_uv_tool["run_uv"].call_args.args[0]
    assert argv[-5:-1] == ["--with", "pytest>=8", "--with", "tox"]
    assert argv[-1].startswith("ursa-ai[dashboard,fm] @ ")
    checkout = _checkout_from_requirement(argv[-1])
    assert (checkout / "message.txt").read_text() == "second\n"
    assert (checkout / "new.txt").read_text() == "new file\n"
    assert (checkout / "binary.dat").read_bytes() == bytes(range(256))
    expected_ref = "main" if kind in {"diff", "glob", "mixed"} else "base"
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        repository, "rev-parse", expected_ref
    )
    assert _git(checkout, "ls-files", "new.txt").strip() == "new.txt"
    assert (repository / "message.txt").read_text() == "original\n"
    assert not (repository / "new.txt").exists()
    assert not _git(repository, "status", "--porcelain")
    assert checkout.is_relative_to(
        isolated_uv_tool["receipt"].parent.parent.with_name("ursa-sources")
    )
    assert not checkout.is_relative_to(
        isolated_uv_tool["receipt"].parent.parent
    )
    # uv's subsequent local-source receipt must retain the prepared checkout.
    receipt = _receipt(
        tmp_path / "patched.toml",
        f'{{ name = "ursa-ai", directory = "{checkout.as_posix()}" }}',
    )
    assert (
        build_upgrade_requirement(receipt, extras=["fm"])
        == f"ursa-ai[fm] @ {checkout.as_uri()}"
    )
    unpatched = _checkout_from_requirement(
        build_upgrade_requirement(receipt, ref="main")
    )
    assert _git(unpatched, "write-tree") == _git(
        repository, "rev-parse", "main^{tree}"
    )
    monkeypatch.setattr("ursa.cli.self._running_uv_receipt", lambda: receipt)
    main(["self", "status"])
    names = ", ".join(Path(path).name for path in paths)
    assert capsys.readouterr().out.splitlines()[-1] == f"Patches: {names}"


@pytest.mark.parametrize("mail_options", [[], ["--attach"]])
def test_mailbox_preserves_edits_before_renames(
    isolated_uv_tool, patch_repository, tmp_path, mail_options
):
    _git(patch_repository, "checkout", "patches")
    _git(patch_repository, "mv", "message.txt", "renamed.txt")
    _git(patch_repository, "commit", "-m", "Rename the edited file")
    mailbox = tmp_path / "series.patch"
    mailbox.write_bytes(
        _git(
            patch_repository,
            "format-patch",
            "--stdout",
            "--base=base",
            *mail_options,
            "base..patches",
        ).encode()
    )
    _git(patch_repository, "checkout", "main")
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            isolated_uv_tool["receipt"],
            git_repo=str(patch_repository),
            patches=[mailbox],
        )
    )
    assert _git(checkout, "write-tree") == _git(
        patch_repository, "rev-parse", "patches^{tree}"
    )
    assert not (checkout / "message.txt").exists()
    assert (checkout / "renamed.txt").read_text() == "second\n"


@pytest.mark.parametrize("layout", ["mailbox", "files"])
@pytest.mark.parametrize("base_source", ["header", "metadata", "explicit"])
def test_patch_series_ignores_cover_letters(
    isolated_uv_tool,
    patch_repository,
    tmp_path,
    monkeypatch,
    capsys,
    layout,
    base_source,
):
    options = ["--base=base"] if base_source == "metadata" else ["--no-base"]
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    if layout == "mailbox":
        path = patch_dir / "series.patch"
        path.write_bytes(
            _git(
                patch_repository,
                "format-patch",
                "--cover-letter",
                "--stdout",
                *options,
                "base..patches",
            ).encode()
        )
        files = [path]
        applied_names = [path.name]
    else:
        _git(
            patch_repository,
            "format-patch",
            "--cover-letter",
            "-o",
            str(patch_dir),
            *options,
            "base..patches",
        )
        files = sorted(patch_dir.glob("*.patch"))
        assert files[0].name == "0000-cover-letter.patch"
        applied_names = [path.name for path in files[1:]]
    if base_source == "metadata":
        # The base trailer in the cover letter must work for unpublished patches.
        first = _git(patch_repository, "rev-parse", "first").strip().encode()
        for path in files:
            path.write_bytes(path.read_bytes().replace(first, b"a" * 40))
    arguments = [
        "self",
        "modify",
        "--git-repo",
        str(patch_repository),
        "--patch",
        str(patch_dir / "*.patch"),
    ]
    if base_source == "explicit":
        arguments += ["--ref", "main"]
    with pytest.raises(SystemExit) as exited:
        main(arguments)
    assert exited.value.code == 0
    checkout = _checkout_from_requirement(
        isolated_uv_tool["run_uv"].call_args.args[0][-1]
    )
    expected_ref = "main" if base_source == "explicit" else "base"
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        patch_repository, "rev-parse", expected_ref
    )
    assert (checkout / "message.txt").read_text() == "second\n"
    assert (checkout / "binary.dat").read_bytes() == bytes(range(256))
    if base_source != "explicit":
        assert _git(checkout, "write-tree") == _git(
            patch_repository, "rev-parse", "patches^{tree}"
        )
    receipt = _receipt(
        tmp_path / "installed.toml",
        f'{{ name = "ursa-ai", directory = "{checkout.as_posix()}" }}',
    )
    monkeypatch.setattr("ursa.cli.self._running_uv_receipt", lambda: receipt)
    main(["self", "status"])
    assert (
        capsys.readouterr().out.splitlines()[-1]
        == f"Patches: {', '.join(applied_names)}"
    )


@pytest.mark.parametrize(
    "failure", ["cover-only", "late-conflict", "garbage-after-patch"]
)
def test_mailbox_failure_leaves_installation_untouched(
    isolated_uv_tool, patch_repository, tmp_path, failure
):
    patch = tmp_path / "series.patch"
    patch.write_bytes(
        _git(
            patch_repository,
            "format-patch",
            "--stdout",
            "--base=base",
            "base..first",
        ).encode()
    )
    files = [patch]
    if failure == "cover-only":
        output = tmp_path / "series"
        _git(
            patch_repository,
            "format-patch",
            "--cover-letter",
            "-o",
            str(output),
            "base..patches",
        )
        files = [output / "0000-cover-letter.patch"]
    elif failure == "late-conflict":
        second = _git(
            patch_repository, "format-patch", "--stdout", "first..patches"
        )
        patch.write_bytes(
            patch.read_bytes() + second.replace("-first\n", "-wrong\n").encode()
        )
    else:
        invalid = tmp_path / "invalid.patch"
        invalid.write_text("not a patch\n")
        files.append(invalid)
    receipt_before = isolated_uv_tool["receipt"].read_bytes()
    with pytest.raises(SystemExit, match="Cannot update:"):
        main([
            "self",
            "modify",
            "--git-repo",
            str(patch_repository),
            "--patch",
            *map(str, files),
        ])
    isolated_uv_tool["run_uv"].assert_not_called()
    assert isolated_uv_tool["receipt"].read_bytes() == receipt_before
    sources = isolated_uv_tool["receipt"].parent.parent.with_name(
        "ursa-sources"
    )
    assert not sources.exists() or not list(sources.iterdir())
    assert not _git(patch_repository, "status", "--porcelain")


@pytest.mark.parametrize("replace_patches", [False, True])
def test_clean_drops_old_patches_and_keeps_explicit_additions(
    isolated_uv_tool, patch_repository, tmp_path, replace_patches
):
    patch = tmp_path / "old.patch"
    patch.write_text(_git(patch_repository, "diff", "base", "first"))
    receipt = isolated_uv_tool["receipt"]
    old_checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            receipt, git_repo=str(patch_repository), ref="base", patches=[patch]
        )
    )
    _receipt(
        receipt,
        f'{{ name = "ursa-ai", extras = ["dashboard"], '
        f'directory = "{old_checkout.as_posix()}" }}, '
        '{ name = "pytest", specifier = ">=8" }',
    )
    arguments = ["self", "modify", "--clean", "--extra", "fm", "--with", "tox"]
    if replace_patches:
        replacement = tmp_path / "new.patch"
        replacement.write_text(
            _git(patch_repository, "diff", "--binary", "base", "patches")
        )
        arguments += ["--patch", str(replacement), "--ref", "base"]

    with pytest.raises(SystemExit, match="0"):
        main(arguments)

    argv = isolated_uv_tool["run_uv"].call_args.args[0]
    assert argv[-3:-1] == ["--with", "tox"]
    assert "pytest>=8" not in argv
    if replace_patches:
        assert argv[-1].startswith("ursa-ai[fm] @ ")
        new_checkout = _checkout_from_requirement(argv[-1])
        assert new_checkout != old_checkout
        assert (new_checkout / "message.txt").read_text() == "second\n"
    else:
        assert argv[-1].startswith("ursa-ai[fm] @ ")
        new_checkout = _checkout_from_requirement(argv[-1])
        assert _git(new_checkout, "write-tree") == _git(
            patch_repository, "rev-parse", "base^{tree}"
        )
    assert not old_checkout.exists()
    assert list(new_checkout.parent.iterdir()) == [new_checkout]


@pytest.mark.parametrize("source", ["upstream", "receipt"])
def test_patch_without_git_repo_uses_existing_source(
    isolated_uv_tool, patch_repository, monkeypatch, tmp_path, source
):
    if source == "receipt":
        _receipt(
            isolated_uv_tool["receipt"],
            f'{{ name = "ursa-ai", git = "{patch_repository.as_uri()}?rev=base" }}',
        )
    else:
        monkeypatch.setattr(
            "ursa.cli.self.get_package_repository",
            lambda: patch_repository.as_uri(),
        )
    patch = tmp_path / "change.patch"
    patch.write_text(_git(patch_repository, "diff", "base", "first"))

    with pytest.raises(SystemExit, match="0"):
        main(["self", "modify", "--patch", str(patch)])

    checkout = _checkout_from_requirement(
        isolated_uv_tool["run_uv"].call_args.args[0][-1]
    )
    assert (checkout / "message.txt").read_text() == "first\n"
    assert (checkout / "later.txt").exists() == (source == "upstream")


def test_explicit_ref_overrides_patch_base(
    isolated_uv_tool, patch_repository, tmp_path
):
    patch = tmp_path / "change.patch"
    patch.write_text(
        _git(
            patch_repository,
            "format-patch",
            "--stdout",
            "--base=base",
            "base..first",
        )
    )
    requirement = build_upgrade_requirement(
        isolated_uv_tool["receipt"],
        git_repo=str(patch_repository),
        ref="main",
        patches=[patch],
    )
    checkout = _checkout_from_requirement(requirement)
    assert (checkout / "later.txt").exists()
    assert (checkout / "message.txt").read_text() == "first\n"


@pytest.mark.parametrize(
    "branch", ["feature/abc", "feature+abc", "feature%2Fabc"]
)
def test_patch_decodes_receipt_revision(
    isolated_uv_tool, patch_repository, tmp_path, branch
):
    _git(patch_repository, "branch", branch, "base")
    receipt = _receipt(
        isolated_uv_tool["receipt"],
        f'{{ name = "ursa-ai", git = "{patch_repository.as_uri()}?rev={quote(branch, safe="")}" }}',
    )
    patch = tmp_path / "change.patch"
    patch.write_text(_git(patch_repository, "diff", "base", "first"))
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(receipt, patches=[patch])
    )
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        patch_repository, "rev-parse", "base"
    )
    assert (checkout / "message.txt").read_text() == "first\n"


@pytest.mark.parametrize("status", [0, 7])
@pytest.mark.parametrize("ref", ["main", "HEAD", "refs/heads/main"])
def test_update_reuses_checkout_and_restores_source_on_failure(
    isolated_uv_tool, patch_repository, status, ref
):
    receipt = isolated_uv_tool["receipt"]
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            receipt, git_repo=str(patch_repository), ref=ref
        )
    )
    obsolete = _checkout_from_requirement(
        build_upgrade_requirement(
            receipt, git_repo=str(patch_repository), ref="base"
        )
    )
    _receipt(
        receipt, f'{{ name = "ursa-ai", directory = "{checkout.as_posix()}" }}'
    )
    old_commit = _git(checkout, "rev-parse", "HEAD")
    (patch_repository / "message.txt").write_text("updated\n")
    _git(patch_repository, "commit", "-am", "Advance upstream")
    isolated_uv_tool["run_uv"].side_effect = None
    isolated_uv_tool["run_uv"].return_value = status

    with pytest.raises(SystemExit) as exited:
        main(["self", "update"])

    assert exited.value.code == status
    assert isolated_uv_tool["run_uv"].call_args.args[0][1:3] == [
        "tool",
        "upgrade",
    ]
    assert _git(checkout, "rev-parse", "HEAD") == (
        _git(patch_repository, "rev-parse", "main")
        if status == 0
        else old_commit
    )
    assert set(checkout.parent.iterdir()) == (
        {checkout} if status == 0 else {checkout, obsolete}
    )
    assert isolated_uv_tool["source"].is_dir()


def test_failed_install_removes_replacement_checkout(
    isolated_uv_tool, patch_repository, tmp_path
):
    receipt = isolated_uv_tool["receipt"]
    patch = tmp_path / "change.patch"
    patch.write_text(_git(patch_repository, "diff", "base", "first"))
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            receipt, git_repo=str(patch_repository), ref="base", patches=[patch]
        )
    )
    _receipt(
        receipt, f'{{ name = "ursa-ai", directory = "{checkout.as_posix()}" }}'
    )
    receipt_before = receipt.read_bytes()
    isolated_uv_tool["run_uv"].side_effect = None
    isolated_uv_tool["run_uv"].return_value = 7

    with pytest.raises(SystemExit) as exited:
        main(["self", "modify", "--clean"])

    assert exited.value.code == 7
    assert receipt.read_bytes() == receipt_before
    assert list(checkout.parent.iterdir()) == [checkout]
    assert (checkout / "message.txt").read_text() == "first\n"


def test_registry_install_removes_only_owned_checkouts(
    isolated_uv_tool, patch_repository
):
    receipt = isolated_uv_tool["receipt"]
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            receipt, git_repo=str(patch_repository), ref="main"
        )
    )
    _receipt(
        receipt, f'{{ name = "ursa-ai", directory = "{checkout.as_posix()}" }}'
    )
    # A similarly named directory and a symlink are not managed clones.
    unowned = checkout.parent / "checkout-unowned"
    unowned.mkdir()
    linked = checkout.parent / "checkout-linked"
    linked.symlink_to(patch_repository, target_is_directory=True)

    with pytest.raises(SystemExit) as exited:
        main(["self", "modify", "--version", "1.2.3"])

    assert exited.value.code == 0
    assert not checkout.exists()
    assert unowned.is_dir()
    assert linked.is_symlink()
    assert patch_repository.is_dir()


@pytest.mark.parametrize(
    "failure",
    [
        "conflict",
        "invalid-patch",
        "missing-ref",
        "missing-repo",
        "different-bases",
    ],
)
def test_patch_failure_does_not_replace_installation(
    isolated_uv_tool, patch_repository, tmp_path, failure
):
    patch = tmp_path / "change.patch"
    patch.write_text(_git(patch_repository, "diff", "first", "patches"))
    arguments = ["--git-repo", str(patch_repository), "--patch", str(patch)]
    if failure == "invalid-patch":
        patch.write_text("not a patch\n")
    elif failure == "missing-ref":
        arguments += ["--ref", "missing"]
    elif failure == "missing-repo":
        arguments[1] = str(tmp_path / "missing")
    elif failure == "different-bases":
        patch.write_text(f"base-commit: {'a' * 40}\nbase-commit: {'b' * 40}\n")
    receipt_before = isolated_uv_tool["receipt"].read_bytes()

    with pytest.raises(SystemExit, match="Cannot update:"):
        main(["self", "modify", *arguments])

    isolated_uv_tool["run_uv"].assert_not_called()
    assert isolated_uv_tool["receipt"].read_bytes() == receipt_before
    sources = isolated_uv_tool["receipt"].parent.parent.with_name(
        "ursa-sources"
    )
    assert not sources.exists() or not list(sources.iterdir())
    assert not _git(patch_repository, "status", "--porcelain")


@pytest.mark.parametrize("option", ["--git-repo", "--patch"])
def test_version_rejects_git_options(isolated_uv_tool, option):
    with pytest.raises(SystemExit, match="--version cannot be combined"):
        main(["self", "modify", "--version", "1.2.3", option, "some-path"])
    isolated_uv_tool["run_uv"].assert_not_called()


@pytest.mark.parametrize("option", ["--git-repo", "--ref"])
def test_empty_git_options_are_rejected(isolated_uv_tool, option):
    with pytest.raises(SystemExit, match="cannot be empty"):
        main(["self", "modify", option, ""])
    isolated_uv_tool["run_uv"].assert_not_called()


def test_missing_patch_is_rejected(isolated_uv_tool, tmp_path):
    with pytest.raises(SystemExit, match="cannot read patch"):
        main(["self", "modify", "--patch", str(tmp_path / "missing.patch")])
    isolated_uv_tool["run_uv"].assert_not_called()


@pytest.mark.parametrize("with_patches", [False, True])
@pytest.mark.parametrize(
    "repository",
    [
        "git@example.test:repos/ursa.git",
        "git@example.test:/repos/ursa.git",
        "git@example.test:~owner/repos/ursa.git",
        "git@example.test:repos/ursa.git?rev=literal-path",
        "ssh://git@example.test/repos/ursa.git",
        "ursa-test:repository",
    ],
)
def test_git_handles_repository_locations(
    isolated_uv_tool,
    patch_repository,
    monkeypatch,
    tmp_path,
    repository,
    with_patches,
):
    # Git's own URL rewrites make this an entirely local transport test.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv(
        "GIT_CONFIG_KEY_0", f"url.{patch_repository.as_uri()}.insteadOf"
    )
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", repository)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    patch = tmp_path / "change.patch"
    patch.write_text(_git(patch_repository, "diff", "base", "first"))
    checkout = _checkout_from_requirement(
        build_upgrade_requirement(
            isolated_uv_tool["receipt"],
            git_repo=repository,
            ref="base",
            patches=[patch] if with_patches else None,
        )
    )
    assert (
        _git(checkout, "config", "--get", "remote.origin.url").strip()
        == repository
    )
    assert (checkout / "message.txt").read_text() == (
        "first\n" if with_patches else "original\n"
    )


def test_git_repo_accepts_relative_paths(
    isolated_uv_tool, patch_repository, monkeypatch
):
    monkeypatch.chdir(patch_repository.parent)
    requirement = build_upgrade_requirement(
        isolated_uv_tool["receipt"], git_repo=patch_repository.name, ref="main"
    )
    checkout = _checkout_from_requirement(requirement)
    assert _git(checkout, "remote", "get-url", "origin").strip() == str(
        patch_repository
    )
    assert _git(checkout, "rev-parse", "HEAD") == _git(
        patch_repository, "rev-parse", "main"
    )


@pytest.mark.parametrize(
    ("requirement", "options", "expected"),
    [
        ('{ name = "ursa-ai" }', "", "https://pypi.org/simple"),
        (
            '{ name = "ursa-ai" }',
            '[tool.options]\nindex-url = "https://packages.example.test/simple"\n',
            "https://packages.example.test/simple",
        ),
        (
            '{ name = "ursa-ai", git = "https://example.test/fork.git?rev=main" }',
            "",
            "https://example.test/fork.git",
        ),
    ],
)
def test_status_reports_recorded_repository(
    isolated_uv_tool, monkeypatch, capsys, requirement, options, expected
):
    receipt = _receipt(isolated_uv_tool["receipt"], requirement)
    with receipt.open("a") as stream:
        stream.write(options)
    monkeypatch.setattr("ursa.cli.self._running_uv_receipt", lambda: receipt)
    main(["self", "status"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Version: ")
    assert lines[1] == f"Repository: {expected}"
    assert lines[-1] == "Patches: none"


@pytest.mark.parametrize(
    ("direct_url", "expected"),
    [
        (
            '{"url": "https://example.test/fork.git", "vcs_info": {"vcs": "git"}}',
            "https://example.test/fork.git",
        ),
        (None, "unknown"),
        ("invalid json", "unknown"),
    ],
)
def test_status_without_uv_uses_available_metadata(
    monkeypatch, capsys, direct_url, expected
):
    from ursa.cli.self import show_status

    monkeypatch.setattr("ursa.cli.self._running_uv_receipt", lambda: None)
    installed = MagicMock()
    installed.read_text.return_value = direct_url
    monkeypatch.setattr("ursa.cli.self.distribution", lambda name: installed)
    show_status()
    assert f"Repository: {expected}\n" in capsys.readouterr().out
