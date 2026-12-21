import json
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock, Timeout
from typer.testing import CliRunner

from ursa.artifacts.retention import restore_artifacts
from ursa.integrations.harbor import app
from ursa.integrations.harbor.retention import (
    RetentionPlugin,
    apply_job_retention,
    load_retention_config,
    plan_job_retention,
)


def job(tmp_path: Path):
    for name in (
        "trial/artifacts/data",
        "trial/verifier/data",
        "trial/steps/one/artifacts/data",
        "trial/steps/two/artifacts/data",
        "trial/verifier/reward.txt",
        "trial/verifier/test-stdout.txt",
        "trial/agent/trace",
        "trial/artifacts/manifest.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    result = {
        "finished_at": "2026-11-06",
        "exception_info": {"exception_type": "AgentTimeoutError"},
    }
    (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "trial/result.json").write_text(json.dumps(result))
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "retention:\n  collections: [artifacts, verifier]\n  default_action: archive\n  archive: {threads: 2, extreme: true}\n"
    )
    return policy


async def test_plugin_only_runs_after_job_end_including_failed_trials(tmp_path):
    plugin = RetentionPlugin(str(job(tmp_path)))
    await plugin.on_job_start(SimpleNamespace(job_dir=tmp_path))
    assert (tmp_path / "trial/artifacts/data").exists()
    await plugin.on_job_end(SimpleNamespace(finished_at="finished"))
    assert not (tmp_path / "trial/artifacts/data").exists()
    for name in (
        "trial/result.json",
        "trial/verifier/reward.txt",
        "trial/verifier/test-stdout.txt",
        "trial/agent/trace",
        "trial/artifacts/manifest.json",
    ):
        assert (tmp_path / name).exists()
    assert (
        json.loads((tmp_path / "retention-status.json").read_text())["status"]
        == "complete"
    )


async def test_plugin_records_failure_and_incomplete_job_preserves_files(
    tmp_path,
):
    plugin = RetentionPlugin(str(job(tmp_path)))
    await plugin.on_job_start(SimpleNamespace(job_dir=tmp_path))
    with pytest.raises(ValueError, match="finished"):
        await plugin.on_job_end(SimpleNamespace(finished_at=None))
    assert (tmp_path / "trial/artifacts/data").exists()
    assert (
        json.loads((tmp_path / "retention-status.json").read_text())["status"]
        == "failed"
    )


def test_busy_job_rejects_apply_before_scope_or_status_update(
    tmp_path, monkeypatch
):
    config = load_retention_config(job(tmp_path))
    status = tmp_path / "retention-status.json"
    status.write_text('{"status": "pending"}')
    monkeypatch.setattr(
        "ursa.integrations.harbor.retention._scope",
        lambda *args, **kwargs: pytest.fail("discovered scope while busy"),
    )
    with FileLock(tmp_path / ".retention.lock"):
        with pytest.raises(Timeout):
            apply_job_retention(tmp_path, config)
    assert status.read_text() == '{"status": "pending"}'
    assert not (tmp_path / "retention.json").exists()


def test_standalone_requires_finished_trial(tmp_path):
    policy = job(tmp_path)
    (tmp_path / "trial/result.json").write_text('{"finished_at": null}')
    with pytest.raises(ValueError, match="finished trial"):
        apply_job_retention(tmp_path, load_retention_config(policy))


@pytest.mark.parametrize("whole_trial", [False, True])
def test_cli_preview_apply_restore(tmp_path, whole_trial):
    policy = whole_trial_job(tmp_path) if whole_trial else job(tmp_path)
    runner = CliRunner()
    args = ["--run-dir", str(tmp_path), "--policy", str(policy)]
    preview = runner.invoke(app, ["artifacts", "plan", *args])
    assert preview.exit_code == 0, preview.output
    assert not (tmp_path / "retention.json").exists()
    assert runner.invoke(app, ["artifacts", "apply", *args]).exit_code == 0
    assert not (tmp_path / "trial/steps/two/artifacts").exists()
    assert (tmp_path / "trial").exists() != whole_trial
    assert runner.invoke(app, ["artifacts", "apply", *args]).exit_code == 0
    assert runner.invoke(app, ["artifacts", "plan", *args]).exit_code == 0
    assert (
        json.loads((tmp_path / "retention-status.json").read_text())["status"]
        == "complete"
    )
    result = runner.invoke(
        app,
        [
            "artifacts",
            "restore",
            "--manifest",
            str(tmp_path / "retention.json"),
            "--destination",
            str(tmp_path / "restored"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        tmp_path / "restored/trial/steps/two/artifacts/data"
    ).read_text() == "trial/steps/two/artifacts/data"


def test_policy_cannot_replace_retention_status(tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "default_action: archive\narchive:\n  path: ./retention-status.json\n"
    )
    with pytest.raises(ValueError, match="conflicts with retention status"):
        load_retention_config(policy)


def whole_trial_job(tmp_path):
    policy = job(tmp_path)
    policy.write_text(
        "collections: [trial]\ndefault_action: archive\narchive: {}\n"
    )
    for name in (
        "trial/config.json",
        "trial/lock.json",
        "trial/trial.log",
        "trial/exception.txt",
        "trial/.hidden",
        "trial/agent/db/checkpointer.db",
        "trial/steps/one/agent/trace",
        "trial/steps/two/verifier/reward.txt",
        "trial/steps/two/artifacts/manifest.json",
        "second/agent/trace",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (tmp_path / "second/result.json").write_bytes(
        (tmp_path / "trial/result.json").read_bytes()
    )
    (tmp_path / "job.log").write_text("job-level log")
    return policy


async def test_whole_trial_plugin_archives_and_restores_all_trial_files(
    tmp_path,
):
    policy = whole_trial_job(tmp_path)
    before = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for name in ("trial", "second")
        for path in (tmp_path / name).rglob("*")
        if path.is_file()
    }
    config = load_retention_config(policy)
    planned = plan_job_retention(tmp_path, config)
    assert planned.roots == ["second", "trial"]
    assert {entry.path for entry in planned.entries} == before.keys()
    assert all(entry.action == "archive" for entry in planned.entries)
    plugin = RetentionPlugin(str(policy))
    await plugin.on_job_start(SimpleNamespace(job_dir=tmp_path))
    await plugin.on_job_end(SimpleNamespace(finished_at="finished"))
    assert all(not (tmp_path / name).exists() for name in before)
    assert (tmp_path / "result.json").is_file()
    assert (tmp_path / "job.log").read_text() == "job-level log"
    with tarfile.open(tmp_path / "retained-artifacts.tar.xz") as archive:
        assert set(archive.getnames()) == before.keys()
    # A completed run stays discoverable after its trial results are removed.
    assert apply_job_retention(tmp_path, config)["status"] == "complete"
    destination = tmp_path / "restored"
    assert restore_artifacts(tmp_path / "retention.json", destination) == []
    assert {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    } == before


def test_whole_trial_resume_after_result_removal(tmp_path, monkeypatch):
    config = load_retention_config(whole_trial_job(tmp_path))
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if path == tmp_path / "trial/result.json":
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with pytest.raises(KeyboardInterrupt):
            apply_job_retention(tmp_path, config)
    assert not (tmp_path / "trial/result.json").exists()
    assert (tmp_path / "trial/trial.log").exists()
    assert apply_job_retention(tmp_path, config)["status"] == "complete"
    assert not (tmp_path / "trial/trial.log").exists()


@pytest.mark.parametrize("collections", ["[artifacts]", "[trial]"])
def test_whole_trial_rejects_unfinished_trials(tmp_path, collections):
    policy = whole_trial_job(tmp_path)
    policy.write_text(
        f"collections: {collections}\ndefault_action: archive\narchive: {{}}\n"
    )
    (tmp_path / "trial/result.json").write_text('{"finished_at": null}')
    with pytest.raises(ValueError, match="finished trial"):
        apply_job_retention(tmp_path, load_retention_config(policy))
    assert (tmp_path / "second/agent/trace").exists()
    assert not (tmp_path / "retained-artifacts.tar.xz").exists()


def test_whole_trial_rules_are_relative_to_trial_directory(tmp_path):
    policy = whole_trial_job(tmp_path)
    policy.write_text(
        "collections: [trial]\n"
        "rules:\n  - match: ['agent/**']\n    action: keep\n"
        "  - match: ['artifacts/data']\n    action: delete\n"
        "default_action: archive\narchive: {}\n"
    )
    config = load_retention_config(policy)
    apply_job_retention(tmp_path, config)
    assert (tmp_path / "trial/agent/trace").exists()
    assert not (tmp_path / "trial/artifacts/data").exists()
    with tarfile.open(tmp_path / "retained-artifacts.tar.xz") as archive:
        assert "trial/agent/trace" not in archive.getnames()
        assert "trial/artifacts/data" not in archive.getnames()
        assert "trial/steps/one/agent/trace" in archive.getnames()
        assert "trial/result.json" in archive.getnames()


def test_cannot_mix_trial_and_payload_collections(tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text("collections: [trial, artifacts]\ndefault_action: keep\n")
    with pytest.raises(ValueError, match="on its own"):
        load_retention_config(policy)


def test_whole_trial_does_not_absorb_new_trials_on_resume(tmp_path):
    config = load_retention_config(whole_trial_job(tmp_path))
    apply_job_retention(tmp_path, config)
    new_trial = tmp_path / "new-trial"
    new_trial.mkdir()
    result = new_trial / "result.json"
    result.write_text('{"finished_at": "finished"}')
    with pytest.raises(ValueError, match="policy/inventory differs"):
        apply_job_retention(tmp_path, config)
    assert result.is_file()


def test_missing_trial_result_before_cleanup_is_not_treated_as_archived(
    tmp_path, monkeypatch
):
    config = load_retention_config(whole_trial_job(tmp_path))

    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("ursa.artifacts.retention._write_archive", fail)
        with pytest.raises(OSError, match="disk full"):
            apply_job_retention(tmp_path, config)
    (tmp_path / "trial/result.json").unlink()
    with pytest.raises(ValueError, match="finished trial"):
        apply_job_retention(tmp_path, config)
    assert (tmp_path / "trial/agent/trace").is_file()


def test_delete_only_policy_protects_results_and_cannot_be_restored(tmp_path):
    policy = job(tmp_path)
    policy.write_text("collections: [verifier]\ndefault_action: delete\n")
    config = load_retention_config(policy)
    state = apply_job_retention(tmp_path, config)
    assert state["removed"] == ["trial/verifier/data"]
    assert (tmp_path / "trial/verifier/reward.txt").exists()
    assert apply_job_retention(tmp_path, config) == state
    with pytest.raises(ValueError, match="no published archive"):
        restore_artifacts(tmp_path / "retention.json", tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_resume_preserves_the_original_trial_policy(tmp_path):
    policy = whole_trial_job(tmp_path)
    apply_job_retention(tmp_path, load_retention_config(policy))
    policy.write_text("collections: [trial]\ndefault_action: delete\n")
    with pytest.raises(ValueError, match="policy"):
        apply_job_retention(tmp_path, load_retention_config(policy))
    destination = tmp_path / "restore"
    manifest = tmp_path / "retention.json"
    restore_artifacts(manifest, destination)
    trace = destination / "trial/agent/trace"
    trace.write_text("resumed session")
    with pytest.raises(FileExistsError):
        restore_artifacts(manifest, destination)
    assert trace.read_text() == "resumed session"


def test_standalone_cleanup_waits_for_job_even_after_last_trial(tmp_path):
    config = load_retention_config(job(tmp_path))
    (tmp_path / "result.json").write_text('{"finished_at": null}')
    with pytest.raises(ValueError, match="finished Harbor job"):
        apply_job_retention(tmp_path, config)
    assert (tmp_path / "trial/artifacts/data").exists()
    assert not (tmp_path / "retention.json").exists()


@pytest.mark.parametrize(
    "path",
    [
        "trial",
        "trial/steps",
        "trial/steps/one",
        "trial/artifacts",
        "retention.json",
        ".retention.lock",
    ],
)
def test_cleanup_cannot_follow_links_into_another_job(tmp_path, path):
    root = tmp_path / "run"
    policy = job(root)
    policy.write_text("default_action: delete\n")
    target = root / path
    other = tmp_path / "other"
    if target.exists():
        target.rename(other)
        sentinel = next(other.rglob("data"))
    else:
        other.write_text("other job metadata")
        sentinel = other
    before = sentinel.read_bytes()
    target.symlink_to(other)
    with pytest.raises(ValueError, match="symlink"):
        apply_job_retention(root, load_retention_config(policy))
    assert sentinel.read_bytes() == before
    assert target.is_symlink()


def test_retention_never_treats_a_linked_job_as_disposable(tmp_path):
    root = tmp_path / "run"
    config = load_retention_config(job(root))
    shortcut = tmp_path / "latest"
    shortcut.symlink_to(root)
    with pytest.raises(ValueError, match="symlink"):
        plan_job_retention(shortcut, config)
    with pytest.raises(ValueError, match="symlink"):
        apply_job_retention(shortcut, config)
    assert (root / "trial/artifacts/data").exists()
    assert not (root / "retention.json").exists()


def test_archive_stores_directory_links_without_following_them(tmp_path):
    policy = job(tmp_path)
    data = tmp_path / "trial/artifacts"
    (data / "local").mkdir()
    (data / "local/result").write_text("experiment")
    (data / "latest").symlink_to("local")
    (data / "external").symlink_to(tmp_path / "trial/agent")
    state = apply_job_retention(tmp_path, load_retention_config(policy))
    assert [warning["path"] for warning in state["link_warnings"]] == [
        "trial/artifacts/external"
    ]
    with tarfile.open(tmp_path / state["archive"]["path"]) as archive:
        assert archive.getmember("trial/artifacts/latest").linkname == "local"
        assert "trial/artifacts/external/trace" not in archive.getnames()
    assert (tmp_path / "trial/agent/trace").is_file()


def test_cleanup_can_resume_after_partial_directory_removal(
    tmp_path, monkeypatch
):
    policy = job(tmp_path)
    policy.write_text("default_action: delete\n")
    config = load_retention_config(policy)
    removed = []
    rmdir = Path.rmdir

    def interrupted(directory):
        if removed:
            raise PermissionError("read-only filesystem")
        rmdir(directory)
        removed.append(directory)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rmdir", interrupted)
        with pytest.raises(PermissionError):
            apply_job_retention(tmp_path, config)
    assert not removed[0].exists()
    assert (
        json.loads((tmp_path / "retention.json").read_text())["status"]
        == "failed"
    )
    assert apply_job_retention(tmp_path, config)["status"] == "complete"
    assert not list((tmp_path / "trial/steps").glob("*/artifacts"))


@pytest.mark.parametrize("damage", ["short", "same size", "link", "redirect"])
def test_unverified_archive_cannot_replace_trial_artifacts(
    tmp_path, monkeypatch, damage
):
    # Interrupt publication after the archive appears but before it is
    # recorded. A retry has to verify the actual members against the plan.
    policy = job(tmp_path)
    policy.write_text("default_action: archive\narchive: {path: run.tar.xz}\n")
    config = load_retention_config(policy)
    data = tmp_path / "trial/artifacts/data"
    link = data.with_name("latest")
    link.symlink_to("data")
    archive = tmp_path / "run.tar.xz"
    publish = os.link

    def interrupt(source, destination, **kwargs):
        publish(source, destination, **kwargs)
        if destination == archive:
            raise InterruptedError("publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", interrupt)
        with pytest.raises(InterruptedError):
            apply_job_retention(tmp_path, config)
    good = tmp_path / "good.tar.xz"
    archive.rename(good)
    if damage == "redirect":
        archive.symlink_to(good)
    else:
        substitute = tmp_path / "substitute"
        if damage == "link":
            substitute.symlink_to("other")
        else:
            substitute.write_bytes(
                b"x" if damage == "short" else b"x" * data.stat().st_size
            )
        member = link if damage == "link" else data
        with (
            tarfile.open(good) as original,
            tarfile.open(archive, "w:xz") as bundle,
        ):
            for name in original.getnames():
                source = tmp_path / name
                bundle.add(
                    substitute if source == member else source,
                    arcname=name,
                    recursive=False,
                )
    with pytest.raises(ValueError, match="mismatch|symlink"):
        apply_job_retention(tmp_path, config)
    assert link.read_text() == "trial/artifacts/data"
    good.replace(archive)
    assert apply_job_retention(tmp_path, config)["status"] == "complete"
    assert not data.exists()


async def test_plugin_may_not_replace_another_jobs_status(tmp_path):
    plugin = RetentionPlugin(str(job(tmp_path)))
    other = tmp_path / "other.json"
    other.write_text('{"status":"complete"}')
    status = tmp_path / "retention-status.json"
    status.symlink_to(other)
    with pytest.raises(ValueError, match="symlink"):
        await plugin.on_job_start(SimpleNamespace(job_dir=tmp_path))
    assert status.is_symlink()
    assert json.loads(other.read_text())["status"] == "complete"


@pytest.mark.parametrize(
    "policy,problem",
    [
        ("- match: ['*.log']\n  action: delete", "mapping"),
        (
            "rules:\n  - match: ['*.log']\n    action: archive",
            "archive settings",
        ),
    ],
)
def test_policy_loader_explains_incomplete_recipes(tmp_path, policy, problem):
    path = tmp_path / "retention.yaml"
    path.write_text(policy)
    with pytest.raises(ValueError, match=problem):
        load_retention_config(path)


def test_job_archive_cannot_be_published_through_a_linked_parent(tmp_path):
    policy = job(tmp_path)
    policy.write_text(
        "default_action: archive\narchive: {path: output/job.tar.xz}\n"
    )
    external = tmp_path / "external"
    external.mkdir()
    (tmp_path / "output").symlink_to(external)
    with pytest.raises(ValueError, match="parent path"):
        apply_job_retention(tmp_path, load_retention_config(policy))
    assert not list(external.iterdir())
    assert (tmp_path / "trial/artifacts/data").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
def test_job_inventory_does_not_try_to_read_named_pipes(tmp_path):
    config = load_retention_config(job(tmp_path))
    os.mkfifo(tmp_path / "trial/artifacts/output.pipe")
    with pytest.raises(ValueError, match="output.pipe"):
        plan_job_retention(tmp_path, config)
    assert not (tmp_path / "retention.json").exists()


def test_cannot_apply_a_stale_preview_to_another_run(tmp_path):
    from ursa.artifacts.retention import apply_retention

    root = tmp_path / "run"
    config = load_retention_config(job(root))
    preview = plan_job_retention(root, config)
    root.rename(tmp_path / "old")
    with pytest.raises(ValueError, match="no longer available"):
        apply_retention(preview)

    # A new job can reuse the directory name and have its own journal.
    job(root)
    apply_job_retention(root, config)
    before = (root / "retention.json").read_bytes()
    with pytest.raises(ValueError, match="another plan"):
        apply_retention(preview)
    assert (root / "retention.json").read_bytes() == before


def test_preview_cannot_mix_whole_trial_and_payload_roots(tmp_path):
    from ursa.artifacts.retention import plan_retention

    config = load_retention_config(job(tmp_path))
    with pytest.raises(ValueError, match="overlap"):
        plan_retention(
            tmp_path, config.policy, roots=["trial", "trial/artifacts"]
        )


def test_manifest_redirection_after_preview_stops_cleanup(tmp_path):
    from ursa.artifacts.retention import apply_retention

    config = load_retention_config(job(tmp_path))
    preview = plan_job_retention(tmp_path, config)
    target = tmp_path / "result.json"
    before = target.read_bytes()
    (tmp_path / "retention.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        apply_retention(preview)
    assert target.read_bytes() == before
    assert (tmp_path / "trial/artifacts/data").exists()


def test_resumed_cleanup_cannot_prune_paths_outside_the_recorded_roots(
    tmp_path,
):
    policy = job(tmp_path)
    policy.write_text("default_action: delete\n")
    config = load_retention_config(policy)
    apply_job_retention(tmp_path, config)
    manifest = tmp_path / "retention.json"
    journal = json.loads(manifest.read_text())
    deleted = next(
        entry
        for entry in journal["plan"]["entries"]
        if entry["action"] == "delete"
    )
    deleted["path"] = "trial/agent/trace"
    manifest.write_text(json.dumps(journal))
    with pytest.raises(ValueError, match="outside retention roots"):
        apply_job_retention(tmp_path, config)
    assert (tmp_path / "trial/agent/trace").is_file()


@pytest.mark.parametrize(
    "flavor,extreme", [("GNU tar", False), ("bsdtar", False), ("bsdtar", True)]
)
def test_archive_portability_when_system_tar_cannot_compress(
    tmp_path, monkeypatch, flavor, extreme
):
    # A minimal image may omit the xz executable or libarchive's xz filter.
    policy = job(tmp_path)
    policy.write_text(
        f"default_action: archive\narchive: {{threads: 1, extreme: {extreme}}}\n"
    )
    tar = tmp_path / "tar"
    tar.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = --help ]; then echo "{flavor}"; exit 0; fi\n'
        "exit 1\n"
    )
    tar.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    apply_job_retention(tmp_path, load_retention_config(policy))
    restored = tmp_path / "restore"
    restore_artifacts(tmp_path / "retention.json", restored)
    assert (
        restored / "trial/artifacts/data"
    ).read_text() == "trial/artifacts/data"
