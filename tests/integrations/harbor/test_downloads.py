"""Verify offline staging without depending on external download sites."""

import hashlib
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from typer.testing import CliRunner

from ursa.integrations.harbor import app
from ursa.integrations.harbor.downloads import prefetch


def manifest(tmp_path, **overrides):
    path = tmp_path / "downloads.json"
    entry = {
        "path": "docs/manual.pdf",
        "url": "https://unreachable.invalid/manual.pdf",
        "sha256": hashlib.sha256(b"verified manual").hexdigest(),
    }
    entry.update(overrides)
    path.write_text(json.dumps({"version": 1, "files": [entry]}))
    return path


def test_http_mirror_and_disconnected_cache(tmp_path):
    mirror = tmp_path / "mirror"
    (mirror / "docs").mkdir(parents=True)
    (mirror / "docs/manual.pdf").write_bytes(b"verified manual")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(SimpleHTTPRequestHandler, directory=str(mirror)),
    )
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    config = manifest(tmp_path)
    destination = tmp_path / "staged"
    try:
        # A private mirror path may contain a token. Report the HTTP status
        # without exposing the mirror URL in the CLI or retained job logs.
        with pytest.raises(RuntimeError, match="HTTP 404") as error:
            prefetch(
                config,
                destination,
                mirror=f"http://127.0.0.1:{server.server_port}/private-token",
            )
        assert "private-token" not in str(error.value)
        files = prefetch(
            config, destination, mirror=f"http://127.0.0.1:{server.server_port}"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert files == [destination / "docs/manual.pdf"]
    assert files[0].read_bytes() == b"verified manual"
    assert prefetch(config, destination, offline=True) == files
    assert prefetch(config, destination) == files
    files[0].write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Missing or corrupt"):
        prefetch(config, destination, offline=True)
    assert prefetch(config, destination, mirror=str(mirror)) == files


def test_bad_download_preserves_original_and_cleans_temporary(tmp_path):
    mirror = tmp_path / "mirror"
    destination = tmp_path / "staged"
    for root in (mirror, destination):
        (root / "docs").mkdir(parents=True)
    (mirror / "docs/manual.pdf").write_bytes(b"wrong download")
    existing = destination / "docs/manual.pdf"
    existing.write_bytes(b"old version")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prefetch(manifest(tmp_path), destination, mirror=str(mirror))
    assert existing.read_bytes() == b"old version"
    assert list(existing.parent.iterdir()) == [existing]


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "docs/../../escape", "."]
)
def test_reject_escaping_path(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid download"):
        prefetch(manifest(tmp_path, path=name), tmp_path / "staged")


def test_reject_symlink_escape(tmp_path):
    destination = tmp_path / "staged"
    destination.mkdir()
    (destination / "docs").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Invalid download"):
        prefetch(manifest(tmp_path), destination)


def test_prefetch_cli_stages_files_for_offline_use(tmp_path):
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    destination = tmp_path / "staged"
    command = [
        "prefetch",
        str(manifest(tmp_path)),
        "--directory",
        str(destination),
    ]
    runner = CliRunner()
    mirror_args = ["--mirror", str(mirror)]
    assert runner.invoke(app, [*command, "--offline"]).exit_code == 1

    (mirror / "docs").mkdir()
    (mirror / "docs/manual.pdf").write_bytes(b"verified manual")
    result = runner.invoke(app, [*command, *mirror_args])
    assert result.exit_code == 0
    assert str(destination / "docs/manual.pdf") in result.stdout
    assert runner.invoke(app, [*command, "--offline"]).exit_code == 0


@pytest.mark.parametrize(
    "config,problem",
    [
        ({"version": 2, "files": []}, "version 1"),
        (
            {
                "version": 1,
                "files": [{"path": "manual", "url": "https://example.invalid"}],
            },
            "sha256",
        ),
    ],
)
def test_prefetch_cli_rejects_unversioned_or_unpinned_downloads(
    tmp_path, config, problem
):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "downloads"
    result = CliRunner().invoke(
        app, ["prefetch", str(path), "--directory", str(output)]
    )
    assert result.exit_code == 1
    assert problem in result.stderr
    assert not output.exists()
