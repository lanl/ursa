"""Verified download staging for builds on machines with restricted egress."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import ssl
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

import httpx


def package_environment() -> dict[str, str]:
    """Explicit package sources survive Apptainer's clean environment."""
    names = (
        "UV_DEFAULT_INDEX",
        "UV_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_FIND_LINKS",
        "UV_NO_INDEX",
        "UV_OFFLINE",
        "UV_PYTHON_INSTALL_MIRROR",
        "UV_CONCURRENT_DOWNLOADS",
        "UV_HTTP_TIMEOUT",
        "UV_HTTP_RETRIES",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "PIP_FIND_LINKS",
        "PIP_NO_INDEX",
        "NPM_CONFIG_REGISTRY",
        "npm_config_registry",
        "JULIA_PKG_SERVER",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def prefetch(
    manifest: Path,
    directory: Path,
    *,
    mirror: str | None = None,
    offline: bool = False,
) -> list[Path]:
    """Populate or verify a manifest's files, publishing only matching bytes.

    A mirror is an HTTP(S) base URL or local directory with the same relative
    paths as the manifest. Offline mode never opens a network connection.
    """
    config = json.loads(manifest.read_text())
    if (
        not isinstance(config, dict)
        or config.get("version") != 1
        or not isinstance(config.get("files"), list)
    ):
        raise ValueError(
            "Download manifest requires version 1 and a files list"
        )
    root = directory.expanduser().resolve()
    files = []
    for entry in config["files"]:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str)
            for key in ("path", "url", "sha256")
        ):
            raise ValueError(
                "Download entries require path, url, and sha256 strings"
            )
        name = entry["path"]
        path = PurePosixPath(name)
        expected = entry["sha256"]
        target = (root / name).resolve()
        if (
            not name
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or target == root
            or not target.is_relative_to(root)
            or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or urlsplit(entry["url"]).scheme not in {"http", "https"}
            or not urlsplit(entry["url"]).hostname
        ):
            raise ValueError("Invalid download path, SHA-256, or HTTP(S) URL")
        if target.is_file():
            with target.open("rb") as existing:
                if (
                    hashlib.file_digest(existing, "sha256").hexdigest()
                    == expected
                ):
                    files.append(target)
                    continue
        if offline:
            raise ValueError(f"Missing or corrupt offline download: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                if mirror and urlsplit(mirror).scheme not in {"http", "https"}:
                    with (Path(mirror).expanduser() / name).open(
                        "rb"
                    ) as source:
                        shutil.copyfileobj(source, output)
                else:
                    url = (
                        mirror.rstrip("/") + "/" + quote(name, safe="/")
                        if mirror
                        else entry["url"]
                    )
                    with httpx.stream(
                        "GET",
                        url,
                        follow_redirects=True,
                        verify=ssl.create_default_context(),
                        timeout=120,
                        headers={"User-Agent": "ursa-harbor-prefetch"},
                    ) as response:
                        response.raise_for_status()
                        for data in response.iter_bytes(1024 * 1024):
                            output.write(data)
            with temporary.open("rb") as downloaded:
                actual = hashlib.file_digest(downloaded, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for download: {name}")
            temporary.replace(target)
        except httpx.HTTPError as exc:
            # A private mirror URL may contain credentials.
            detail = (
                f"HTTP {exc.response.status_code}"
                if isinstance(exc, httpx.HTTPStatusError)
                else type(exc).__name__
            )
            raise RuntimeError(
                f"Download failed for {name} ({detail})"
            ) from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        files.append(target)
    return files
