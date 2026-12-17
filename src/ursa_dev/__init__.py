import platform
import shutil
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.request import urlretrieve
from zipfile import ZipFile

import truststore
from tqdm import tqdm
from typer import Argument, Option, Typer

app = Typer()

default_mxc_version = "1.2.0"


def download(url: str, output: Path):
    bar = None

    def progress(block_num: int, block_size: int, total_size: int):
        nonlocal bar
        if bar is None:
            bar = tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc="Downloading",
            )
        bar.update(block_num * block_size - bar.n)
        sys.stderr.flush()

    try:
        urlretrieve(url, output, reporthook=progress)
    finally:
        if bar is not None:
            bar.close()


mxc_release_binaries_zip_url_template = "https://github.com/microsoft/mxc/releases/download/v{version}/mxc-release-binaries.zip"


@app.command()
def wxc_exec_dir():
    print(_wxc_exec_dir())  # noqa


@app.command()
def wxc_exec_path():
    print(_wxc_exec_path())  # noqa


def _wxc_exec_dir() -> Path:
    arch = platform.machine().lower()
    root = files("ursa_dev")
    assert isinstance(root, Path)
    return root / "bin" / arch


def _wxc_exec_path() -> Path:
    return _wxc_exec_dir() / "wxc-exec.exe"


@app.command()
def install_wxc_exec(
    url: Annotated[
        str | None,
        Argument(
            help="URL to zipped mxc release binaries. Defaults to https://github.com/microsoft/mxc/releases/download/v1.2.0/mxc-release-binaries.zip"
        ),
    ] = None,
    version: Annotated[str, Option(help="mxc version.")] = default_mxc_version,
):
    truststore.inject_into_ssl()

    mxc_release_binaries_zip_url = (
        url or mxc_release_binaries_zip_url_template.format(version=version)
    )
    arch = platform.machine().lower()
    if arch not in ("arm64", "amd64"):
        raise ValueError(f"Arch {arch} supported -- must be arm64 or amd64.")

    with TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "mxc.zip"
        download(mxc_release_binaries_zip_url, zip_path)

        print("Extracting contents")  # noqa
        extract_dir = Path(tmpdir) / "mxc"
        with ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
            _wxc_exec_dir().mkdir(parents=True, exist_ok=True)
            shutil.move(
                extract_dir
                / ("arm64" if arch == "arm64" else "x64")
                / "wxc-exec.exe",
                _wxc_exec_path(),
            )
        print("Installed to ", _wxc_exec_path())  # noqa


@app.command()
def show_url(version: str = default_mxc_version):
    print(mxc_release_binaries_zip_url_template.format(version=version))  # noqa


def main():
    app()
