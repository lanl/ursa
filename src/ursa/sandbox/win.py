import json
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from ursa.sandbox.base import BaseSandbox, SandboxError, _disable_sbx_suggestion
from ursa_dev import _wxc_exec_path, install_wxc_exec


# In python>=3.12, os.listdrives() can be used instead.
def get_drives() -> list[str]:
    import ctypes
    import string

    drives = []
    bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    for letter in string.ascii_uppercase:
        if bitmask & 1:
            drives.append(f"{letter}:\\")
        bitmask >>= 1
    return drives


class WindowsSandbox(BaseSandbox):
    """MXC Sandbox on Windows."""

    @property
    def argv_prefix(self) -> list[str]:
        # MXC requires the entire command in its JSON configuration. An
        # empty prefix would silently launch the terminal outside MXC.
        raise SandboxError("Windows MXC does not support terminal sessions.")

    @property
    def cmd_template(self) -> str:
        if self.shell == "powershell":
            return "powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -Command {cmd}"
        else:  # cmd
            return 'cmd.exe /d /s /c "{cmd}"'

    @property
    def sbx_path(self) -> str:
        # TODO (alui, 12/16/2026):
        # Add wxc-exec.exe to ursa whl.
        if not _wxc_exec_path().is_file():
            try:
                print(  # noqa
                    "wxc-exec.exe not found. Attempting to install for sandboxing."
                )
                install_wxc_exec()
            except Exception:  # noqa
                raise SandboxError(
                    f"Could not download wxc-exec.exe. {_disable_sbx_suggestion}"
                )
        return str(_wxc_exec_path().resolve())

    def __init__(
        self,
        cwd: Path,
        extra_writable_paths: list[Path],
        access_network: bool = True,
        tmpdir: Path | None = None,
        timeout: int = 600_000,
        shell: Literal["cmd", "powershell"] = "cmd",
    ):
        self.cwd = cwd.resolve()
        self.shell = shell
        self.extra_writable_paths = extra_writable_paths
        self.access_network = access_network
        self.tmpdir = (tmpdir or Path(tempfile.gettempdir())).resolve()
        self.timeout = timeout

    def make_sbx_config(
        self,
        cmd: str,
        allow_network: bool = True,
        extra_writable_paths: list[Path] | None = None,
        timeout: int = 600_000,
    ):
        writable_paths = [str(self.cwd.resolve()), str(self.tmpdir.resolve())]
        if extra_writable_paths:
            writable_paths.extend(
                str(p.resolve()) for p in extra_writable_paths if p.exists()
            )
        config = {
            "version": "1.0.0",
            "containment": "processcontainer",
            "process": {
                "commandLine": self.cmd_template.format(cmd=cmd),
                "cwd": self.workspace,
                "timeout": timeout,
            },
            "filesystem": {
                # TODO: Make the readonlyPaths configurable.
                "readonlyPaths": get_drives(),
                "readwritePaths": writable_paths,
            },
            "ui": {"disable": False},
        }
        if allow_network:
            # MXC blocks outbound network access when no policy is given.
            config["network"] = {"egress": {"default": "allow"}}
        else:
            config["network"] = {
                "egress": {"default": "deny"},
                "ingress": {"default": "deny", "hostLoopback": "deny"},
            }
        return config

    def execute(self, cmd: str):
        # Close the config before MXC opens it on Windows.
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "command.json"
            content = self.make_sbx_config(
                cmd,
                allow_network=self.access_network,
                extra_writable_paths=self.extra_writable_paths,
                timeout=self.timeout,
            )
            config.write_text(json.dumps(content), encoding="utf-8")
            return subprocess.run(
                [self.sbx_path, str(config)],
                shell=False,
                check=False,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
            )

    def is_working(self) -> bool:
        return self.sbx_path is not None
