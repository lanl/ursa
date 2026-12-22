# TODO
# - [X] run_command tool
# - flags, env vars, config:
#     - [ ] `-s/--sandbox-mode`: workspace-write, full-access, read-only
#     - [ ] `--safety-level`: auto (disable if sandbox is working), high, low


import os
import platform
import signal
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

_disable_sbx_suggestion = """
Consider setting the environment variable \
URSA_SBX=0 to disable sandboxing.

For windows (powershell):
setx URSA_SBX=0

For Linux/MacOS, add the following to ~/.bashrc, ~/.zshrc, or ~/.tcshrc:
export URSA_SBX=0
""".strip()


def network_access_enabled() -> bool:
    """Return whether URSA's global network policy permits network access."""
    return os.getenv("URSA_NETWORK_ACCESS", "1") == "1"


def command_safety_level(level: str | None = None) -> str:
    if level is None:
        level = os.getenv("URSA_SAFETY_LEVEL", "default")
    return level.strip().lower()


def sandbox_enabled() -> bool:
    return (
        os.getenv("URSA_SBX", "1") == "1" and command_safety_level() != "yolo"
    )


def terminal_sessions_supported() -> bool:
    """Windows MXC can run individual commands but cannot host a session."""
    return platform.system() != "Windows" or not sandbox_enabled()


def validate_network_sandbox_configuration() -> None:
    """Reject no-network settings that cannot provide command isolation."""
    if network_access_enabled():
        return
    policy = "URSA_NETWORK_ACCESS=0"
    if os.getenv("URSA_SBX", "1") != "1":
        raise RuntimeError(
            f"{policy} is incompatible with URSA_SBX=0 because command "
            "network isolation requires the sandbox. Set URSA_SBX=1, or "
            "unset URSA_NETWORK_ACCESS if network "
            "isolation is not wanted."
        )
    if command_safety_level() == "yolo":
        raise RuntimeError(
            f"{policy} is incompatible with URSA_SAFETY_LEVEL=yolo because "
            "yolo disables the command sandbox. Use URSA_SAFETY_LEVEL=none "
            "to skip model safety checks while retaining URSA_SBX=1, or "
            "unset the network policy variables."
        )


def parse_extra_writable_paths(
    env_var: str = "URSA_EXTRA_WRITABLE_PATHS",
) -> list[Path]:
    extra_writable_paths = os.getenv(env_var)
    if extra_writable_paths is None or extra_writable_paths.strip() == "":
        return []
    else:
        delim = ";" if os.name == "nt" else ":"
        return [
            r
            for p in extra_writable_paths.strip().split(delim)
            if (r := Path(p).expanduser().resolve()).exists()
        ]


class SandboxError(Exception):
    """Raised when sandbox run is unsuccessful."""


class BaseSandbox(ABC):
    cwd: Path
    timeout: int
    shell: str

    @staticmethod
    def _get_sandbox(
        cwd: str | Path = ".", timeout: int = 600000, *, tty: str | None = None
    ) -> "BaseSandbox":
        """Select the host backend and verify it can enforce its policy."""
        from ursa.sandbox.linux import LinuxBwrapSandbox
        from ursa.sandbox.mac import MacSandbox
        from ursa.sandbox.win import WindowsSandbox

        validate_network_sandbox_configuration()
        workspace = Path(cwd)
        if not sandbox_enabled():
            return NoSandbox(workspace, timeout)
        host = platform.system()
        backend = {
            "Darwin": MacSandbox,
            "Linux": LinuxBwrapSandbox,
            "Windows": WindowsSandbox,
        }.get(host)
        if backend is None:
            raise SandboxError(
                f"Unsupported platform {host} for sandboxing. {_disable_sbx_suggestion}"
            )
        backend_kwargs = {
            "cwd": workspace,
            "timeout": timeout,
            "access_network": network_access_enabled()
            and os.getenv("URSA_ACCESS_NETWORK", "1") == "1",
            "extra_writable_paths": parse_extra_writable_paths(),
        }
        if host != "Windows":
            backend_kwargs["tty"] = tty
        sandbox = backend(
            **backend_kwargs,
        )
        if not sandbox.is_working():
            raise SandboxError(
                f"Could not start sandbox: {sandbox.backend}. {_disable_sbx_suggestion}"
            )
        return sandbox

    @property
    @abstractmethod
    def argv_prefix(self) -> list[str]:
        """Arguments to prepend to a program and its arguments."""

    def execute(self, cmd: str) -> subprocess.CompletedProcess[str]:
        prefix = self.argv_prefix
        return _run_process_group(
            [*prefix, self.shell, "-c", cmd] if prefix else cmd,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=not prefix,
            capture_output=True,
            timeout=self.timeout,
            cwd=self.workspace,
        )

    @abstractmethod
    def is_working(self) -> bool: ...

    @property
    def backend(self) -> str:
        return type(self).__name__

    @property
    def workspace(self) -> str:
        return str(self.cwd.resolve())


def _run_process_group(cmd: str | list[str], **kwargs):
    """Run a shell command, killing its POSIX process group on interruption."""
    if os.name == "nt":
        return subprocess.run(cmd, check=False, **kwargs)

    timeout = kwargs.pop("timeout")
    kwargs.pop("capture_output", None)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        **kwargs,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Restricted hosts may forbid group signaling; still terminate the
            # direct process rather than leaving everything running.
            process.kill()
        process.wait()
        raise
    return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)


class NoSandbox(BaseSandbox):
    def __init__(self, cwd: Path, timeout: int = 600000):
        self.cwd = cwd
        self.timeout = timeout

    @property
    def argv_prefix(self) -> list[str]:
        return []

    def is_working(self) -> bool:
        return True
