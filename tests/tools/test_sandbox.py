import pytest

from ursa.sandbox import (
    BaseSandbox,
    LinuxBwrapSandbox,
    MacSandbox,
    NoSandbox,
    SandboxError,
    WindowsSandbox,
)


@pytest.mark.parametrize(
    ("host", "backend", "program", "deny_network"),
    [
        ("Linux", LinuxBwrapSandbox, "bwrap", "--unshare-net"),
        ("Darwin", MacSandbox, "sandbox-exec", "(deny network*)"),
    ],
)
def test_factory_builds_argv_prefix(
    monkeypatch, tmp_path, host, backend, program, deny_network
):
    monkeypatch.setenv("URSA_SBX", "1")
    monkeypatch.delenv("URSA_SAFETY_LEVEL", raising=False)
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "1")
    monkeypatch.setenv("URSA_ACCESS_NETWORK", "0")
    monkeypatch.setattr("platform.system", lambda: host)
    monkeypatch.setattr(backend, "sbx_path", program)
    monkeypatch.setattr(backend, "is_working", lambda self: True)

    sandbox = BaseSandbox._get_sandbox(tmp_path, timeout=7)
    assert isinstance(sandbox, backend) and sandbox.timeout == 7
    assert sandbox.argv_prefix[0] == program and sandbox.argv_prefix[-1] == "--"
    assert deny_network in " ".join(sandbox.argv_prefix)
    monkeypatch.delenv("URSA_ACCESS_NETWORK")
    assert deny_network not in " ".join(
        BaseSandbox._get_sandbox(tmp_path).argv_prefix
    )
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setenv("URSA_ACCESS_NETWORK", "1")
    assert deny_network in " ".join(
        BaseSandbox._get_sandbox(tmp_path).argv_prefix
    )
    monkeypatch.setattr(backend, "is_working", lambda self: False)
    with pytest.raises(SandboxError, match="Could not start sandbox"):
        BaseSandbox._get_sandbox(tmp_path)


@pytest.mark.parametrize(
    ("enabled", "level"), [("0", "default"), ("1", "yolo")]
)
def test_disabled_sandbox_has_empty_prefix(
    monkeypatch, tmp_path, enabled, level
):
    monkeypatch.setenv("URSA_SBX", enabled)
    monkeypatch.setenv("URSA_SAFETY_LEVEL", level)
    monkeypatch.setattr("platform.system", lambda: "Windows")
    sandbox = BaseSandbox._get_sandbox(tmp_path)
    assert isinstance(sandbox, NoSandbox)
    assert sandbox.argv_prefix == []


@pytest.mark.parametrize("backend", [LinuxBwrapSandbox, MacSandbox])
def test_terminal_prefix_only_grants_the_requested_pty(
    tmp_path, monkeypatch, backend
):
    monkeypatch.setattr(backend, "sbx_path", "sandbox")
    sandbox = backend(tmp_path, [], tty="/dev/ttys123")
    prefix = sandbox.argv_prefix
    if isinstance(sandbox, LinuxBwrapSandbox):
        assert prefix[-5:] == ["--", "setsid", "--ctty", "--wait", "--"]
    else:
        assert '(literal "/dev/tty") (literal "/dev/ttys123")' in prefix[2]
    monkeypatch.setattr(backend, "sbx_path", None)
    with pytest.raises(SandboxError, match="not on path"):
        _ = sandbox.argv_prefix


def test_factory_builds_windows_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("URSA_SBX", "1")
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "1")
    monkeypatch.delenv("URSA_SAFETY_LEVEL", raising=False)
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr(WindowsSandbox, "is_working", lambda self: True)

    sandbox = BaseSandbox._get_sandbox(tmp_path, timeout=7)

    assert isinstance(sandbox, WindowsSandbox)
    assert sandbox.timeout == 7
    assert sandbox.access_network is True


def test_factory_cannot_disable_sandbox_under_global_network_policy(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("URSA_SBX", "0")
    monkeypatch.setenv("URSA_NETWORK_ACCESS", "0")
    monkeypatch.setenv("URSA_ACCESS_NETWORK", "1")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="incompatible with URSA_SBX=0"):
        BaseSandbox._get_sandbox(tmp_path)
