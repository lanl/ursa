import pytest


@pytest.fixture(params=["process", "ghostty"])
def terminal_backend(request, monkeypatch, terminal_sandbox):
    from ursa.tools.terminal import term_manager

    if request.param == "ghostty":
        monkeypatch.setenv("URSA_TERM_BACKEND", "auto")
        if not term_manager.supports_screen():
            pytest.skip()
    monkeypatch.setenv("URSA_TERM_BACKEND", request.param)
    return request.param
