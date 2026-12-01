from types import SimpleNamespace

from pydantic import SecretStr

from ursa.cli.config import InferenceProviderConfig
from ursa.util.secrets import config_secret_redactor


def test_redactor_collects_nested_config_and_captures_values_once(monkeypatch):
    monkeypatch.setenv("TEST_TOKEN", "env-secret")
    reads = []
    monkeypatch.setattr(
        "ursa.util.secrets.get_keyring",
        lambda: SimpleNamespace(
            get_password=lambda service, username: reads.append((
                service,
                username,
            ))
            or "keyring-secret"
        ),
    )
    config = {
        "inference_providers": {
            "pending": InferenceProviderConfig(
                api_key=SecretStr("pending-secret")
            ),
        },
        "mcp_servers": {
            "tools": {
                "headers": {
                    "Authorization": {
                        "keyring": True,
                        "template": "Token <%s>",
                    },
                    "X-Api-Key": {"env": "TEST_TOKEN"},
                },
                "env": {"TOKEN": "stdio-secret"},
            },
        },
    }
    redact = config_secret_redactor(config)
    monkeypatch.setenv("TEST_TOKEN", "changed-secret")
    message = "pending-secret env-secret Token <keyring-secret> keyring-secret stdio-secret"
    assert redact(message) == " ".join(["[REDACTED]"] * 5)
    assert redact("keyring-secret") == "[REDACTED]"
    assert reads == [("ursa", "tools")]


def test_missing_reference_does_not_hide_other_secrets(monkeypatch):
    monkeypatch.delenv("MISSING_TEST_TOKEN", raising=False)
    redact = config_secret_redactor({
        "missing": {"env": "MISSING_TEST_TOKEN"},
        "pending": SecretStr("pending-secret"),
        "headers": {"Authorization": "Bearer header-secret", "Empty": ""},
    })
    assert redact("pending-secret Bearer header-secret header-secret") == (
        "[REDACTED] [REDACTED] [REDACTED]"
    )
