import asyncio
import logging
import os
import socket
import ssl
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import truststore

from ursa.util.health import (
    probe_chat_tool_use,
    probe_embedding_model,
    probe_inference_provider,
    run_probe_with_deadline,
)


def _block():
    time.sleep(60)


async def _block_async():
    await asyncio.sleep(60)


def _grouped_failure():
    raise ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("405 Method Not Allowed")],
    )


def _noisy_failure():
    print("probe stdout noise")
    print("probe stderr noise", file=sys.stderr)
    logging.getLogger("probe-noise").error("probe log noise")
    raise RuntimeError("expected probe failure")


def _check_default_ssl_context():
    context = ssl.create_default_context()
    assert isinstance(context, truststore.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    return "System trust store enabled"


def test_probe_initializes_system_trust_store():
    parent_context_type = ssl.SSLContext
    assert run_probe_with_deadline(_check_default_ssl_context, timeout=5) == (
        "System trust store enabled"
    )
    assert ssl.SSLContext is parent_context_type


@pytest.mark.parametrize("probe", [_block, _block_async])
def test_probe_deadline_terminates_blocked_work(probe):
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out after 0.05 seconds"):
        run_probe_with_deadline(probe, timeout=0.05)
    assert time.monotonic() - started < 3


def test_probe_reports_exception_group_leaf_message():
    with pytest.raises(RuntimeError, match="^405 Method Not Allowed$"):
        run_probe_with_deadline(_grouped_failure, timeout=5)


def test_probe_suppresses_child_process_output(capfd):
    with pytest.raises(RuntimeError, match="expected probe failure"):
        run_probe_with_deadline(_noisy_failure, timeout=5)
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def _provider_error(kind):
    from openai import APIConnectionError, APITimeoutError, AuthenticationError

    request = httpx.Request("GET", "https://provider.test/models")
    if kind == "auth":
        return AuthenticationError(
            "Opaque SDK error",
            response=httpx.Response(401, request=request),
            body=None,
        )
    if kind in {"permission", "rate_limit", "server"}:
        status = {"permission": 403, "rate_limit": 429, "server": 500}[kind]
        return httpx.HTTPStatusError(
            "Opaque HTTP error",
            request=request,
            response=httpx.Response(status, request=request),
        )
    if kind == "google_auth":
        from google.genai.errors import ClientError

        return ClientError(401, {"message": "Opaque SDK error"})
    if kind == "connect":
        return APIConnectionError(request=request)
    if kind == "tls":
        return ssl.SSLCertVerificationError("Certificate verification failed")
    if kind == "dns":
        return socket.gaierror("Name resolution failed")
    if kind == "timeout":
        return httpx.ConnectTimeout("Could not connect to port 401")
    if kind == "sdk_timeout":
        return APITimeoutError(request=request)
    if kind == "wrapped":
        error = RuntimeError("Request failed")
        error.__cause__ = httpx.ConnectError("Could not connect to port 401")
        return error
    return RuntimeError("Unexpected response for request 40123")


def _provider_failure(kind):
    with patch(
        "ursa.util.inference_providers.list_provider_models",
        side_effect=_provider_error(kind),
    ):
        return probe_inference_provider(SimpleNamespace())


@pytest.mark.parametrize(
    "kind, message",
    [
        ("auth", "Authentication failed"),
        ("google_auth", "Authentication failed"),
        ("permission", "Access denied"),
        ("connect", "Could not connect to the provider"),
        ("tls", "Could not connect to the provider"),
        ("dns", "Could not connect to the provider"),
        ("wrapped", "Could not connect to the provider"),
        ("timeout", "provider connection timed out"),
        ("sdk_timeout", "provider connection timed out"),
    ],
)
def test_provider_probe_distinguishes_authentication_and_connection(
    kind, message
):
    with pytest.raises(ValueError, match=message) as captured:
        _provider_failure(kind)
    assert captured.value.__context__ is None


@pytest.mark.parametrize("kind", ["rate_limit", "server", "unexpected"])
def test_provider_probe_preserves_other_errors(kind):
    error = _provider_error(kind)
    with patch(
        "ursa.util.inference_providers.list_provider_models", side_effect=error
    ):
        with pytest.raises(type(error)) as captured:
            probe_inference_provider(SimpleNamespace())
    assert captured.value is error


@pytest.mark.parametrize(
    "kind, message",
    [
        ("auth", "Authentication failed"),
        ("connect", "Could not connect to the provider"),
    ],
)
def test_provider_failure_classification_survives_subprocess(kind, message):
    with pytest.raises(RuntimeError, match=message):
        run_probe_with_deadline(_provider_failure, kind, timeout=10)


def _embedding_failure(error):
    return SimpleNamespace(
        init_embedding=lambda: SimpleNamespace(
            embed_query=lambda _: (_ for _ in ()).throw(error)
        )
    )


def test_embedding_probe_normalizes_provider_errors():
    cases = [
        (
            "401: model does not support embeddings",
            "does not support embeddings",
        ),
        ("401", "model may not support embeddings"),
        ("403 Forbidden", "model may not support embeddings"),
        ("Unauthorized", "model may not support embeddings"),
    ]
    for detail, message in cases:
        with pytest.raises(ValueError, match=message) as captured:
            probe_embedding_model(_embedding_failure(RuntimeError(detail)))
        assert captured.value.__context__ is None

    error = RuntimeError("rate limited")
    with pytest.raises(RuntimeError, match="rate limited") as captured:
        probe_embedding_model(_embedding_failure(error))
    assert captured.value is error


def test_tool_probe_requests_matching_public_tool_name():
    class RecordingModel:
        def bind_tools(self, tools, *, tool_choice):
            self.tool = tools[0]
            self.tool_choice = tool_choice
            return self

        def invoke(self, prompt):
            self.prompt = prompt
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": self.tool.name,
                        "args": {"value": "ursa"},
                    }
                ]
            )

    model = RecordingModel()
    assert (
        probe_chat_tool_use(model) == "Model returned the requested tool call"
    )
    assert model.tool.name == "ursa_health_echo"
    assert model.tool_choice == model.tool.name
    assert model.prompt == "Call ursa_health_echo with the value 'ursa'."


@pytest.mark.skipif(
    os.name != "posix", reason="invalid pass_fds is POSIX-specific"
)
def test_probe_starts_with_textual_invalid_stderr():
    script = """import sys
from ursa.util.health import run_probe_with_deadline
class Stderr:
 def write(self, text): return len(text)
 def flush(self): pass
 def fileno(self): return -1
sys.stderr = Stderr()
print(run_probe_with_deadline(str, 'connected', timeout=5))"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert (result.returncode, result.stdout.strip()) == (0, "connected")
