import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest

from ursa.cli import doctor as doctor_mod
from ursa.cli import main
from ursa.cli.config import UrsaConfig
from ursa.cli.doctor import (
    CheckStatus,
    DoctorContext,
    check_embedding_models,
    check_inference_providers,
    check_llm_models,
    check_mcp_server,
    check_mcp_servers,
)
from ursa.util import inference_providers


@pytest.fixture(autouse=True)
def _inline_health_probes(monkeypatch):
    def run(probe, *args, timeout):
        result = probe(*args)
        return asyncio.run(result) if inspect.isawaitable(result) else result

    monkeypatch.setattr(doctor_mod, "run_probe_with_deadline", run)
    monkeypatch.setattr("ursa.cli.inject_truststore_into_ssl", lambda: None)


class _FakeChatModel:
    tool = False

    def invoke(self, _prompt):
        call = {"name": "ursa_health_echo", "args": {"value": "ursa"}}
        return SimpleNamespace(tool_calls=[call] if self.tool else [])

    def bind_tools(self, tools, *, tool_choice):
        assert tools[0].name == tool_choice == "ursa_health_echo"
        self.tool = True
        return self

    def with_structured_output(self, schema, **_kwargs):
        return SimpleNamespace(invoke=lambda _prompt: schema(status="ok"))


def test_shared_key_is_resolved_once_and_redacted(monkeypatch):
    token, reads = "very-secret-token", []
    monkeypatch.setattr(
        "ursa.util.secrets.get_keyring",
        lambda: SimpleNamespace(
            get_password=lambda service, username: reads.append((
                service,
                username,
            ))
            or token
        ),
    )
    config = UrsaConfig.model_validate({
        "inference_providers": {"shared": {"api_key": {"keyring": True}}},
        "llm_model": {"model": "openai:test", "inference_provider": "shared"},
    }).resolve()
    monkeypatch.setattr(
        "ursa.util.inference_providers.list_provider_models",
        lambda provider: (_ for _ in ()).throw(
            RuntimeError(f"rejected {provider.api_key.get_secret_value()}")
        ),
    )
    monkeypatch.setattr(
        type(config.llm_model),
        "init_chat_model",
        lambda _self: _FakeChatModel(),
    )
    context = DoctorContext(config)
    results = check_inference_providers(context), check_llm_models(context)
    assert reads == [("ursa", "shared")]
    assert token not in json.dumps([result.as_dict() for result in results])
    connection, listing = results[0].checks[0].checks
    assert connection.message == "rejected [REDACTED]"
    assert "rejected [REDACTED]" in listing.message


def test_doctor_probes_unreferenced_providers_with_deadlines(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    def timeout(probe, *args, timeout):
        calls.append((probe.__name__, timeout))
        raise TimeoutError("timed out")

    monkeypatch.setattr(doctor_mod, "run_probe_with_deadline", timeout)
    config = UrsaConfig.model_validate({
        "inference_providers": {"unused": {}},
        "llm_model": {"model": "openai:direct"},
    })
    result = check_inference_providers(DoctorContext(config))
    entries = {entry.name: entry for entry in result.checks}
    assert entries["unused"].status is CheckStatus.ERROR
    assert entries["openai"].status is CheckStatus.ERROR
    assert "OPENAI_API_KEY" in entries["openai"].message
    assert calls == [
        ("probe_inference_provider", 30.0),
        ("probe_model_listing", 30.0),
    ]


def test_non_mcp_http_endpoint_is_a_normal_check_failure(monkeypatch):
    class Client:
        async def get_tools(self, *, server_name):
            assert server_name == "not-mcp"
            raise ExceptionGroup(
                "unhandled errors in a TaskGroup",
                [RuntimeError("405 Method Not Allowed")],
            )

    monkeypatch.setattr(
        "ursa.util.mcp.start_mcp_client", lambda _servers: Client()
    )
    result = check_mcp_server(
        "not-mcp",
        {"transport": "streamable_http", "url": "https://google.com"},
    )
    assert result.status is CheckStatus.ERROR
    assert result.message == (
        "The endpoint does not accept MCP requests. Check that the URL "
        "points to an MCP server."
    )


@pytest.fixture
def gateway_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for probe in (
        "probe_chat_config",
        "probe_embedding_model",
        "probe_mcp_server",
    ):
        monkeypatch.setattr(doctor_mod, probe, lambda *args: "ok")
    return UrsaConfig.model_validate({
        "inference_providers": {"gateway": {}},
        "llm_model": {
            "model": "anthropic:claude",
            "inference_provider": "gateway",
        },
        "emb_model": {"model": "openai:embed", "inference_provider": "gateway"},
        "mcp_servers": {"tools": {"transport": "stdio", "command": "tool"}},
    }).resolve()


def test_complete_report_checks_every_section(monkeypatch, gateway_config):
    catalog = [
        inference_providers.ProviderModel(name) for name in ("claude", "embed")
    ]
    monkeypatch.setattr(
        inference_providers, "list_provider_models", lambda _config: catalog
    )
    report = doctor_mod.build_report(gateway_config)
    assert report.status is CheckStatus.OK
    assert "/".join(item.name for item in report.checks) == (
        "Configuration/Inference providers/LLM model/Embedding model/MCP servers"
    )
    assert [
        leaf.message for leaf in report.leaves() if leaf.name == "Model listing"
    ] == [
        "Provider returned its model list",
        "Provider returned its model list",
        "Provider advertises 'claude'",
        "Provider advertises 'embed'",
    ]
    assert doctor_mod.run_doctor(config=gateway_config) == 0


def test_unused_openai_provider_reports_listing_failure_after_connection_passes(
    monkeypatch, gateway_config
):
    openai_url = gateway_config.inference_providers["openai"].base_url

    def list_models(config):
        if config.base_url == openai_url:
            raise ConnectionError("catalog unavailable")
        return []

    monkeypatch.setattr(
        doctor_mod, "probe_inference_provider", lambda _config: "Connected"
    )
    monkeypatch.setattr(
        inference_providers, "list_provider_models", list_models
    )
    result = check_inference_providers(DoctorContext(gateway_config))
    entries = {entry.name: entry for entry in result.checks}
    assert entries["gateway"].status is CheckStatus.OK
    assert entries["openai"].status is result.status is CheckStatus.ERROR
    connection, listing = entries["openai"].checks
    assert (connection.name, connection.status) == (
        "Connection",
        CheckStatus.OK,
    )
    assert (listing.name, listing.status) == (
        "Model listing",
        CheckStatus.ERROR,
    )
    assert "catalog unavailable" in listing.message


@pytest.mark.parametrize(
    ("section_name", "model_type", "detail"),
    [
        ("LLM model", "chat", "httpx2.Client"),
        ("Embedding model", "embedding", "Model 'embed' is not available"),
    ],
)
def test_model_listing_alone_can_fail_doctor(
    monkeypatch, gateway_config, section_name, model_type, detail
):
    def list_models(config):
        if model_type == "embedding":
            return [inference_providers.ProviderModel("claude")]
        if inference_providers.model_listing_provider(config) == "anthropic":
            raise TypeError("Anthropic requires httpx2.Client")
        return [inference_providers.ProviderModel("embed")]

    monkeypatch.setattr(
        inference_providers, "list_provider_models", list_models
    )

    report = doctor_mod.build_report(gateway_config)
    assert report.status is CheckStatus.ERROR
    [(failed_section, listing)] = [
        (section.name, leaf)
        for section in report.checks
        for leaf in section.leaves()
        if leaf.status is CheckStatus.ERROR
    ]
    assert failed_section == section_name
    assert listing.name == "Model listing"
    assert f"Unable to validate {model_type} model" in listing.message
    assert detail in listing.message


def test_doctor_skips_listing_when_no_embedding_model_is_configured():
    result = check_embedding_models(DoctorContext(UrsaConfig()))
    assert result.as_dict() == {
        "name": "Embedding model",
        "status": "ok",
        "message": "No embedding model is configured",
    }


def test_doctor_skips_external_checks_when_config_is_unavailable():
    report = doctor_mod.build_report(config_error=ValueError("invalid config"))
    configuration, *external = report.checks
    assert configuration.status is CheckStatus.ERROR
    assert all(
        check.status is CheckStatus.WARN and not check.checks
        for check in external
    )


_TOKEN = "mcp-secret-token"


@pytest.mark.parametrize(
    "server",
    [
        {
            "transport": "streamable-http",
            "url": "https://example.test/mcp",
            "headers": {"Authorization": value},
        }
        for value in (
            {"env": "MCP_TOKEN", "template": "Bearer %s"},
            f"Bearer {_TOKEN}",
        )
    ]
    + [{"transport": "stdio", "command": "mcp-tool", "env": {"TOKEN": _TOKEN}}],
)
def test_mcp_redacts_all_secret_sources(monkeypatch, server):
    monkeypatch.setenv("MCP_TOKEN", _TOKEN)
    config = UrsaConfig.model_validate({
        "mcp_servers": {"tools": server}
    }).resolve()

    def reject(servers):
        configured = servers["tools"]
        values = getattr(configured, "headers", None) or configured.env
        raise RuntimeError(f"rejected {next(iter(values.values()))}")

    monkeypatch.setattr("ursa.util.mcp.start_mcp_client", reject)
    output = json.dumps(check_mcp_servers(DoctorContext(config)).as_dict())
    assert _TOKEN not in output
    assert "rejected [REDACTED]" in output


def test_invalid_literal_secret_is_not_echoed(monkeypatch, tmp_path, capsys):
    # A host config could define the missing provider or trigger live probes.
    monkeypatch.setattr("ursa.cli.config.system_config_paths", lambda: [])
    monkeypatch.setattr("ursa.cli.config.user_config_paths", lambda: [])
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm_model:\n  model: openai:test\n"
        "  inference_provider: missing-provider\n  api_key: LEAKME\n"
    )
    with pytest.raises(SystemExit, match="1"):
        main(["--config", str(path), "self", "doctor", "--json"])
    output = capsys.readouterr().out
    assert "LEAKME" not in output
    report = json.loads(output)
    assert report["status"] == "error"
    assert report["checks"][0]["name"] == "Configuration"
    assert report["checks"][0]["status"] == "error"
