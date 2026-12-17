import json
from pathlib import Path

import pytest

from ursa.cli.config import InferenceProviderConfig
from ursa.integrations.harbor import UrsaHarborAgent
from ursa.integrations.harbor.config import (
    URSA_AGENT,
    AgentConfig,
    ModelConfig,
    load_agent_config,
    load_provider_config,
    resolve_run,
)


def provider():
    return InferenceProviderConfig.model_validate({
        "base_url": "https://example.invalid/v1",
        "api_key": {"env": "TEST_PROVIDER_TOKEN"},
        "model_provider": "openai",
    })


def test_resolution_is_lazy_and_uses_common_connection_flags(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("TEST_PROVIDER_TOKEN", raising=False)
    agent = AgentConfig(
        harbor_agent="codex",
        provider_kwargs={"lab": {"reasoning_effort": "high"}},
    )
    original = agent.model_dump()
    result = resolve_run(
        Path("task"),
        agent,
        ModelConfig(name="org/model:tag", provider="lab"),
        provider(),
        base_dir=tmp_path,
        base_url="http://127.0.0.1:8080/v1",
    )
    assert result.task == tmp_path / "task"
    assert result.agent.model_name == "openai/org/model:tag"
    assert result.agent.base_url == "http://127.0.0.1:8080/v1"
    assert result.agent.kwargs["reasoning_effort"] == "high"
    args = result.cli_args()
    assert args[args.index("--base-url") + 1] == result.agent.base_url
    assert args[args.index("--api-key-name") + 1] == "URSA_HARBOR_API_KEY"
    monkeypatch.setenv("TEST_PROVIDER_TOKEN", "not-for-cli")
    assert result.environment() == {"URSA_HARBOR_API_KEY": "not-for-cli"}
    assert "not-for-cli" not in repr(result) + json.dumps(args)
    assert agent.model_dump() == original


def test_ursa_native_model_and_endpoint_override(tmp_path, monkeypatch):
    monkeypatch.setenv("URSA_HARBOR_API_KEY", "test-key")
    result = resolve_run(
        Path("task"),
        AgentConfig(harbor_agent=URSA_AGENT, native_config={"use_web": False}),
        ModelConfig(name="test", provider="lab"),
        provider(),
        reasoning="high",
        base_url="http://relay.invalid/v1",
    )
    native = result.agent.kwargs["config"]
    assert native["llm_model"]["reasoning_effort"] == "high"
    assert native["inference_providers"]["lab"]["api_key"] == {
        "env": "URSA_HARBOR_API_KEY"
    }
    assert "base_url" not in native["inference_providers"]["lab"]
    harness = UrsaHarborAgent(
        logs_dir=tmp_path / "logs",
        model_name=result.agent.model_name,
        base_url=result.agent.base_url,
        model_api_key_name=result.agent.model_api_key_name,
        **result.agent.kwargs,
    )
    config, secrets = harness._materialize_native_config()
    assert config["llm_model"]["model"] == "test"
    assert config["llm_model"]["reasoning_effort"] == "high"
    assert (
        config["inference_providers"]["lab"]["base_url"]
        == "http://relay.invalid/v1"
    )
    assert "test-key" in secrets.values()


@pytest.mark.parametrize(
    "extension,contents",
    [
        ("json", '{"use_web": false}'),
        ("yaml", "use_web: false\n"),
        ("toml", "use_web = false\n"),
    ],
)
def test_native_file_is_relative_to_agent_file(tmp_path, extension, contents):
    native = tmp_path / f"native.{extension}"
    native.write_text(contents)
    file = tmp_path / "agent.yaml"
    file.write_text(
        f"harbor_agent: {URSA_AGENT}\nnative_config: {native.name}\n"
    )
    agent = load_agent_config(file)
    result = resolve_run(
        Path("task"),
        agent,
        ModelConfig(name="test", provider="lab"),
        provider(),
        base_dir=tmp_path / "unrelated",
    )
    assert result.agent.kwargs["config"]["use_web"] is False


def test_provider_keyring_alias_stays_a_reference(tmp_path):
    path = tmp_path / "provider.yaml"
    path.write_text("api_key: {keyring: true}\n")
    assert load_provider_config(path, "lab").api_key.keyring == "lab"


@pytest.mark.parametrize(
    "embedding,providers,hosts",
    [
        (
            {"base_url": "https://embeddings.invalid/v1"},
            {},
            ["127.0.0.1", "embeddings.invalid"],
        ),
        (
            {"inference_provider": "embedding"},
            {"embedding": {"base_url": "https://embeddings.invalid/v1"}},
            ["127.0.0.1", "embeddings.invalid"],
        ),
        ({"inference_provider": "lab"}, {}, ["127.0.0.1"]),
        ({}, {}, []),
    ],
)
def test_ursa_chat_and_embedding_allowlist(embedding, providers, hosts):
    agent = AgentConfig(
        harbor_agent=URSA_AGENT,
        native_config={
            "emb_model": {
                "model": "text-embedding-3-small",
                "model_provider": "openai",
                "api_key": {"env": "UNSET_EMBEDDING_KEY"},
                **embedding,
            },
            "inference_providers": providers,
        },
    )
    original = agent.model_dump()
    result = resolve_run(
        Path("task"),
        agent,
        ModelConfig(name="test", provider="lab"),
        provider(),
        base_url="http://127.0.0.1:8080/v1",
    )
    assert result.agent.extra_allowed_hosts == hosts
    args = result.cli_args()
    assert [
        args[index + 1]
        for index, flag in enumerate(args)
        if flag == "--allow-agent-host"
    ] == hosts
    assert agent.model_dump() == original


def test_ursa_embedding_allowlist_keeps_default_chat_endpoint():
    result = resolve_run(
        Path("task"),
        AgentConfig(
            harbor_agent=URSA_AGENT,
            native_config={
                "emb_model": {
                    "model": "openai:text-embedding-3-small",
                    "base_url": "https://embeddings.invalid/v1",
                }
            },
        ),
        ModelConfig(name="test", provider="openai"),
        InferenceProviderConfig(),
    )
    assert result.agent.extra_allowed_hosts == [
        "api.openai.com",
        "embeddings.invalid",
    ]


@pytest.mark.parametrize(
    "settings,reasoning,match",
    [
        ({"harbor_agent": "oracle"}, "high", "does not support reasoning"),
        ({"harbor_agent": "oracle"}, None, "does not support base_url"),
        (
            {"harbor_agent": "opencode", "native_config": {"foo": True}},
            None,
            "does not support native",
        ),
        (
            {"harbor_agent": "codex", "kwargs": {"invented_option": 1}},
            None,
            "Unknown option",
        ),
        (
            {"harbor_agent": "codex", "kwargs": {"reasoning_effort": "low"}},
            "high",
            "Reasoning conflicts",
        ),
    ],
)
def test_capability_and_option_validation(settings, reasoning, match):
    with pytest.raises(ValueError, match=match):
        resolve_run(
            Path("task"),
            AgentConfig.model_validate(settings),
            ModelConfig(name="test", provider="lab"),
            provider(),
            reasoning=reasoning,
        )


def test_opencode_chat_format_uses_harbor_connection_resolution(
    tmp_path, monkeypatch
):
    from harbor.agents.installed.opencode import (
        OpenCode,
        build_opencode_provider_config,
    )

    monkeypatch.setenv("URSA_HARBOR_API_KEY", "test-key")
    result = resolve_run(
        Path("task"),
        AgentConfig(
            harbor_agent="opencode",
            api_format="openai_chat_completions",
            reasoning_kwarg="variant",
        ),
        ModelConfig(name="test", provider="lab"),
        provider(),
        reasoning="medium",
    )
    harness = OpenCode(
        logs_dir=tmp_path,
        model_name=result.agent.model_name,
        base_url=result.agent.base_url,
        model_api_key_name=result.agent.model_api_key_name,
        model_api_format=result.agent.model_api_format,
        **result.agent.kwargs,
    )
    config = build_opencode_provider_config(
        model_selector=result.agent.model_name,
        connection=harness.model_connection,
        native_config={},
        explicit_env={},
        base_url=result.agent.base_url,
        model_api_key_name=result.agent.model_api_key_name,
        model_api_format=result.agent.model_api_format,
    )
    assert config["openai"]["npm"] == "@ai-sdk/openai-compatible"
    assert (
        config["openai"]["options"]["baseURL"] == "https://example.invalid/v1"
    )


@pytest.mark.parametrize(
    "option", ["base_url_env", "native_config_format", "unknown"]
)
def test_removed_or_unknown_settings_are_rejected(option):
    with pytest.raises(ValueError):
        AgentConfig.model_validate({"harbor_agent": "codex", option: "value"})


def test_local_model_template_preserves_tag_without_credentials(tmp_path):
    result = resolve_run(
        Path("task"),
        AgentConfig(
            harbor_agent=URSA_AGENT,
            model_template="{provider}/{model_provider}:{model}",
            env={"OLLAMA_CONTEXT_LENGTH": "8192"},
        ),
        ModelConfig(name="example:7b", provider="lab"),
        InferenceProviderConfig.model_validate({
            "model_provider": "ollama",
            "base_url": "http://localhost:11434",
        }),
    )
    assert result.environment() == {}
    assert "OLLAMA_CONTEXT_LENGTH=8192" in result.cli_args()
    assert "--api-key-name" not in result.cli_args()
    assert result.agent.model_name == "lab/ollama:example:7b"
    agent = UrsaHarborAgent(
        logs_dir=tmp_path,
        model_name=result.agent.model_name,
        base_url=result.agent.base_url,
        **result.agent.kwargs,
    )
    runtime, secrets = agent._materialize_native_config()
    assert runtime["llm_model"]["model"] == "ollama:example:7b"
    assert not secrets


@pytest.mark.parametrize(
    "setting,problem",
    [
        (
            "provider_kwargs: {lab: {base_url: 'https://other.invalid'}}",
            "base_url",
        ),
        ("reasoning_kwarg: effort\nkwargs: {effort: low}", "reasoning"),
        ("model_template: '{provider}/{model.name}'", "model_template"),
        ("native_config: [", "Cannot load"),
    ],
)
def test_agent_file_reports_conflicting_settings(tmp_path, setting, problem):
    path = tmp_path / "codex.yaml"
    path.write_text(f"harbor_agent: codex\n{setting}\n")
    with pytest.raises(ValueError, match=problem) as error:
        load_agent_config(path)
    assert path.name in str(error.value)


def test_provider_file_requires_a_single_mapping(tmp_path):
    path = tmp_path / "providers.yaml"
    path.write_text("- base_url: https://example.invalid\n")
    with pytest.raises(ValueError, match="mapping") as error:
        load_provider_config(path, "lab")
    assert path.name in str(error.value)


def test_embedding_allowlist_requires_a_resolvable_chat_endpoint(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        f"harbor_agent: {URSA_AGENT}\n"
        "native_config:\n"
        "  emb_model:\n"
        "    model: openai:text-embedding-3-small\n"
        "    base_url: https://embeddings.invalid/v1\n"
    )
    agent = load_agent_config(path)
    model = ModelConfig(name="test", provider="lab")
    connection = InferenceProviderConfig()
    with pytest.raises(ValueError, match="Set base_url"):
        resolve_run(tmp_path, agent, model, connection)
    with pytest.raises(ValueError, match="HTTP"):
        resolve_run(tmp_path, agent, model, connection, base_url="lab:8000")
    run = resolve_run(
        tmp_path, agent, model, connection, base_url="https://chat.invalid"
    )
    assert run.agent.extra_allowed_hosts == [
        "chat.invalid",
        "embeddings.invalid",
    ]


@pytest.mark.parametrize(
    "model,providers,problem",
    [
        ("gpt-4.1", {}, "inference_provider/model"),
        ("lab/gpt-4.1", {}, "lab"),
        ("lab/gpt-4.1", {"lab": {}}, "model_provider"),
    ],
)
def test_harbor_model_must_identify_configured_provider(
    tmp_path, model, providers, problem
):
    with pytest.raises(ValueError, match=problem):
        agent = UrsaHarborAgent(
            logs_dir=tmp_path,
            model_name=model,
            config={"inference_providers": providers},
        )
        agent._materialize_native_config()


def test_native_config_does_not_expand_host_secrets_in_command_arguments(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SECRET_TOKEN", "host-only")
    agent = UrsaHarborAgent(
        logs_dir=tmp_path,
        config={
            "mcp_servers": {
                "local": {"command": "report", "args": ["${SECRET_TOKEN}"]}
            }
        },
    )
    with pytest.raises(
        ValueError, match=r"mcp_servers\.local\.args\.0"
    ) as error:
        agent._materialize_native_config()
    assert "host-only" not in str(error.value)


def test_provider_token_is_required_only_when_launching(tmp_path, monkeypatch):
    agent = AgentConfig(harbor_agent="codex")
    run = resolve_run(
        tmp_path, agent, ModelConfig(name="test", provider="lab"), provider()
    )
    monkeypatch.setenv("TEST_PROVIDER_TOKEN", "")
    with pytest.raises(ValueError, match="lab"):
        run.environment()
    monkeypatch.setenv("TEST_PROVIDER_TOKEN", "refreshed")
    assert run.environment() == {"URSA_HARBOR_API_KEY": "refreshed"}


def test_native_provider_with_qualified_model_keeps_its_endpoint(tmp_path):
    agent = UrsaHarborAgent(
        logs_dir=tmp_path,
        model_name="lab/ollama:small",
        config={
            "inference_providers": {
                "lab": {"base_url": "http://localhost:11434"}
            }
        },
    )
    config, _ = agent._materialize_native_config()
    assert (
        config["inference_providers"]["lab"]["base_url"]
        == "http://localhost:11434"
    )
    assert config["llm_model"]["inference_provider"] == "lab"


def test_legacy_key_environment_is_isolated_for_the_runner(monkeypatch):
    from ursa.util.secrets import externalize_secret_references

    monkeypatch.setenv("MODEL_TOKEN", "private")
    config, secrets = externalize_secret_references({
        "llm_model": {"model": "openai:gpt-4.1", "api_key_env": "MODEL_TOKEN"}
    })
    model = config["llm_model"]
    reference = model["api_key"]["env"]
    assert "MODEL_TOKEN" not in json.dumps(config)
    assert "api_key_env" not in model
    assert secrets == {reference: "private"}
