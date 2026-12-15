import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import ursa.cli.config as config_mod


def test_editable_values_preserve_explicit_nulls_and_reject_secrets():
    config = config_mod.UrsaConfig.model_validate({"emb_model": None})

    assert config.editable_values() == {"emb_model": None}
    model = config_mod.ChatModelConfig.model_construct()
    assert model.editable_values() == {"model": "gpt-5.4"}

    config = config_mod.UrsaConfig.model_validate({
        "mcp_servers": {
            "tools": {
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "headers": None,
            }
        }
    })

    assert config.editable_values()["mcp_servers"]["tools"]["headers"] is None

    with pytest.raises(ValueError, match="Literal secrets cannot be saved"):
        config_mod.UrsaConfig.model_validate({
            "llm_model": {"model": "openai:gpt-test", "api_key": "secret"}
        }).editable_values()


def test_save_config_file_uses_the_path_format(tmp_path):
    config = config_mod.UrsaConfig.model_validate({"emb_model": None})
    path = tmp_path / "config.json"

    assert config_mod.save_config_file(path, config) == path
    assert json.loads(path.read_text()) == {"emb_model": None}


def test_interpolate_env_replaces_existing_variable(monkeypatch):
    monkeypatch.setenv("URSA_TEST_VAR", "world")

    assert config_mod.interpolate_env("hello ${URSA_TEST_VAR}") == "hello world"


def test_interpolate_env_uses_default_when_missing(
    monkeypatch,
):
    monkeypatch.delenv("URSA_MISSING_VAR", raising=False)

    assert (
        config_mod.interpolate_env("value ${URSA_MISSING_VAR:fallback}")
        == "value fallback"
    )


def test_interpolate_env_allows_colon_in_default(monkeypatch):
    monkeypatch.delenv("URSA_URL_VAR", raising=False)

    assert (
        config_mod.interpolate_env(
            "url=${URSA_URL_VAR:mysql://localhost:5432/db}"
        )
        == "url=mysql://localhost:5432/db"
    )


def test_interpolate_env_missing_variable_without_default_is_empty(
    monkeypatch,
):
    monkeypatch.delenv("URSA_EMPTY_VAR", raising=False)

    assert (
        config_mod.interpolate_env("start ${URSA_EMPTY_VAR} end")
        == "start  end"
    )


def test_deep_interp_env_recurses_nested_dictionaries(
    monkeypatch,
):
    monkeypatch.setenv("URSA_DEEP_VALUE", "galaxy")
    monkeypatch.delenv("URSA_DEEP_FALLBACK", raising=False)

    data = {
        "layer1": {
            "with_env": "prefix ${URSA_DEEP_VALUE} suffix",
            "with_default": "${URSA_DEEP_FALLBACK:nebula}",
        },
        "unchanged": 42,
    }

    result = config_mod.deep_interp_env(data)

    assert result == {
        "layer1": {
            "with_env": "prefix galaxy suffix",
            "with_default": "nebula",
        },
        "unchanged": 42,
    }
    # Confirm original structure is untouched
    assert data["layer1"]["with_env"] == "prefix ${URSA_DEEP_VALUE} suffix"


@pytest.mark.parametrize(
    ("cls", "model", "expected_model", "expected_provider"),
    [
        (
            config_mod.ModelConfig,
            "openai:gpt-5.4",
            "openai:gpt-5.4",
            None,
        ),
        (
            config_mod.ChatModelConfig,
            "openai:gpt-5.4",
            "gpt-5.4",
            "openai",
        ),
        (
            config_mod.ChatModelConfig,
            "ollama:llama3.1",
            "llama3.1",
            "ollama",
        ),
        (
            config_mod.ModelConfig,
            "ollama:nomic-embed-text:latest",
            "ollama:nomic-embed-text:latest",
            None,
        ),
        (
            config_mod.EmbModelConfig,
            "ollama:nomic-embed-text:latest",
            "nomic-embed-text:latest",
            "ollama",
        ),
    ],
)
def test_model_config_model_parsing_for_known_provider_prefix(
    cls, model, expected_model, expected_provider
):
    cfg = cls(model=model)

    assert cfg.model == expected_model
    assert cfg.model_provider == expected_provider


@pytest.mark.parametrize(
    (
        "cls",
        "model",
        "model_provider",
        "expected_model",
        "expected_provider",
        "raises_match",
    ),
    [
        (
            config_mod.ChatModelConfig,
            "claude-4.8:0",
            "anthropic",
            "claude-4.8:0",
            "anthropic",
            None,
        ),
        (
            config_mod.EmbModelConfig,
            "gemma4:latest",
            "ollama",
            "gemma4:latest",
            "ollama",
            None,
        ),
        (
            config_mod.ChatModelConfig,
            "claude-4.8:0",
            None,
            "claude-4.8:0",
            "openai",
            None,
        ),
        (
            config_mod.EmbModelConfig,
            "gemma4:latest",
            None,
            None,
            None,
            "Unable to infer model provider",
        ),
        (
            config_mod.ChatModelConfig,
            "anthropic:claude-4.8:0",
            None,
            "claude-4.8:0",
            "anthropic",
            None,
        ),
        (
            config_mod.EmbModelConfig,
            "ollama:gemma4:latest",
            None,
            "gemma4:latest",
            "ollama",
            None,
        ),
        (
            config_mod.ChatModelConfig,
            "anthropic:claude-4.8:0",
            "anthropic",
            "claude-4.8:0",
            "anthropic",
            None,
        ),
        (
            config_mod.EmbModelConfig,
            "ollama:gemma4:latest",
            "ollama",
            "gemma4:latest",
            "ollama",
            None,
        ),
    ],
)
def test_model_config_colon_model_name_handling(
    cls,
    model,
    model_provider,
    expected_model,
    expected_provider,
    raises_match,
):
    kwargs = {"model": model}
    if model_provider is not None:
        kwargs["model_provider"] = model_provider

    if raises_match is not None:
        with pytest.raises(ValueError, match=raises_match):
            cls(**kwargs)
        return

    cfg = cls(**kwargs)

    assert cfg.model == expected_model
    assert cfg.model_provider == expected_provider


@pytest.mark.parametrize(
    "cls", [config_mod.ChatModelConfig, config_mod.EmbModelConfig]
)
@pytest.mark.parametrize(
    "name", ["", "   ", " gpt-5.4", "gpt-5.4 ", "openai: gpt-5.4"]
)
def test_model_resolution_rejects_invalid_names(cls, name):
    draft = cls(model=name, model_provider="openai")
    with pytest.raises(ValueError, match="Model name"):
        draft.resolve_inference_provider({})


def test_embedding_model_provider_error_lists_supported_providers():
    with pytest.raises(ValueError) as exc_info:
        config_mod.EmbModelConfig(model="unknown:model")

    message = str(exc_info.value)
    assert "Supported providers: azure_ai, azure_openai" in message
    assert (
        "https://docs.langchain.com/oss/python/integrations/providers"
        in message
    )


def test_embedding_model_defers_provider_to_inference_provider():
    config = config_mod.EmbModelConfig(
        model="private-embedding",
        inference_provider="hosted",
    )

    assert config.model_provider is None
    assert "model_provider" not in config.model_fields_set


@pytest.mark.parametrize(
    "higher_priority",
    [
        {
            "model": "ollama:nomic-embed-text:latest",
            "base_url": "http://localhost:11434",
        },
        config_mod.EmbModelConfig(
            model="ollama:nomic-embed-text:latest",
            base_url="http://localhost:11434",
        ),
    ],
)
def test_emb_model_merge_base_url_overrides_inference_provider(
    higher_priority,
):
    base = config_mod.EmbModelConfig(
        model="text-embedding-3-large",
        model_provider="openai",
        inference_provider="openai",
    )

    merged = base.model_merge(higher_priority)

    assert merged.model == "nomic-embed-text:latest"
    assert merged.model_provider == "ollama"
    assert merged.base_url == "http://localhost:11434"
    assert merged.inference_provider is None
    assert "inference_provider" not in merged.model_fields_set
    assert merged.model_extra == {}


@pytest.mark.parametrize(
    "higher_priority",
    [
        {"inference_provider": "hosted"},
        config_mod.ChatModelConfig(
            model="gpt-5.4-mini",
            inference_provider="hosted",
        ),
    ],
)
def test_chat_model_merge_inference_provider_overrides_base_url(
    higher_priority,
):
    base = config_mod.ChatModelConfig(
        model="gpt-5.4",
        base_url="https://models.example/v1",
    )

    merged = base.model_merge(higher_priority)

    assert merged.base_url is None
    assert merged.inference_provider == "hosted"
    assert "base_url" not in merged.model_fields_set
    assert merged.model_extra == {}


def test_chat_model_merge_marks_cleared_base_url_as_unset():
    base = config_mod.ChatModelConfig(
        model="gpt-5.4",
        base_url="https://models.example/v1",
    )

    merged = base.model_merge({"inference_provider": "hosted"})

    assert merged.base_url is None
    assert merged.inference_provider == "hosted"
    assert "base_url" not in merged.model_fields_set
    assert "base_url" not in merged.model_dump(exclude_unset=True)


def test_chat_model_merge_prefers_base_url_if_override_has_both_endpoints():
    base = config_mod.ChatModelConfig(
        model="gpt-5.4",
        inference_provider="openai",
    )

    merged = base.model_merge({
        "base_url": "https://models.example/v1",
        "inference_provider": "hosted",
    })

    assert merged.base_url == "https://models.example/v1"
    assert merged.inference_provider is None
    assert "inference_provider" not in merged.model_fields_set
    assert merged.model_extra == {}


def test_chat_model_merge_preserves_values_unset_in_dict_override():
    base = config_mod.ChatModelConfig(
        model="gpt-5.4",
        base_url="https://models.example/v1",
        ssl_verify=False,
    )

    merged = base.model_merge({"max_completion_tokens": 512})

    assert merged.model == "gpt-5.4"
    assert merged.base_url == "https://models.example/v1"
    assert merged.ssl_verify is False
    assert merged.max_completion_tokens == 512
    assert merged.model_fields_set == (
        base.model_fields_set | {"max_completion_tokens"}
    )
    assert merged.model_extra == {}


def test_chat_model_merge_preserves_values_unset_in_model_override():
    base = config_mod.ChatModelConfig(
        model="gpt-5.4",
        ssl_verify=False,
    )
    override = config_mod.ChatModelConfig(
        model="gpt-5.4-mini",
        max_completion_tokens=512,
    )

    merged = base.model_merge(override)

    assert merged.model == "gpt-5.4-mini"
    assert merged.ssl_verify is False
    assert merged.max_completion_tokens == 512
    assert merged.model_fields_set == (
        base.model_fields_set | override.model_fields_set
    )


def test_model_merge_keeps_provider_defaults_resolvable():
    config = config_mod.UrsaConfig().model_merge({
        "llm_model": {"model": "openai:gpt-5.4"}
    })

    resolved = config.resolve()

    assert resolved.llm_model.inference_provider == "openai"
    assert resolved.llm_model.base_url == "https://api.openai.com/v1"
    assert resolved.llm_model.api_key.env == "OPENAI_API_KEY"


@pytest.mark.parametrize(
    (
        "base_data",
        "override_data",
        "expected_model",
        "expected_provider",
        "expected_base_url",
        "expected_inference_provider",
        "resolve_result",
        "expected_api_key_env",
        "expect_nested_type",
    ),
    [
        (
            {
                "emb_model": {
                    "model": "text-embedding-3-large",
                    "model_provider": "openai",
                    "inference_provider": "openai",
                }
            },
            {
                "emb_model": {
                    "model": "ollama:nomic-embed-text:latest",
                    "base_url": "http://localhost:11434",
                }
            },
            "nomic-embed-text:latest",
            "ollama",
            "http://localhost:11434",
            None,
            False,
            None,
            False,
        ),
        (
            {
                "emb_model": {
                    "model": "ollama:nomic-embed-text:latest",
                    "base_url": "http://localhost:11434",
                }
            },
            {
                "emb_model": {
                    "model": "text-embedding-3-large",
                    "model_provider": "openai",
                    "inference_provider": "openai",
                }
            },
            "text-embedding-3-large",
            "openai",
            None,
            "openai",
            False,
            None,
            False,
        ),
        (
            {
                "emb_model": {
                    "model": "text-embedding-3-large",
                    "model_provider": "openai",
                }
            },
            {
                "emb_model": {
                    "model": "ollama:nomic-embed-text:latest",
                    "base_url": "http://localhost:11434",
                }
            },
            "nomic-embed-text:latest",
            "ollama",
            "http://localhost:11434",
            None,
            False,
            None,
            False,
        ),
        (
            {},
            {
                "emb_model": {
                    "model": "text-embedding-3-large",
                    "model_provider": "openai",
                    "inference_provider": "openai",
                }
            },
            "text-embedding-3-large",
            "openai",
            "https://api.openai.com/v1",
            "openai",
            True,
            "OPENAI_API_KEY",
            False,
        ),
        (
            {},
            {
                "emb_model": {
                    "model": "ollama:nomic-embed-text:latest",
                    "base_url": "http://localhost:11434",
                }
            },
            "nomic-embed-text:latest",
            "ollama",
            "http://localhost:11434",
            None,
            False,
            None,
            True,
        ),
    ],
)
def test_ursa_config_emb_model_layering(
    base_data,
    override_data,
    expected_model,
    expected_provider,
    expected_base_url,
    expected_inference_provider,
    resolve_result,
    expected_api_key_env,
    expect_nested_type,
):
    base = config_mod.UrsaConfig.model_validate(base_data)

    merged = base.model_merge(override_data)

    if resolve_result:
        merged = merged.resolve()

    assert merged.emb_model is not None
    if expect_nested_type:
        assert isinstance(merged.emb_model, config_mod.EmbModelConfig)
    assert merged.emb_model.model == expected_model
    assert merged.emb_model.model_provider == expected_provider
    assert merged.emb_model.base_url == expected_base_url
    assert merged.emb_model.inference_provider == expected_inference_provider
    if expected_api_key_env is not None:
        assert merged.emb_model.api_key.env == expected_api_key_env


def test_ursa_config_merges_multiple_embedding_model_layers():
    merged = config_mod.UrsaConfig().model_merge(
        {
            "emb_model": {
                "model": "text-embedding-3-large",
                "model_provider": "openai",
                "inference_provider": "openai",
            }
        },
        {
            "emb_model": {
                "model": "ollama:nomic-embed-text:latest",
                "base_url": "http://localhost:11434",
            }
        },
    )
    assert isinstance(merged.emb_model, config_mod.EmbModelConfig)
    assert merged.emb_model.model == "nomic-embed-text:latest"
    assert merged.emb_model.model_provider == "ollama"
    assert merged.emb_model.base_url == "http://localhost:11434"
    assert merged.emb_model.inference_provider is None


@pytest.mark.parametrize(
    "override",
    [{"emb_model": None}, {"emb_model": None}],
    ids=["mapping", "config"],
)
def test_ursa_config_merge_can_disable_embedding_model(override):
    original = config_mod.UrsaConfig(
        emb_model={"model": "openai:original-embedding", "dimensions": 128}
    )

    merged = original.model_merge(override)

    assert merged.emb_model is None
    assert "emb_model" in merged.model_fields_set
    assert merged.model_dump(exclude_unset=True)["emb_model"] is None
    assert original.emb_model.model == "original-embedding"
    assert original.emb_model.dimensions == 128


def test_ursa_config_merge_can_reenable_embedding_after_explicit_null():
    original = config_mod.UrsaConfig(
        emb_model={"model": "openai:original-embedding", "dimensions": 128}
    )

    merged = original.model_merge(
        {"emb_model": None},
        {"emb_model": {"model": "openai:replacement-embedding"}},
    )

    assert merged.emb_model.model == "replacement-embedding"
    assert "dimensions" not in merged.emb_model.model_extra


def test_ursa_config_merge_rejects_null_for_required_llm_model():
    with pytest.raises(ValidationError) as exc_info:
        config_mod.UrsaConfig().model_merge({"llm_model": None})

    assert exc_info.value.errors()[0]["loc"] == ("llm_model",)


def test_ursa_config_deep_merges_mapping_field():
    base = config_mod.UrsaConfig(
        agent_config={"research": {"temperature": 0.5}}
    )

    merged = base.model_merge({"agent_config": {"research": {"max_steps": 10}}})

    assert merged.agent_config == {
        "research": {"temperature": 0.5, "max_steps": 10}
    }


def test_ursa_config_merge_replaces_mapping_with_none():
    base = config_mod.UrsaConfig(
        agent_config={"research": {"temperature": 0.5}}
    )

    merged = base.model_merge({"agent_config": None})

    assert merged.agent_config == {}


def test_ursa_config_deep_merges_inference_provider_catalog():
    base = config_mod.UrsaConfig(
        inference_providers={
            "hosted": config_mod.InferenceProviderConfig(
                base_url="https://models.example/v1"
            )
        }
    )

    merged = base.model_merge({
        "inference_providers": {
            "local": {
                "base_url": "http://localhost:11434",
                "ssl_verify": False,
            }
        }
    })

    assert merged.inference_providers["hosted"].base_url == (
        "https://models.example/v1"
    )
    assert merged.inference_providers["local"].base_url == (
        "http://localhost:11434"
    )
    assert merged.inference_providers["local"].ssl_verify is False


def test_ursa_config_merges_provider_catalogs_across_layers():
    merged = config_mod.UrsaConfig().model_merge(
        {
            "inference_providers": {
                "shared": {"base_url": "https://models.example/v1"}
            }
        },
        {
            "inference_providers": {
                "shared": {"ssl_verify": False},
                "local": {"base_url": "http://localhost:11434"},
            }
        },
    )

    assert merged.inference_providers["shared"].base_url == (
        "https://models.example/v1"
    )
    assert merged.inference_providers["shared"].ssl_verify is False
    assert merged.inference_providers["local"].base_url == (
        "http://localhost:11434"
    )


def test_ursa_config_recursively_uses_nested_model_merge():
    base = config_mod.UrsaConfig(
        agent_config={
            "nested": {
                "model": config_mod.ModelConfig(
                    model="openai:old-model",
                    base_url="https://old.example/v1",
                )
            }
        }
    )

    merged = base.model_merge({
        "agent_config": {
            "nested": {
                "model": {
                    "model": "bedrock:new-model",
                    "inference_provider": "bedrock",
                }
            }
        }
    })
    model = merged.agent_config["nested"]["model"]

    assert isinstance(model, config_mod.ModelConfig)
    assert model.model == "bedrock:new-model"
    assert model.inference_provider == "bedrock"
    assert model.base_url is None
    assert "base_url" not in model.model_fields_set
    assert base.agent_config["nested"]["model"].base_url == (
        "https://old.example/v1"
    )


def test_ursa_config_merge_accepts_concrete_path_field():
    workspace = Path("/tmp/ursa-workspace")

    merged = config_mod.UrsaConfig().model_merge({"workspace": workspace})

    assert merged.workspace == workspace


def test_ursa_config_merge_rejects_unknown_field():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        config_mod.UrsaConfig().model_merge({"unknown": "value"})


def test_ursa_config_merge_tracks_sparse_fields():
    merged = config_mod.UrsaConfig().model_merge({"group": "science"})

    assert merged.group == "science"
    assert merged.workspace == Path(".")
    assert merged.model_fields_set == {"group"}


def test_chat_model_initialization_returns_factory_result(monkeypatch):
    sentinel = object()
    calls = []
    monkeypatch.setattr(
        "langchain.chat_models.init_chat_model",
        lambda **kwargs: calls.append(kwargs) or sentinel,
    )

    result = config_mod.ChatModelConfig(
        model="model",
        model_provider="custom",
    ).init_chat_model()

    assert result is sentinel
    assert calls == [{"model": "model", "model_provider": "custom"}]


def test_anthropic_chat_model_gets_max_tokens_not_max_completion_tokens():
    kwargs = config_mod.ChatModelConfig(
        model="anthropic:claude-opus-5-5", max_completion_tokens=16000
    ).kwargs

    # ChatAnthropic would forward an unknown max_completion_tokens field to
    # the Anthropic API, which rejects it.
    assert kwargs["max_tokens"] == 16000
    assert "max_completion_tokens" not in kwargs


def test_ursa_config_from_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("group: science\n", encoding="utf-8")

    config = config_mod.UrsaConfig.from_file(path)

    assert config.group == "science"


def test_ursa_user_config_merges_system_and_user_layers(tmp_path, monkeypatch):
    class CustomUrsaConfig(config_mod.UrsaConfig):
        pass

    system = tmp_path / "system.yaml"
    user = tmp_path / "user.yaml"
    system.write_text(
        "group: system\nagent_config:\n  chat:\n    system: true\n",
        encoding="utf-8",
    )
    user.write_text(
        "group: user\nagent_config:\n  chat:\n    user: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "system_config_paths", lambda: [system])
    monkeypatch.setattr(config_mod, "user_config_paths", lambda: [user])

    config = CustomUrsaConfig.user_config(resolve=False)

    assert isinstance(config, CustomUrsaConfig)
    assert config.group == "user"
    assert config.agent_config == {"chat": {"system": True, "user": True}}


def test_ursa_user_config_resolves_by_default(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    user.write_text("use_web: true\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "system_config_paths", lambda: [])
    monkeypatch.setattr(config_mod, "user_config_paths", lambda: [user])
    monkeypatch.setattr(
        config_mod, "enforce_group_base_url_policy", lambda *_: None
    )

    unresolved = config_mod.UrsaConfig.user_config(resolve=False)
    resolved = config_mod.UrsaConfig.user_config()

    assert unresolved.agent_config == {}
    assert resolved.agent_config == {
        "chat": {"use_web": True},
        "execute": {"use_web": True},
        "deep_review": {"use_web": True},
        "prompt": {"use_web": True},
    }
