from types import SimpleNamespace

from ursa.cli.config import UrsaConfig
from ursa.runtime import agent_runtime


async def test_arxiv_embedding_rerank_uses_configured_embedding(
    monkeypatch, tmp_path
):
    config = UrsaConfig(
        workspace=tmp_path,
        llm_model={"model": "fake:chat"},
        emb_model={"model": "fake:embedding", "model_provider": "openai"},
        agent_config={"arxiv": {"rerank": "embedding"}},
    )
    model = object()
    embedding = object()
    captured = {}

    class ArxivAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        agent_runtime, "agents", SimpleNamespace(ArxivAgent=ArxivAgent)
    )
    monkeypatch.setattr(
        agent_runtime, "validate_model_provider", lambda *_args: None
    )
    monkeypatch.setattr(
        agent_runtime, "enforce_model_group_policy", lambda *_args: None
    )
    monkeypatch.setattr(
        type(config.llm_model), "init_chat_model", lambda _self: model
    )
    monkeypatch.setattr(
        type(config.emb_model), "init_embedding", lambda _self: embedding
    )

    await agent_runtime._ursa_agent_factory(
        {"ursa_config": config, "agent_name": "arxiv"}, SimpleNamespace()
    )

    assert captured["rerank_embedding"] is embedding
