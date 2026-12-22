import asyncio
import base64
import json
import shlex
import signal
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.runnables import (
    RunnableConfig,
    RunnableLambda,
)
from langchain_core.tools import tool
from langgraph.checkpoint.base import empty_checkpoint
from packaging.requirements import Requirement
from typer.testing import CliRunner

from ursa.agents import BaseAgent
from ursa.cli import agent_management
from ursa.integrations import harbor as harbor_integration
from ursa.integrations.harbor import (
    UrsaHarborAgent,
    _jsonl_token_usage,
    make_harbor_agent,
)
from ursa.integrations.harbor.network_proxy import SocksProxy
from ursa.integrations.harbor.runner import _run as _runner_run
from ursa.util import Checkpointer
from ursa.util.events import AgentEvents


@dataclass
class Artifact:
    path: Path
    content: bytes


@tool
async def runner_artifact(name: str) -> Artifact:
    """Return a binary artifact through the runner's tool lifecycle."""
    return Artifact(Path(name), b"result")


class HarborLifecycleAgent(BaseAgent):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.lifecycle_model = FakeMessagesListChatModel(
            responses=[
                AIMessage(
                    content="runner answer",
                    usage_metadata={
                        "input_tokens": 12,
                        "output_tokens": 7,
                        "total_tokens": 19,
                    },
                    response_metadata={
                        "token_usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 7,
                            "completion_tokens_details": {
                                "reasoning_tokens": 4
                            },
                            "prompt_tokens_details": {"cached_tokens": 6},
                        }
                    },
                )
            ]
        )

    def _build_graph(self) -> None:
        pass

    async def _ainvoke(self, inputs: Any, **config: Any) -> dict[str, Any]:
        async def lifecycle(
            _inputs: Any, config: RunnableConfig
        ) -> dict[str, Any]:
            await AgentEvents(agent="ExecutionAgent", config=config).aemit(
                "Inspecting the workspace", stage="work"
            )
            answer = await self.lifecycle_model.ainvoke([], config=config)
            if any(
                getattr(message, "content", None) == "fail after usage"
                for message in _inputs.get("messages", [])
            ):
                raise RuntimeError("agent failed after chat")
            artifact = await runner_artifact.ainvoke(
                "report.txt", config=config
            )
            await self.checkpointer.conn.execute(
                "CREATE TABLE runner_probe (value TEXT)"
            )
            await self.checkpointer.conn.execute(
                "INSERT INTO runner_probe VALUES ('persisted')"
            )
            return {"answer": answer.content, "tool": artifact}

        return (
            await RunnableLambda(lifecycle)
            .with_config({"run_name": "runner_lifecycle"})
            .ainvoke(inputs, config=self.build_config(**config))
        )

    def format_result(self, result: dict[str, Any]) -> str:
        return str(result["answer"])


class SetupFailingAgent(BaseAgent):
    connection: ClassVar[Any | None] = None

    def __init__(self, *, checkpointer: Any, **kwargs: Any) -> None:
        type(self).connection = checkpointer.conn
        raise RuntimeError("agent setup failed")

    def _build_graph(self) -> None:
        pass


def _native_config_file(path: Path) -> Path:
    path.write_text(
        "llm_model:\n  model: gpt-4.1-nano\n  model_provider: openai\nagent_config:\n  harbor_lifecycle:\n    enable_metrics: false\n"
    )
    return path


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _checkpoint(trial: Path) -> Path:
    path = trial / "agent/db/checkpointer.db"
    checkpointer = Checkpointer.from_workspace(trial / "agent")
    checkpointer.put(
        {"configurable": {"thread_id": "trial-thread", "checkpoint_ns": ""}},
        empty_checkpoint(),
        {},
        {},
    )
    checkpointer.conn.close()
    return path


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setattr(
        harbor_integration.shutil, "which", lambda command: f"/bin/{command}"
    )


def test_native_config_records_evaluation_group(tmp_path):
    config = _native_config_file(tmp_path / "ursa.yaml")
    config.write_text(config.read_text() + "group: science\nrag_tools: []\n")
    agent = UrsaHarborAgent(
        logs_dir=tmp_path / "agent",
        environment_logs_dir=tmp_path / "agent",
        config=config,
    )
    runtime, _ = agent._materialize_native_config()
    assert runtime["group"] == agent._runtime_group == "science"


@pytest.mark.parametrize("inline", [False, True])
def test_native_config_accepts_file_and_inline_sources(tmp_path, inline):
    native = {
        "llm_model": {
            "model": "gpt-4.1-nano",
            "model_provider": "openai",
        }
    }
    source: Path | dict[str, Any]
    if inline:
        source = native
    else:
        source = _native_config_file(tmp_path / "ursa.yaml")
    agent = UrsaHarborAgent(
        logs_dir=tmp_path / "agent",
        environment_logs_dir=tmp_path / "agent",
        config=source,
    )

    runtime, _ = agent._materialize_native_config()

    assert agent.capabilities.native_config
    assert runtime["llm_model"]["model"] == "gpt-4.1-nano"


@pytest.mark.parametrize(
    ("native_config", "provider"),
    [
        (
            {
                "inference_providers": {
                    "research-gateway": {
                        "model_provider": "openai",
                        "api_key": {"keyring": True},
                    }
                },
                "llm_model": {
                    "model": "gpt-4.1-nano",
                    "inference_provider": "research-gateway",
                },
            },
            "research-gateway",
        ),
        (
            {
                "llm_model": {
                    "model": "anthropic:claude",
                    "api_key": {"keyring": True},
                }
            },
            "openai",
        ),
    ],
)
def test_native_config_keyring_uses_inference_provider(
    tmp_path, monkeypatch, native_config, provider
):
    calls = []
    monkeypatch.setattr(
        "ursa.util.secrets.get_keyring",
        lambda: SimpleNamespace(
            get_password=lambda service, username: (
                calls.append((service, username)) or "key"
            )
        ),
    )
    agent = UrsaHarborAgent(
        logs_dir=tmp_path / "agent",
        environment_logs_dir=tmp_path / "agent",
        config=native_config,
    )

    _, secret_env = agent._materialize_native_config()

    assert calls == [("ursa", provider)]
    assert secret_env == {"URSA_HARBOR_SECRET_0": "key"}


@pytest.mark.parametrize(
    "source_kind",
    ["implicit", "project", "wheel", "sdist", "version", "git", "url"],
)
@pytest.mark.asyncio
@pytest.mark.parametrize("proxied", [False, True])
async def test_install_preserves_requirement_and_uploads_local_sources(
    tmp_path, monkeypatch, source_kind, proxied
):
    config = _native_config_file(tmp_path / "ursa.yaml")
    checkout = tmp_path / "checkout with spaces"
    (checkout / "pyproject.toml").parent.mkdir()
    (checkout / "pyproject.toml").write_text("[project]\nname = 'ursa-ai'\n")
    wheel = tmp_path / "ursa_ai-1.0.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    sdist = tmp_path / "ursa_ai-1.0.0.tar.gz"
    sdist.write_bytes(b"sdist")
    targets = {
        "implicit": f" @ {checkout.as_uri()}",
        "project": f" @ {checkout.as_uri()}",
        "wheel": f" @ {wheel.as_uri()}#sha256=abc",
        "sdist": f" @ {sdist.as_uri()}",
        "version": ">=0.17.3,<1",
        "git": " @ git+https://github.com/lanl/ursa.git@feature/harbor",
        "url": " @ https://example.org/ursa.whl#sha256=abc",
    }
    spec = f'ursa-ai[office_readers]{targets[source_kind]} ; python_version >= "3.12"'
    monkeypatch.setattr(
        UrsaHarborAgent, "_default_install_spec", staticmethod(lambda: spec)
    )
    agent = UrsaHarborAgent(
        logs_dir=tmp_path / "agent",
        environment_logs_dir=tmp_path / "agent",
        config=config,
        ursa_install_spec=None if source_kind == "implicit" else spec,
        ursa_extras="image,harbor",
    )
    built: list[Path] = []

    def build(source: Path, destination: Path, env=None) -> Path:
        assert source == checkout
        assert bool(env) == proxied
        if env:
            assert env["HTTPS_PROXY"].startswith("http://ursa:")
            assert "URSA_HARBOR_UPSTREAM_PROXY" not in env
        wheel = destination / "ursa_ai-1.0.0-py3-none-any.whl"
        wheel.write_bytes(b"wheel")
        built.append(wheel)
        return wheel

    class Environment:
        default_user = None

        def __init__(self) -> None:
            self.files: list[tuple[Path, str]] = []
            self.directories: list[str] = []

        async def upload_file(self, source: Path, destination: str) -> None:
            self.files.append((source, destination))

        async def upload_dir(self, source: Path, destination: str) -> None:
            assert (source / "pyproject.toml").read_text() == (
                checkout / "pyproject.toml"
            ).read_text()
            self.directories.append(destination)

    environment = Environment()
    environment._upstream_proxy = (
        "socks5h://user:secret@localhost:1080" if proxied else None
    )
    monkeypatch.setattr(SocksProxy, "wait_until_ready", AsyncMock())
    monkeypatch.setattr(
        agent,
        "exec_as_agent",
        AsyncMock(return_value=SimpleNamespace(stdout="/")),
    )
    root = AsyncMock(return_value=SimpleNamespace(stdout="x86_64"))
    monkeypatch.setattr(agent, "exec_as_root", root)
    monkeypatch.setattr(agent, "_build_wheel", build)

    def stage_uv(_machine, destination, env=None):
        assert bool(env) == proxied
        if env:
            assert env["HTTPS_PROXY"].startswith("http://ursa:")
            assert "secret" not in env["HTTPS_PROXY"]
        destination.write_bytes(b"uv")

    monkeypatch.setattr(agent, "_stage_uv_binary", stage_uv)

    await agent.install(environment)

    assert any(path.name == "ursa-config.json" for path, _ in environment.files)
    tokens = next(
        shlex.split(call.kwargs["command"])
        for call in root.call_args_list
        if "ursa-ai[" in call.kwargs["command"]
    )
    installed = Requirement(tokens[tokens.index("&&") - 1])
    original = Requirement(spec)
    assert installed.extras == {"harbor", "image", "office-readers"}
    assert installed.marker == original.marker
    assert installed.specifier == original.specifier
    assert str(agent.ursa_install_spec) == str(original)
    assert len(built) == (source_kind == "implicit")
    assert environment.directories == (
        ["/installed-agent/tmp/ursa-source"] if source_kind == "project" else []
    )
    if source_kind in {"implicit", "wheel", "sdist"}:
        filename = sdist.name if source_kind == "sdist" else wheel.name
        destination = f"/installed-agent/tmp/{filename}"
        fragment = "#sha256=abc" if source_kind == "wheel" else ""
        assert installed.url == f"file://{destination}{fragment}"
        assert any(remote == destination for _, remote in environment.files)
    elif source_kind == "project":
        assert installed.url == "file:///installed-agent/tmp/ursa-source"
    elif source_kind == "git":
        assert installed.url == (
            "https://github.com/lanl/ursa/archive/feature%2Fharbor.tar.gz"
        )
    else:
        assert installed.url == original.url


@pytest.mark.parametrize(
    "value",
    [
        "",
        "./checkout",
        "/tmp/ursa.whl",
        "git+https://github.com/lanl/ursa.git",
        "ursa-ai=>1",
        Path("checkout"),
    ],
)
def test_install_spec_requires_pep508(value):
    with pytest.raises(ValueError, match="PEP 508"):
        UrsaHarborAgent._parse_install_spec(value)


def test_install_spec_requires_ursa_package():
    with pytest.raises(ValueError, match="ursa-ai package"):
        UrsaHarborAgent._parse_install_spec("another-package>=1")


def test_install_spec_validates_local_sources(tmp_path):
    missing = tmp_path / "missing.whl"
    with pytest.raises(ValueError, match="does not exist"):
        UrsaHarborAgent._local_install_source(
            Requirement(f"ursa-ai @ {missing.as_uri()}")
        )
    with pytest.raises(ValueError, match="not a Python project"):
        UrsaHarborAgent._local_install_source(
            Requirement(f"ursa-ai @ {tmp_path.as_uri()}")
        )
    for url in ("file:relative/path", "file://remote-host/path"):
        with pytest.raises(ValueError, match="absolute local file URL"):
            UrsaHarborAgent._local_install_source(
                Requirement(f"ursa-ai @ {url}")
            )


@pytest.mark.parametrize("multi_step", [False, True])
def test_handoff_imports_checkpoint_as_local_named_agent(
    tmp_path, monkeypatch, cli, multi_step
):
    cache, trial = tmp_path / "cache", tmp_path / "install pytorch__abc123"
    monkeypatch.setattr(agent_management, "URSA_CACHE_DIR", cache)
    (cache / "science").mkdir(parents=True)
    source = _checkpoint(trial)
    result = {"agent_result": {"metadata": {"group": "science"}}}
    if multi_step:
        result = {"step_results": [{"agent_result": {}}, result, result]}
    (trial / "result.json").write_text(json.dumps(result))
    assert UrsaHarborAgent.handoff(trial, tmp_path / "workspace") == [
        "ursa",
        "--name",
        "harbor-install-pytorch__abc123",
        "--group",
        "science",
    ]
    copied = (
        cache
        / "science/agents/harbor-install-pytorch__abc123/db/checkpointer.db"
    )
    with sqlite3.connect(copied) as db:
        assert db.execute(
            "SELECT DISTINCT thread_id FROM checkpoints"
        ).fetchall() == [("ursa",)]
    with sqlite3.connect(source) as db:
        assert db.execute(
            "SELECT DISTINCT thread_id FROM checkpoints"
        ).fetchall() == [("trial-thread",)]


def test_handoff_validates_cli_checkpoint_group_and_destination(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        harbor_integration.shutil, "which", lambda _command: None
    )
    with pytest.raises(ValueError, match="ursa CLI not found"):
        UrsaHarborAgent.handoff(tmp_path / "trial", tmp_path)
    monkeypatch.setattr(
        harbor_integration.shutil, "which", lambda command: f"/bin/{command}"
    )
    with pytest.raises(ValueError, match="URSA checkpoint not found"):
        UrsaHarborAgent.handoff(tmp_path / "trial", tmp_path)
    trial = tmp_path / "trial"
    monkeypatch.setattr(agent_management, "URSA_CACHE_DIR", tmp_path / "cache")
    _checkpoint(trial)
    with pytest.raises(
        ValueError, match="does not record the URSA evaluation group"
    ):
        UrsaHarborAgent.handoff(trial, tmp_path)
    (trial / "result.json").write_text(
        json.dumps({"agent_result": {"metadata": {"group": "default"}}})
    )
    UrsaHarborAgent.handoff(trial, tmp_path)
    with pytest.raises(ValueError, match="Destination agent already exists"):
        UrsaHarborAgent.handoff(trial, tmp_path)


def _lifecycle_agent(tmp_path):
    logs, workspace, config = (
        tmp_path / "agent",
        tmp_path / "workspace",
        _native_config_file(tmp_path / "ursa.yaml"),
    )
    workspace.mkdir()
    bound = make_harbor_agent(HarborLifecycleAgent, config)
    agent = bound(
        logs_dir=logs,
        environment_logs_dir=logs,
        model_name="openai/gpt-4.1-nano",
    )
    agent._remote_config_file = str(agent.config_source)
    agent._workspace = str(workspace)
    return agent, logs, workspace


async def _local_runner(agent, *, check_payload=False):
    async def run(_environment, **kwargs):
        if check_payload:
            assert (
                kwargs["timeout_sec"] is None
                and kwargs["cwd"] == agent._workspace
            )
        payload = json.loads(
            base64.urlsafe_b64decode(
                shlex.split(kwargs["command"])[-1]
            ).decode()
        )
        if check_payload:
            assert (
                payload["log_dir"] == str(agent.logs_dir)
                and payload["workspace"] == agent._workspace
            )
        await _runner_run(payload)
        return SimpleNamespace(stdout=None)

    return run


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instruction", "error"),
    [
        ("solve it", None),
        ("fail after usage", "agent failed after chat"),
    ],
)
async def test_adapter_runner_preserves_usage(
    tmp_path, monkeypatch, instruction, error
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent, logs, _ = _lifecycle_agent(tmp_path)
    monkeypatch.setattr(
        agent, "exec_as_agent", await _local_runner(agent, check_payload=True)
    )
    context = AgentContext()
    if error:
        with pytest.raises(RuntimeError, match=error):
            await agent.run(instruction, object(), context)
    else:
        await agent.run(instruction, object(), context)
    assert (
        context.n_input_tokens,
        context.n_cache_tokens,
        context.n_output_tokens,
    ) == (12, 6, 7)
    result = logs / "ursa_result.out"
    if error:
        assert not result.exists()
        return
    assert context.metadata["group"] == "default"
    assert agent.to_agent_info().version == version("ursa-ai")
    assert (
        result.read_text() == "runner answer"
        and "Inspecting the workspace" in (logs / "ursa.log").read_text()
    )
    records = _records(logs / "ursa.jsonl")
    tool_events = {
        record["event"]: record
        for record in records
        if record["type"] == "tool"
    }
    assert tool_events["start"]["input"] == {"raw_input": "report.txt"}
    assert tool_events["end"]["output"] == {
        "path": "report.txt",
        "content": "result",
    }
    events = {(record["type"], record["event"]) for record in records}
    assert {
        ("chain", "start"),
        ("agent", "progress"),
        ("chat", "end"),
        ("tool", "end"),
        ("chain", "end"),
    } <= events
    assert next(
        record
        for record in records
        if record["type"] == "chat" and record["event"] == "end"
    )["usage"] == {
        "input_tokens": 12,
        "output_tokens": 7,
        "reasoning_tokens": 4,
        "cached_tokens": 6,
    }
    assert [record["timestamp_monotonic_ns"] for record in records] == sorted(
        record["timestamp_monotonic_ns"] for record in records
    )
    with sqlite3.connect(logs / "db/checkpointer.db") as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == (
            "ok",
        ) and db.execute("SELECT value FROM runner_probe").fetchall() == [
            ("persisted",)
        ]


@pytest.mark.asyncio
async def test_runner_closes_setup_connection_on_agent_setup_failure(
    tmp_path, monkeypatch
):
    SetupFailingAgent.connection = None
    with pytest.raises(RuntimeError, match="agent setup failed"):
        await _runner_run({
            "agent_import_path": f"{__name__}:SetupFailingAgent",
            "config_file": str(_native_config_file(tmp_path / "bad.yaml")),
            "workspace": str(tmp_path / "workspace"),
            "log_dir": str(tmp_path / "failed"),
            "instruction": "solve it",
        })
    with pytest.raises(ValueError, match="no active connection"):
        await SetupFailingAgent.connection.execute("SELECT 1")


def test_jsonl_token_usage_ignores_invalid_records(tmp_path):
    path = tmp_path / "ursa.jsonl"
    path.write_bytes(
        b'\xffnot-json\n{"type":"chat","event":"end"}\n{"type":"chat","event":"end","usage":{}}\n{"type":"chat","event":"end","usage":{"input_tokens":true,"cached_tokens":-1,"output_tokens":1.5}}\n'
    )
    assert _jsonl_token_usage(path) == (None, None, None)
    path.write_text(
        path.read_text(errors="ignore")
        + '{"type":"chat","event":"end","usage":{"input_tokens":9007199254740993}}\n'
    )
    assert _jsonl_token_usage(path) == (9007199254740993, None, None)


def test_git_install_stages_local_edits_and_omits_private_files(tmp_path):
    from ursa.integrations.harbor.agent_layers import _ursa_install_key

    repo = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "ursa-ai"\n')
    (repo / "deleted.py").touch()
    (repo / ".gitignore").write_text("*.log\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    (repo / "deleted.py").unlink()
    source = repo / "src" / "local.py"
    source.parent.mkdir()
    source.write_text("local change")
    agent = UrsaHarborAgent(
        logs_dir=tmp_path,
        ursa_install_spec=f"ursa-ai @ {repo.as_uri()}",
        extra_packages=["scipy>=1.15,<2", "pandas"],
    )
    assert agent.extra_packages == ("scipy>=1.15,<2", "pandas")
    key = _ursa_install_key(agent)
    (repo / ".env").write_text("API_KEY=private")
    (repo / "debug.log").write_text("ignored")
    assert _ursa_install_key(agent) == key

    staged = tmp_path / "upload"
    agent._stage_source(repo, staged)
    assert (staged / "src/local.py").read_text() == source.read_text()
    assert not (staged / ".env").exists()
    assert not (staged / "debug.log").exists()
    source.write_text("another edit")
    assert _ursa_install_key(agent) != key


def _encoded_run(tmp_path, agent_path, config):
    payload = {
        "agent_import_path": agent_path,
        "config_file": str(config),
        "workspace": str(tmp_path / "workspace"),
        "log_dir": str(tmp_path / "logs"),
        "instruction": "Summarize the results",
        "use_web": False,
    }
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def _run_cli(tmp_path, agent_path, config):
    encoded = _encoded_run(tmp_path, agent_path, config)
    return CliRunner().invoke(harbor_integration.app, ["runner", encoded])


def test_runner_cli_checkpoints_both_workflow_roles(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    server = Path(__file__).parents[2] / "tools" / "dummy_mcp_server.py"
    agent = UrsaHarborAgent(
        logs_dir=tmp_path / "logs",
        config={
            "thread_id": "trial",
            "llm_model": {"model": "openai:gpt-4.1-nano"},
            "agent_config": {"plan": {"max_reflection_steps": 0}},
        },
        mcp_servers=[
            MCPServerConfig(
                name="demo",
                transport="stdio",
                command=sys.executable,
                args=[str(server)],
            )
        ],
    )
    native, _ = agent._materialize_native_config(use_web=False)
    assert native["mcp_servers"]["demo"]["args"] == [str(server)]
    config = tmp_path / "ursa.json"
    config.write_text(json.dumps(native))
    # MCP passes stderr to a child process, which requires a real file
    # descriptor. Click's in-memory stream cannot be inherited by a child.
    from ursa.integrations.harbor import runner

    runner.main(
        _encoded_run(
            tmp_path, "ursa.workflows:PlanningExecutorWorkflow", config
        )
    )
    logs = tmp_path / "logs"
    assert (logs / "ursa_result.out").read_text() == "ok"
    with sqlite3.connect(logs / "db/checkpointer.db") as db:
        threads = db.execute("SELECT DISTINCT thread_id FROM checkpoints")
        assert {thread for (thread,) in threads} == {
            "trial-planner",
            "trial-executor",
        }


def test_runner_cli_keeps_failure_in_trial_log(tmp_path):
    result = _run_cli(
        tmp_path,
        f"{__name__}:SetupFailingAgent",
        _native_config_file(tmp_path / "ursa.yaml"),
    )
    assert result.exit_code != 0
    assert "agent setup failed" in (tmp_path / "logs/ursa.log").read_text()


async def test_cancelled_trial_retains_partial_usage(tmp_path, monkeypatch):
    agent, logs, _ = _lifecycle_agent(tmp_path)
    logs.mkdir(exist_ok=True)
    started = asyncio.Event()

    async def run(environment, **kwargs):
        (logs / "ursa.jsonl").write_text(
            json.dumps({
                "type": "chat",
                "event": "end",
                "usage": {"input_tokens": 23, "output_tokens": 8},
            })
        )
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(agent, "exec_as_agent", run)
    context = AgentContext()
    trial = asyncio.create_task(agent.run("solve", object(), context))
    await asyncio.wait_for(started.wait(), timeout=10)
    trial.cancel()
    with pytest.raises(asyncio.CancelledError):
        await trial
    assert (context.n_input_tokens, context.n_output_tokens) == (23, 8)


@pytest.mark.parametrize("source", ["git", "index", "wheel"])
def test_installed_agent_reproduces_host_package_version(
    tmp_path, monkeypatch, source
):
    # A wheel installation has distribution metadata and no source checkout.
    site = tmp_path / "site-packages"
    info = site / "ursa_ai-1.2.3.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: ursa-ai\nVersion: 1.2.3\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(
        harbor_integration,
        "__file__",
        str(site / "ursa/integrations/harbor/__init__.py"),
    )
    expected = "ursa-ai==1.2.3"
    if source == "wheel":
        url = "https://packages.example.org/ursa_ai-1.2.3-py3-none-any.whl"
        (info / "direct_url.json").write_text(
            json.dumps({"url": url, "archive_info": {}})
        )
        expected = f"ursa-ai @ {url}"
    elif source == "git":
        url = "https://example.org/research/ursa.git"
        revision = "a" * 40
        (info / "direct_url.json").write_text(
            json.dumps({
                "url": url,
                "vcs_info": {
                    "vcs": "git",
                    "requested_revision": "main",
                    "commit_id": revision,
                },
            })
        )
        expected = f"ursa-ai @ git+{url}@{revision}"
    agent = UrsaHarborAgent(logs_dir=tmp_path)
    assert agent.ursa_install_spec == Requirement(expected)


@pytest.mark.parametrize(
    "contents,problem",
    [
        ('{"agent_result":', "Could not read"),
        ("[]", "not an object"),
        ('{"agent_result":{"metadata":{}}}', "evaluation group"),
        ('{"agent_result":{"metadata":{"group":null}}}', "invalid URSA group"),
        (
            json.dumps({
                "step_results": [
                    {"agent_result": {"metadata": {"group": group}}}
                    for group in ("science", "engineering")
                ]
            }),
            "multiple URSA groups",
        ),
    ],
)
def test_handoff_requires_unambiguous_trial_ownership(
    tmp_path, cli, monkeypatch, contents, problem
):
    trial = tmp_path / "trial"
    checkpoint = _checkpoint(trial)
    (trial / "result.json").write_text(contents)
    cache = tmp_path / "cache"
    monkeypatch.setattr(agent_management, "URSA_CACHE_DIR", cache)
    with pytest.raises(ValueError, match=problem):
        UrsaHarborAgent.handoff(trial, tmp_path)
    assert not cache.exists()
    assert checkpoint.is_file()


@pytest.mark.parametrize("git", [False, True])
def test_project_staging_never_uploads_linked_host_files(tmp_path, git):
    project = tmp_path / "project"
    project.mkdir()
    if git:
        subprocess.run(["git", "init", "-q", str(project)], check=True)
    private = tmp_path / "private"
    private.write_text("outside the project")
    (project / "settings").symlink_to(private)
    upload = tmp_path / "upload"
    with pytest.raises(ValueError, match="settings"):
        UrsaHarborAgent._stage_source(project, upload)
    assert not (upload / "settings").exists()


@pytest.mark.parametrize(
    "path,reason",
    [
        ("ursa.agents.ExecutionAgent", "module:Class"),
        ("ursa.cli.config:UrsaConfig", "URSA agent"),
    ],
)
def test_runner_reports_unloadable_agent_in_trial_log(tmp_path, path, reason):
    result = _run_cli(
        tmp_path, path, _native_config_file(tmp_path / "agent.yaml")
    )
    assert result.exit_code != 0
    assert reason in (tmp_path / "logs/ursa.log").read_text()
    assert not (tmp_path / "logs/ursa_result.out").exists()


def test_runner_refuses_to_silently_drop_mcp_tools(tmp_path):
    config = _native_config_file(tmp_path / "agent.yaml")
    config.write_text(
        config.read_text()
        + "mcp_servers:\n  demo:\n    transport: stdio\n    command: demo\n"
    )
    result = _run_cli(tmp_path, f"{__name__}:HarborLifecycleAgent", config)
    assert result.exit_code != 0
    assert (
        "cannot use the configured Harbor MCP servers"
        in (tmp_path / "logs/ursa.log").read_text()
    )


class InterruptedAgent(HarborLifecycleAgent):
    def __init__(self, *, use_web: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_web = use_web

    async def _ainvoke(self, inputs, **config):
        await self.checkpointer.conn.execute(
            "CREATE TABLE trial(use_web INTEGER)"
        )
        await self.checkpointer.conn.execute(
            "INSERT INTO trial VALUES (?)", (self.use_web,)
        )
        signal.raise_signal(signal.SIGTERM)


def test_runner_commits_checkpoint_on_termination_and_honors_network_policy(
    tmp_path,
):
    config = _native_config_file(tmp_path / "agent.yaml")
    # Protect the test process even if the runner fails to install its handler.
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        result = _run_cli(tmp_path, f"{__name__}:InterruptedAgent", config)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert result.exit_code == 143
    with sqlite3.connect(tmp_path / "logs/db/checkpointer.db") as db:
        assert db.execute("SELECT use_web FROM trial").fetchone() == (0,)
    assert not (tmp_path / "logs/ursa_result.out").exists()


class CheckpointFailureAgent(HarborLifecycleAgent):
    async def _ainvoke(self, inputs, **config):
        # SQLite checks the deferred foreign key at commit, after invocation.
        await self.checkpointer.conn.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE parent(id INTEGER PRIMARY KEY);
            CREATE TABLE child(id REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);
            BEGIN;
            INSERT INTO child VALUES (1);
        """)
        if self.workspace.joinpath("fail").exists():
            raise RuntimeError("trial failed")
        return {"answer": "ok"}


@pytest.mark.parametrize("agent_failed", [True, False])
def test_checkpoint_failure_preserves_original_trial_error(
    tmp_path, agent_failed
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    if agent_failed:
        (workspace / "fail").touch()
    config = _native_config_file(tmp_path / "agent.yaml")
    result = _run_cli(tmp_path, f"{__name__}:CheckpointFailureAgent", config)
    assert result.exit_code != 0
    log = (tmp_path / "logs/ursa.log").read_text()
    if agent_failed:
        assert isinstance(result.exception, RuntimeError)
        assert "trial failed" in log
        assert "IntegrityError" in result.stderr
    else:
        assert isinstance(result.exception, sqlite3.IntegrityError)
        assert "IntegrityError" in log


@pytest.mark.parametrize(
    "outcome,problem",
    [
        ("no-uv", "requires uv"),
        ("failed", "build dependency unavailable"),
        ("ambiguous", "one wheel"),
    ],
)
def test_wheel_build_requires_a_single_successful_output(
    tmp_path, monkeypatch, outcome, problem
):
    destination = tmp_path / "dist"
    monkeypatch.setenv("PATH", str(tmp_path))
    if outcome == "ambiguous":
        destination.mkdir()
        for version in ("1", "2"):
            (destination / f"ursa_ai-{version}-py3-none-any.whl").touch()
    if outcome != "no-uv":
        uv = tmp_path / "uv"
        uv.write_text(
            "#!/bin/sh\n"
            + (
                "echo 'build dependency unavailable' >&2\nexit 1\n"
                if outcome == "failed"
                else "exit 0\n"
            )
        )
        uv.chmod(0o755)
    with pytest.raises(RuntimeError, match=problem):
        UrsaHarborAgent._build_wheel(tmp_path, destination)


def test_prebuild_package_options_round_trip_through_json(tmp_path):
    packages = ["scipy>=1.15,<2", "pandas"]
    agent = UrsaHarborAgent(
        logs_dir=tmp_path, extra_packages=json.dumps(packages)
    )
    assert list(agent.extra_packages) == packages
    for invalid in ('["numpy"', '["numpy", 2]'):
        with pytest.raises(ValueError, match="extra_packages"):
            UrsaHarborAgent(logs_dir=tmp_path, extra_packages=invalid)


def test_workflow_cannot_be_bound_as_an_individual_agent():
    from ursa.workflows import PlanningExecutorWorkflow

    with pytest.raises(TypeError, match="BaseAgent"):
        make_harbor_agent(PlanningExecutorWorkflow)


async def test_shell_banner_in_pwd_output_stops_install_before_upload(
    tmp_path, monkeypatch
):
    agent = UrsaHarborAgent(logs_dir=tmp_path)
    shell = AsyncMock(
        return_value=SimpleNamespace(stdout="Logged in\n/workspace\n")
    )
    monkeypatch.setattr(agent, "exec_as_agent", shell)
    environment = SimpleNamespace(upload_file=AsyncMock())
    with pytest.raises(RuntimeError, match="working directory"):
        await agent.install(environment)
    environment.upload_file.assert_not_awaited()
