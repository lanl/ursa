"""Trial records written by URSA and consumed by the Harbor adapter."""

import json
import subprocess
from uuid import uuid4

import pytest
from langchain_core.outputs import LLMResult

from tests.tools.utils import make_runtime
from ursa.integrations.harbor import _jsonl_token_usage
from ursa.observability.jsonl_logger import JSONLLogEventHandler
from ursa.tools.feasibility_checker import heuristic_feasibility_check
from ursa.tools.feasibility_tools import feasibility_check_auto
from ursa.tools.git_tools import git_status
from ursa.tools.read_image_tool import ImageReadError, read_image_tool


async def test_partial_provider_usage_survives_the_trial_log(tmp_path):
    path = tmp_path / "ursa.jsonl"
    with path.open("w") as stream:
        logger = JSONLLogEventHandler(stream)
        await logger.on_custom_event("heartbeat", {}, run_id=uuid4())
        for provider, usage in (
            ("chat", {"prompt_tokens": "12", "completion_tokens": "unknown"}),
            (None, {"completion_tokens": 8}),
        ):
            run_id = uuid4()
            await logger.on_llm_start(provider, ["hi"], run_id=run_id)
            await logger.on_llm_end(
                LLMResult(generations=[], llm_output={"token_usage": usage}),
                run_id=run_id,
            )
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["event"] for record in records] == [
        "start",
        "end",
        "start",
        "end",
    ]
    assert _jsonl_token_usage(path) == (12, None, 8)


async def test_trial_log_handles_shared_and_recursive_tool_results(tmp_path):
    path = tmp_path / "ursa.jsonl"
    run_id = uuid4()
    shared = {"job": uuid4()}
    workflow = {"first": shared, "second": shared}
    workflow["parent"] = workflow
    with path.open("w") as stream:
        logger = JSONLLogEventHandler(stream)
        await logger.on_tool_start(
            {"name": {"id": "workflow"}}, "{}", run_id=run_id
        )
        await logger.on_tool_end(workflow, run_id=run_id)
    start, end = map(json.loads, path.read_text().splitlines())
    assert start["name"] == end["name"] == "workflow"
    result = end["output"]
    assert result["first"] == result["second"]
    assert str(shared["job"]) in result["first"]["job"]
    assert "recursive" in result["parent"]


async def test_unsupported_svg_is_a_recoverable_trial_tool_error(
    tmp_path, chat_model
):
    path = tmp_path / "ursa.jsonl"
    (tmp_path / "plot.svg").write_bytes(b"")
    with path.open("w") as stream:
        logger = JSONLLogEventHandler(stream)
        with pytest.raises(ImageReadError):
            await read_image_tool.ainvoke(
                {
                    "image_path": "plot.svg",
                    "runtime": make_runtime(tmp_path, chat_model),
                },
                config={"callbacks": [logger]},
            )
    last = json.loads(path.read_text().splitlines()[-1])
    assert last["event"] == "error"
    assert "plot.svg" in last["error"]["message"]


def test_git_status_in_linked_trial_workspace(tmp_path, chat_model):
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "artifact.txt").touch()
    workspace = tmp_path / "workspace"
    workspace.symlink_to(repo)
    runtime = make_runtime(workspace, chat_model)
    assert "repo_path" in git_status.func(runtime=runtime)
    assert "artifact.txt" in git_status.func(runtime=runtime, repo_path=".")


@pytest.mark.parametrize(
    "solver,kind,bounds,diagnostic",
    [
        (feasibility_check_auto, "categorical", [0, 1], "type"),
        (feasibility_check_auto, "real", [0], "bounds"),
        (heuristic_feasibility_check, "real", [0], "bounds"),
        (heuristic_feasibility_check, "real", [0, float("inf")], "finite"),
    ],
)
async def test_solver_feedback_is_recorded_as_tool_output(
    tmp_path, solver, kind, bounds, diagnostic
):
    path = tmp_path / "ursa.jsonl"
    with path.open("w") as stream:
        logger = JSONLLogEventHandler(stream)
        result = await solver.ainvoke(
            {
                "constraints": ["width <= 1"],
                "variable_name": ["width"],
                "variable_type": [kind],
                "variable_bounds": [bounds],
            },
            config={"callbacks": [logger]},
        )
    assert diagnostic in result and "width" in result
    record = json.loads(path.read_text().splitlines()[-1])
    assert record["event"] == "end"
    assert record["output"] == result


def test_feasible_trial_with_a_fixed_variable():
    result = heuristic_feasibility_check.invoke({
        "constraints": ["width <= 1"],
        "variable_name": ["width"],
        "variable_type": ["integer"],
        "variable_bounds": [[1, 1]],
        "samples": 1,
    })
    assert "Feasible solution" in result
    assert "width" in result


async def test_log_preserves_trial_results_after_temporary_artifact_cleanup(
    tmp_path,
):
    from pathlib import Path

    from pydantic import BaseModel, computed_field

    class Report(BaseModel):
        path: Path

        @computed_field
        @property
        def content(self) -> str:
            return self.path.read_text()

    generated = tmp_path / "report.txt"
    generated.write_text("first result")
    report = Report(path=generated)
    path = tmp_path / "ursa.jsonl"
    with path.open("w") as stream:
        logger = JSONLLogEventHandler(stream)
        await logger.on_tool_end(report, run_id=uuid4())
        generated.unlink()
        # A later callback can refer back to a tool output whose backing
        # file has already been cleaned up. Keep the rest of the result.
        await logger.on_chain_end(
            {"report": report, "reward": 1}, run_id=uuid4()
        )
    first, final = map(json.loads, path.read_text().splitlines())
    assert first["output"]["content"] == "first result"
    assert final["output"]["reward"] == 1
    assert "Report" in final["output"]["report"]
