from pathlib import Path

from langchain.chat_models import BaseChatModel

from tests.tools.utils import invoke_with_parent_run, make_runtime
from ursa.tools.workspace_tools import list_workspace_files


def _list(workspace: Path, chat_model: BaseChatModel, **kwargs) -> str:
    return invoke_with_parent_run(
        lambda config: list_workspace_files.func(
            runtime=make_runtime(workspace, llm=chat_model, config=config),
            **kwargs,
        )
    )


def test_list_workspace_files_says_when_the_listing_is_cut(
    tmp_path: Path, chat_model: BaseChatModel
):
    for index in range(5):
        (tmp_path / f"note{index}.md").write_text("x", encoding="utf-8")

    cut = _list(tmp_path, chat_model, max_results=3)
    whole = _list(tmp_path, chat_model, max_results=5)

    assert cut.splitlines() == [
        "Workspace files:",
        "- note0.md",
        "- note1.md",
        "- note2.md",
        "Showing the first 3 of 5 matching files; "
        "raise max_results to list them all.",
    ]
    assert whole.splitlines() == [
        "Workspace files:",
        *(f"- note{index}.md" for index in range(5)),
    ]
