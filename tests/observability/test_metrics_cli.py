import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import metrics_cli


@pytest.mark.parametrize(
    ("windows", "expected_tps"),
    [
        ([(0, 10), (60, 70)], 10),
        ([(0, 10), (5, 15)], 10),
        ([(0, 0), (60, 60)], 0),
    ],
    ids=["gap", "overlap", "zero-duration"],
)
def test_super_model_tps_uses_sum_of_thread_windows(
    tmp_path, monkeypatch, windows, expected_tps
):
    figure = pytest.importorskip("matplotlib.figure")
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i, (start, end) in enumerate(windows):
        thread_id = f"thread-{i}"
        input_tokens = 50 + 30 * i
        output_tokens = 30 + 10 * i
        directory = tmp_path / thread_id
        directory.mkdir()
        payload = {
            "context": {
                "agent": "fixture",
                "thread_id": thread_id,
                "run_id": "run-1",
                "started_at": (origin + timedelta(seconds=start)).isoformat(),
                "ended_at": (origin + timedelta(seconds=end)).isoformat(),
            },
            "tables": {"llm": [{"name": "llm:fixture", "total_s": 2.0}]},
            "llm_events": [
                {
                    "name": "llm:fixture",
                    "metrics": {
                        "usage_rollup": {
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": input_tokens + output_tokens,
                        }
                    },
                }
            ],
        }
        (directory / "run.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    rates = {}

    def capture_rates(fig, filename, **kwargs):
        if Path(filename).name == "super_tokens_rate_by_model.png":
            rates.update(
                (bars.get_label(), bars.patches[-1].get_height())
                for bars in fig.axes[0].containers
            )

    monkeypatch.setattr(figure.Figure, "savefig", capture_rates)
    monkeypatch.setattr(metrics_cli, "run_all", lambda **kwargs: 0)

    assert (
        metrics_cli.main(["--chart", "all-recursive", "--dir", str(tmp_path)])
        == 0
    )
    assert rates["per LLM-sec (sum)"] == pytest.approx(50)
    assert rates["per thread-sec"] == pytest.approx(expected_tps)
