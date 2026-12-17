import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from evalith.cli import app
from evalith.greedy_reference import StableRun, compare_reference, workload_sha256


def run(digest="a"):
    return {
        "passed": True,
        "concurrency": 2,
        "failed_prompt_indices": [],
        "samples": [
            dict(
                repeat_index=r,
                prompt_index=i,
                complete=True,
                sha256=(digest if i else "c") * 64,
                output_tokens=4,
                finish_reason="stop",
            )
            for i in range(2)
            for r in range(2)
        ],
    }


def test_stable_drift_is_rejected_across_builds(tmp_path):
    runner = CliRunner()
    args = ["greedy-probe", "unused", "model", "secret", "--companion", "two", "--repeats", "2"]
    with patch("evalith.greedy_probe.repeat_probe", return_value=run()):
        baseline = runner.invoke(app, args)
    assert baseline.exit_code == 0
    assert "secret" not in baseline.output
    path = tmp_path / "baseline.json"
    path.write_text(baseline.output)
    args.extend(["--reference", str(path)])
    with patch("evalith.greedy_probe.repeat_probe", return_value=run("b")):
        result = runner.invoke(app, args)
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["greedy"]["passed"]
    assert report["reference"]["failed_prompt_indices"] == [1]
    with patch("evalith.greedy_probe.repeat_probe", return_value=run()) as call:
        assert runner.invoke(app, args + ["--max-tokens", "16"]).exit_code == 2
        call.assert_not_called()
        assert runner.invoke(app, args).exit_code == 0
        path.write_text(result.output)
        assert runner.invoke(app, args).exit_code == 2
        call.assert_called_once()


def test_validate_full_reference_grid():
    data = dict(run(), workload_sha256="f" * 64, repeats=2)
    ref = StableRun.model_validate(data)
    reverse = list(reversed(data["samples"]))
    assert compare_reference(ref, StableRun.model_validate(dict(data, samples=reverse)))["passed"]
    for updates in [
        {"complete": False},
        {"repeat_index": 1},
        {"sha256": "a" * 64},
        {"sha256": "bad"},
        {"prompt_index": 2},
        {"prompt_index": False},
        {"finish_reason": "tool_calls"},
    ]:
        with pytest.raises(ValueError):
            StableRun.model_validate(
                dict(data, samples=[dict(data["samples"][0], **updates), *data["samples"][1:]])
            )
    with pytest.raises(ValueError):
        StableRun.model_validate(dict(data, samples=reverse[:-1]))
    with pytest.raises(ValueError):
        compare_reference(ref, StableRun.model_validate(dict(data, workload_sha256="e" * 64)))


def test_reference_binds_order_model_and_generation_parameters():
    assert (
        len(
            {
                workload_sha256("m", ("a", "b"), 128, 2),
                workload_sha256("m", ("b", "a"), 128, 2),
                workload_sha256("q", ("a", "b"), 128, 2),
                workload_sha256("m", ("a", "b"), 129, 2),
                workload_sha256("m", ("a", "b"), 128, 3),
            }
        )
        == 5
    )
