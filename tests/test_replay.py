import hashlib
import json
from pathlib import Path

import pytest

from evalith.cli import package_replay_cmd


def test_replay_receipt_hashes_actual_files_and_preserves_failure(tmp_path: Path) -> None:
    observations = tmp_path / "observations"
    frames = [{"time_ms": t, "counters": {"w": 1}, "queues": {"w": 0}} for t in (1, 2)]
    observations.write_text(
        json.dumps(
            dict(
                quiet=frames,
                window=frames,
                run_id="test-run",
                completed_requests=0,
                failed_requests=1,
                warmup_completed_requests=0,
                entry_mode="cold",
                speculative_enabled=True,
                replay_context_mode="actual_output",
            )
        )
    )
    inputs = [tmp_path / key for key in ("workload", "tokenizer", "candidate")]
    for path in inputs:
        path.write_text(path.name)
    output = tmp_path / "receipt"
    package_replay_cmd(observations, *inputs, output)
    data = json.loads(output.read_text())
    for path in inputs:
        assert data[path.name + "_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["failed_requests"] == 1
    assert "expected_workload_sha256" not in data
    with pytest.raises(FileExistsError):
        package_replay_cmd(observations, *inputs, output)
    observations.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        package_replay_cmd(observations, *inputs, output)
