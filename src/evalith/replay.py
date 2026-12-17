"""Package independent replay observations without supplying admission thresholds."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    time_ms: NonNegativeInt
    counters: dict[str, NonNegativeInt] = Field(min_length=1)
    queues: dict[str, NonNegativeInt] = Field(min_length=1)


class ReplayObservations(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    quiet: list[Frame] = Field(min_length=2)
    window: list[Frame] = Field(min_length=2)
    completed_requests: NonNegativeInt
    failed_requests: NonNegativeInt
    warmup_completed_requests: NonNegativeInt
    entry_mode: Literal["cold", "stationary"]
    speculative_enabled: bool
    replay_context_mode: Literal["actual_output", "recorded_output"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package_replay(
    observations: Path, workload: Path, tokenizer: Path, candidate: Path
) -> dict[str, object]:
    data = ReplayObservations.model_validate_json(observations.read_bytes())
    return {
        "schema_version": "agent-replay-v1",
        "workload_sha256": digest(workload),
        "tokenizer_sha256": digest(tokenizer),
        "candidate_sha256": digest(candidate),
        **data.model_dump(),
    }
