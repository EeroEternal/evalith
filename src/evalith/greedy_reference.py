"""Compare stable greedy responses from two runs of the same workload."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


def workload_sha256(model: str, prompts: tuple[str, ...], max_tokens: int, repeats: int) -> str:
    workload = {
        "schema": "greedy-stream-v1",
        "model": model,
        "prompts": prompts,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "temperature": 0.0,
        "enable_thinking": False,
    }
    return hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()


class Sample(BaseModel):
    model_config = ConfigDict(strict=True)
    prompt_index: int = Field(ge=0)
    repeat_index: int = Field(ge=0)
    complete: bool
    output_tokens: int = Field(gt=0)
    finish_reason: Literal["length", "stop"]
    sha256: Digest


class StableRun(BaseModel):
    model_config = ConfigDict(strict=True)
    workload_sha256: Digest
    passed: bool
    failed_prompt_indices: list[int]
    concurrency: int = Field(gt=0)
    repeats: int = Field(ge=2)
    samples: list[Sample]

    @model_validator(mode="after")
    def check_grid(self) -> StableRun:
        if not self.passed or self.failed_prompt_indices:
            raise ValueError("Greedy run failed")
        if len(self.samples) != self.concurrency * self.repeats:
            raise ValueError("Missing or extra samples")
        seen = set()
        outputs = {}
        for row in self.samples:
            slot = row.prompt_index
            key = (slot, row.repeat_index)
            if not row.complete or slot >= self.concurrency or row.repeat_index >= self.repeats:
                raise ValueError("Incomplete sample or invalid coordinate")
            if key in seen:
                raise ValueError("Duplicate sample coordinate")
            seen.add(key)
            output = (row.sha256, row.output_tokens, row.finish_reason)
            if outputs.setdefault(slot, output) != output:
                raise ValueError("Unstable response")
        return self


def compare_reference(reference: StableRun, candidate: StableRun) -> dict:
    if (
        reference.workload_sha256 != candidate.workload_sha256
        or reference.repeats != candidate.repeats
        or reference.concurrency != candidate.concurrency
    ):
        raise ValueError("Greedy workload differs from reference")
    expected = {r.prompt_index: r for r in reference.samples}
    failed = sorted(
        {
            r.prompt_index
            for r in candidate.samples
            if (r.sha256, r.output_tokens, r.finish_reason)
            != (
                expected[r.prompt_index].sha256,
                expected[r.prompt_index].output_tokens,
                expected[r.prompt_index].finish_reason,
            )
        }
    )
    return {"passed": not failed, "failed_prompt_indices": failed}
