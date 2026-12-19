"""Controller-owned infrastructure experiment contracts. Never a promotion verdict."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from evalith.replay import digest

Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)


class Budget(Frozen):
    gpu_seconds: PositiveInt
    wall_seconds: PositiveInt
    input_tokens: PositiveInt
    generated_tokens: PositiveInt


class InfraContract(Frozen):
    schema_version: Literal["infra-task-v1"]
    task: Label
    model: Label
    track: Literal["token_trace", "source_agent"]
    split: Literal["development", "holdout"]
    origin: Literal["synthetic", "recorded"]
    hardware_sha256: Sha
    weights_sha256: Sha
    tokenizer_sha256: Sha
    baseline_manifest_sha256: Sha
    gateway_sha256: Sha
    judge_sha256: Sha
    quality_sha256: Sha
    workload_sha256: Sha
    budget: Budget
    schedule: Literal["asap", "arrival"]
    concurrency: int = Field(ge=1, le=64)
    context_limit: PositiveInt
    ttft_slo_ms: PositiveInt

    @model_validator(mode="after")
    def check_schedule(self) -> Self:
        if self.track == "source_agent" and (self.schedule != "asap" or self.concurrency != 1):
            raise ValueError("source_agent requires sequential ASAP turns")
        return self

    def fingerprint(self) -> str:
        data = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(data).hexdigest()

    def verify(self, workload: Path, quality: Path, expected: str) -> bytes:
        if self.fingerprint() != expected:
            raise ValueError("contract differs from controller pin")
        data = workload.read_bytes()
        if (hashlib.sha256(data).hexdigest(), digest(quality)) != (
            self.workload_sha256,
            self.quality_sha256,
        ):
            raise ValueError("workload or quality policy changed")
        return data


def freeze(contract: InfraContract, workload: Path, quality: Path, output: Path) -> str:
    pin = contract.fingerprint()
    contract.verify(workload, quality, pin)
    with output.open("x", encoding="utf-8") as f:
        f.write(contract.model_dump_json(indent=2) + "\n")
    return pin
