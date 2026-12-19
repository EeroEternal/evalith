"""Exact token-ID replay over OpenAI completions. No text approximation."""

from __future__ import annotations

import hashlib
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from evalith.client import OpenAIEndpointClient, validate_token_count
from evalith.infra import Frozen, InfraContract, Label, Sha


class Turn(Frozen):
    request: Label
    session: Label
    parent: Label | None = None
    arrival_ms: NonNegativeInt
    blocks: tuple[Label, ...] = Field(min_length=1)
    input_tokens: PositiveInt
    output_tokens: PositiveInt
    min_cached: NonNegativeInt = 0
    expected_content_sha256: Sha | None = None


class TokenTrace(Frozen):
    seed: NonNegativeInt
    block_size: int = Field(default=128, ge=1, le=4096)
    vocabulary: tuple[NonNegativeInt, ...] = Field(min_length=2)
    turns: tuple[Turn, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_trace(self) -> Self:
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("duplicate vocabulary id")
        prior: dict[str, Turn] = {}
        for t in self.turns:
            if t.request in prior or t.min_cached > t.input_tokens:
                raise ValueError("duplicate request or impossible cache requirement")
            if len(t.blocks) != (t.input_tokens + self.block_size - 1) // self.block_size:
                raise ValueError("token path has wrong block count")
            if t.parent is not None:
                p = prior.get(t.parent)
                if not p or p.session != t.session or p.arrival_ms > t.arrival_ms:
                    raise ValueError("unknown, late or cross-session parent")
                if t.input_tokens < p.input_tokens or t.blocks[: len(p.blocks)] != p.blocks:
                    raise ValueError("parent prefix changed")
            prior[t.request] = t
        return self

    def ids(self, t: Turn) -> list[int]:
        tokens = []
        for block in t.blocks:
            raw = hashlib.shake_256(f"{self.seed}:{block}".encode()).digest(4 * self.block_size)
            tokens.extend(
                self.vocabulary[int.from_bytes(raw[i : i + 4], "big") % len(self.vocabulary)]
                for i in range(0, len(raw), 4)
            )
        return tokens[: t.input_tokens]


def run_trace(client: OpenAIEndpointClient, plan: InfraContract, trace: TokenTrace) -> dict:
    if plan.track != "token_trace":
        raise ValueError("wrong track")
    turns = sorted(trace.turns, key=lambda t: t.arrival_ms)
    if any(t.input_tokens + t.output_tokens > plan.context_limit for t in turns):
        raise ValueError("context limit exceeded")
    if (
        sum(t.input_tokens for t in turns) > plan.budget.input_tokens
        or sum(t.output_tokens for t in turns) > plan.budget.generated_tokens
    ):
        raise ValueError("trace exceeds token budget")
    if plan.schedule == "arrival" and turns[-1].arrival_ms >= 1000 * plan.budget.wall_seconds:
        raise ValueError("arrival outside budget")
    ids = {t.request: trace.ids(t) for t in turns}
    pending = list(turns)
    finished = {}
    active = {}
    start = time.monotonic()

    def send(t: Turn) -> dict:
        submitted = (time.monotonic() - start) * 1000
        o = client.token_completion(ids[t.request], t.output_tokens)
        failure = None
        if not o.ok:
            failure = "endpoint_unavailable" if o.status_code in (404, 405, 501) else "http_failure"
        elif (
            not o.stream_done
            or not o.reported_usage
            or not o.content
            or o.finish_reason not in ("stop", "length")
        ):
            failure = "incomplete"
        elif o.prompt_tokens != t.input_tokens or o.completion_tokens != t.output_tokens:
            failure = "token_count"
        elif not 0 <= o.cached_tokens <= o.prompt_tokens or (
            t.min_cached and (not o.reported_cache or o.cached_tokens < t.min_cached)
        ):
            failure = "cache_miss"
        elif (
            t.expected_content_sha256
            and hashlib.sha256(o.content.encode()).hexdigest() != t.expected_content_sha256
        ):
            failure = "output_mismatch"
        return dict(
            request=t.request,
            content_sha256=hashlib.sha256(o.content.encode()).hexdigest(),
            scheduled_ms=t.arrival_ms,
            submitted_ms=submitted,
            status=o.status_code,
            failure=failure,
            prompt=o.prompt_tokens,
            cached=o.cached_tokens if o.reported_cache else None,
            output=o.completion_tokens,
            visible_ttft_ms=o.ttft_ms if o.content else None,
            tpot_ms=o.tpot_ms if o.completion_tokens > 1 else None,
            wall_s=o.wall_s,
            slo_met=failure is None and o.ttft_ms <= plan.ttft_slo_ms,
        )

    with ThreadPoolExecutor(plan.concurrency) as pool:
        while pending or active:
            due = None
            for t in pending.copy():
                if len(active) >= plan.concurrency:
                    break
                if time.monotonic() - start >= plan.budget.wall_seconds:
                    finished[t.request] = dict(request=t.request, failure="timeout")
                    pending.remove(t)
                    continue
                if t.parent and t.parent not in finished:
                    continue
                if t.parent and finished[t.parent]["failure"]:
                    finished[t.request] = dict(request=t.request, failure="parent_failed")
                    pending.remove(t)
                    continue
                delay = start + t.arrival_ms / 1000 - time.monotonic()
                if plan.schedule == "arrival" and delay > 0:
                    due = delay
                    break
                active[pool.submit(send, t)] = t
                pending.remove(t)
            if active:
                done, _ = wait(active, timeout=due, return_when=FIRST_COMPLETED)
                for f in done:
                    finished[active.pop(f).request] = f.result()
            elif due is not None:
                time.sleep(due)
    elapsed = time.monotonic() - start
    rows = [finished[t.request] for t in turns]
    valid = all(r["failure"] is None for r in rows) and elapsed <= plan.budget.wall_seconds
    return dict(
        contract=plan.fingerprint(),
        run_id=uuid.uuid4().hex,
        samples=rows,
        elapsed_s=elapsed,
        complete=valid,
        output_tps=sum(r["output"] for r in rows) / elapsed if valid else None,
    )


def repeatability(plan: InfraContract, trace: TokenTrace, reports: list[dict]) -> dict:
    """Check independent repetitions for missing turns and visible output drift."""
    if plan.track != "token_trace" or len(reports) < 2:
        raise ValueError("Need at least two token trace reports")
    seen = set()
    expected = {t.request: t for t in trace.turns}
    hashes = {name: set() for name in expected}
    times = {name: [] for name in expected}
    for report in reports:
        run = report["run_id"]
        if not run or run in seen or report["contract"] != plan.fingerprint():
            raise ValueError("Duplicate run or different contract")
        seen.add(run)
        rows = report["samples"]
        if (
            report["complete"] is not True
            or len(rows) != len(expected)
            or {r["request"] for r in rows} != expected.keys()
        ):
            raise ValueError("Missing, duplicate or failed requests")
        for row in rows:
            name = row["request"]
            turn = expected[name]
            cached = 0 if row["cached"] is None else validate_token_count(row["cached"])
            if (
                row["failure"] is not None
                or validate_token_count(row["prompt"]) != turn.input_tokens
                or validate_token_count(row["output"]) != turn.output_tokens
                or not turn.min_cached <= cached <= turn.input_tokens
            ):
                raise ValueError("Failed request or inconsistent usage")
            value = row["content_sha256"]
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Bad content digest")
            if turn.expected_content_sha256 and turn.expected_content_sha256 != value:
                raise ValueError("Reference mismatch")
            hashes[name].add(value)
            ttft = row["visible_ttft_ms"]
            if type(ttft) not in (float, int) or not 0 <= ttft < float("inf"):
                raise ValueError("Invalid TTFT")
            times[name].append(ttft)
    return dict(
        kind="diagnostic_only",
        runs=len(seen),
        divergent_requests=[name for name, values in hashes.items() if len(values) > 1],
        ttft_range_ms={name: [min(v), max(v)] for name, v in times.items()},
    )
