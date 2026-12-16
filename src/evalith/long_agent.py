"""Seeded long-context lookup tasks with real model tool calls and local fixture data."""

from __future__ import annotations

import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.gates import default_gate_specs, run_gate_suite
from evalith.runner import CalibratedPromptBuilder, percentile

LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup_issue",
        "description": "Read one issue. Follow its next_id until the final resolution.",
        "parameters": {
            "type": "object",
            "properties": {"issue_id": {"type": "string"}},
            "required": ["issue_id"],
            "additionalProperties": False,
        },
    },
}

DEFAULT_TEMPLATE_OVERHEAD_TOKENS = 160


class LongAgentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    contexts: tuple[int, ...] = Field(default=(8192, 32768), min_length=1, max_length=8)
    sessions: int = Field(default=3, ge=1, le=64)
    concurrency: int = Field(default=1, ge=1, le=16)
    hops: int = Field(default=3, ge=1, le=20)
    result_tokens: int = Field(default=256, ge=32, le=2048)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    enable_thinking: bool | None = None
    apc_mode: Literal["required", "diagnostic", "off"] = "required"
    shared_prefix: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.concurrency > self.sessions:
            raise ValueError("concurrency exceeds sessions")
        if len(set(self.contexts)) != len(self.contexts) or any(
            not 4096 <= n <= 262144 for n in self.contexts
        ):
            raise ValueError("contexts must be unique and in 4096..262144")


def _prompt(
    builder: CalibratedPromptBuilder,
    size: int,
    seed: int,
    depth: int,
    nonce: str,
    root: str,
    *,
    overhead_tokens: int = DEFAULT_TEMPLATE_OVERHEAD_TOKENS,
    shared_prefix: bool = False,
    shared_seed: int | None = None,
    shared_nonce: str | None = None,
) -> str:
    filler_tokens = max(32, size - overhead_tokens)
    if shared_prefix:
        prefix_text = builder.make_text(filler_tokens, seed if shared_seed is None else shared_seed)
        prefix_tag = nonce if shared_nonce is None else shared_nonce
        return (
            f"Shared Archive {prefix_tag}.\n"
            "RETIRED ISSUE = 000001\n"
            f"{prefix_text}\n"
            "RETIRED ISSUE = 000002\n"
            f"Session {nonce}. ACTIVE ISSUE = {root}\n"
            "Call lookup_issue for the ACTIVE ISSUE, then for each next_id returned, "
            "one call per turn. At resolution, reply with only ACTIVE_ID:RESOLUTION "
            "using the original six digits and final six digits."
        )
    body = builder.make_text(filler_tokens, seed).split()
    anchor = len(body) * depth // 100
    body.insert(anchor, f"\nACTIVE ISSUE = {root}\n")
    return (
        f"Audit {nonce}. The archive contains one ACTIVE ISSUE. Ignore retired issues.\n"
        "RETIRED ISSUE = 000001\n" + " ".join(body) + "\nRETIRED ISSUE = 000002\n"
        "Call lookup_issue for the ACTIVE ISSUE, then for each next_id returned, "
        "one call per turn. At resolution, reply with only ACTIVE_ID:RESOLUTION "
        "using the original six digits and final six digits."
    )


def _calibrate_template_overhead(
    client: OpenAIEndpointClient,
    builder: CalibratedPromptBuilder,
    plan: LongAgentPlan,
) -> int:
    probe_fn = getattr(client, "probe_prompt_tokens", None)
    if probe_fn is None:
        return DEFAULT_TEMPLATE_OVERHEAD_TOKENS
    probe_filler = 32
    sample = _prompt(
        builder,
        probe_filler + DEFAULT_TEMPLATE_OVERHEAD_TOKENS,
        seed=plan.seed,
        depth=50,
        nonce="calib-0000-0",
        root="123456",
        overhead_tokens=DEFAULT_TEMPLATE_OVERHEAD_TOKENS,
        shared_prefix=plan.shared_prefix,
        shared_seed=plan.seed,
        shared_nonce="calib",
    )
    measured = probe_fn(
        [dict(role="user", content=sample)],
        tools=[LOOKUP],
        enable_thinking=plan.enable_thinking,
    )
    if measured is None or measured <= probe_filler:
        return DEFAULT_TEMPLATE_OVERHEAD_TOKENS
    return max(32, int(measured - probe_filler))


def _check(out: ChatCompletionResult, expected: str, final: bool, seen: set[str]) -> str:
    if not out.ok:
        return f"http_{out.status_code}"
    if not out.stream_done:
        return "incomplete_stream"
    if (
        not out.reported_usage
        or not out.reported_cache
        or not (0 <= out.cached_tokens <= out.prompt_tokens and out.completion_tokens > 0)
    ):
        return "invalid_or_missing_usage"
    if final:
        if out.finish_reason == "length" and out.content.strip() != expected:
            return "truncated_max_tokens"
        if out.tool_calls or out.finish_reason != "stop" or out.content.strip() != expected:
            return "incorrect_final_answer"
        return ""
    if out.finish_reason == "length" and len(out.tool_calls) != 1:
        return "truncated_max_tokens"
    if len(out.tool_calls) != 1 or out.finish_reason != "tool_calls":
        return "expected_one_tool_call"
    call = out.tool_calls[0]
    if not call["id"] or call["id"] in seen or call["type"] != "function":
        return "invalid_tool_call"
    fn = call["function"]
    try:
        args = json.loads(fn["arguments"])
    except (TypeError, ValueError):
        return "invalid_arguments"
    if fn["name"] != "lookup_issue" or args != {"issue_id": expected}:
        return "wrong_lookup"
    return ""


def _session(
    client: OpenAIEndpointClient,
    plan: LongAgentPlan,
    builder: CalibratedPromptBuilder,
    size: int,
    index: int,
    run_id: str,
    stop: Event,
    overhead_tokens: int,
) -> dict:
    depth = 100 if plan.shared_prefix else (10, 50, 90)[index % 3]
    tier_seed = plan.seed * 1_000_000 + size
    seed = tier_seed * 100 + index
    ids = [str(i) for i in random.Random(seed).sample(range(100000, 1000000), plan.hops + 1)]
    prompt = _prompt(
        builder,
        size,
        seed,
        depth,
        f"{run_id}-{size}-{index}",
        ids[0],
        overhead_tokens=overhead_tokens,
        shared_prefix=plan.shared_prefix,
        shared_seed=tier_seed,
        shared_nonce=f"{run_id}-{size}",
    )
    messages: list[dict] = [dict(role="user", content=prompt)]
    seen: set[str] = set()
    turns = []
    started = time.perf_counter()
    error = ""
    for turn in range(plan.hops + 1):
        if stop.is_set():
            error = "cancelled"
            break
        final = turn == plan.hops
        call_kwargs: dict[str, object] = dict(tools=[LOOKUP], max_tokens=plan.max_tokens)
        if plan.enable_thinking is not None:
            call_kwargs["enable_thinking"] = plan.enable_thinking
        out = client.chat_completion_messages(messages, **call_kwargs)
        expected = f"{ids[0]}:{ids[-1]}" if final else ids[turn]
        error = _check(out, expected, final, seen)
        if not error and turn == 0 and abs(out.prompt_tokens - size) > size * 0.1:
            error = "context_outside_10pct"
        if not error and plan.apc_mode == "required" and turn and out.cached_tokens <= 0:
            error = "no_warm_cache_hit"
        turns.append(
            dict(
                turn=turn,
                status=error or "ok",
                finish_reason=out.finish_reason,
                reasoning_chars=len(out.reasoning_content),
                prompt_tokens=out.prompt_tokens,
                cached_tokens=out.cached_tokens if out.reported_cache else None,
                completion_tokens=out.completion_tokens if out.reported_usage else None,
                ttft_ms=out.ttft_ms,
                tpot_ms=out.tpot_ms if out.completion_tokens > 1 else None,
                wall_s=out.wall_s,
            )
        )
        if error:
            stop.set()
            break
        if final:
            break
        call = out.tool_calls[0]
        seen.add(call["id"])
        messages.append(
            dict(role="assistant", content=out.content or None, tool_calls=out.tool_calls)
        )
        key = "resolution" if turn + 1 == plan.hops else "next_id"
        result = {
            "notes": builder.make_text(plan.result_tokens, seed + turn + 1),
            key: ids[turn + 1],
        }
        messages.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(result)))
    return dict(
        session=index,
        depth_pct=depth,
        turns=turns,
        error=error,
        task_s=time.perf_counter() - started,
    )


def _summary(sessions: list[dict], elapsed: float) -> dict:
    first = [s["turns"][0] for s in sessions]
    warm = [t for s in sessions for t in s["turns"][1:]]
    all_turns = [t for s in sessions for t in s["turns"]]
    prompt = sum(t["prompt_tokens"] for t in warm)
    cached = sum(t["cached_tokens"] or 0 for t in warm)
    total_completion_tokens = sum(t["completion_tokens"] or 0 for t in all_turns)
    tpot_values = [float(t["tpot_ms"]) for t in all_turns if t["tpot_ms"] is not None]
    safe_elapsed = elapsed if elapsed > 0 else 1e-9

    def quantiles(values: list[float]) -> dict:
        return {f"p{p}": percentile(values, p) for p in (50, 95, 99)}

    return dict(
        first_ttft_ms=quantiles([t["ttft_ms"] for t in first]),
        followup_ttft_ms=quantiles([t["ttft_ms"] for t in warm]),
        tpot_ms=quantiles(tpot_values) if tpot_values else None,
        output_tps=total_completion_tokens / safe_elapsed,
        total_completion_tokens=total_completion_tokens,
        tool_response_s=quantiles([t["wall_s"] for s in sessions for t in s["turns"][:-1]]),
        task_s=quantiles([s["task_s"] for s in sessions]),
        completed_tasks_per_min=60 * len(sessions) / safe_elapsed,
        followup_cache_ratio=(cached / prompt) if prompt > 0 else 0.0,
        followup_uncached_tokens=prompt - cached,
        cache_miss_turns=sum(1 for t in warm if (t["cached_tokens"] or 0) <= 0),
        tool_calls=sum(len(s["turns"]) - 1 for s in sessions),
    )


def _gate_specs_for_plan(plan: LongAgentPlan):
    if plan.apc_mode == "off":
        return [spec for spec in default_gate_specs() if spec.min_cached_tokens == 0]
    return None


def run_long_agent(client: OpenAIEndpointClient, plan: LongAgentPlan) -> dict:
    run_id = uuid.uuid4().hex
    report = dict(
        schema="evalith.long_agent.v1",
        run_id=run_id,
        model=client.model,
        plan=plan.model_dump(mode="json"),
        passed=False,
        tiers=[],
    )
    gate_specs = _gate_specs_for_plan(plan)
    gates = (
        run_gate_suite(client, gate_specs, fail_fast=True)
        if gate_specs is not None
        else run_gate_suite(client, fail_fast=True)
    )
    report["failed_gates"] = gates.failed_case_ids
    report["gates"] = [
        case.model_dump(exclude={"sample_excerpt", "reason"}) for case in gates.cases
    ]
    if not gates.passed:
        return report
    builder = CalibratedPromptBuilder.calibrate(client)
    overhead_tokens = _calibrate_template_overhead(client, builder, plan)
    report["calibrated_tokens_per_word"] = builder.tokens_per_word
    report["calibrated_template_overhead_tokens"] = overhead_tokens
    stop = Event()
    for size in plan.contexts:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=plan.concurrency) as pool:
            futures = [
                pool.submit(
                    _session,
                    client,
                    plan,
                    builder,
                    size,
                    i,
                    run_id,
                    stop,
                    overhead_tokens,
                )
                for i in range(plan.sessions)
            ]
            sessions = [future.result() for future in futures]
        elapsed = time.perf_counter() - started
        tier = dict(context=size, elapsed_s=elapsed, sessions=sessions)
        report["tiers"].append(tier)
        tier["completed_sessions"] = sum(not s["error"] for s in sessions)
        if stop.is_set():
            return report
    for tier in report["tiers"]:
        tier["summary"] = _summary(tier["sessions"], tier["elapsed_s"])
    report["passed"] = True
    return report
