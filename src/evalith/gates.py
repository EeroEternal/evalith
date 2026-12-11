"""Fail-stop correctness, repeated-key stability, long-context needle, and APC gates."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from evalith.client import OpenAIEndpointClient
from evalith.schema import GateCaseResult, GateCaseSpec, GateSuiteResult

_REPEATED_FILLER = (
    "The quick brown fox jumps over the lazy dog in a quiet valley near the river. "
)


def default_gate_specs() -> list[GateCaseSpec]:
    """Return the canonical fail-stop gate suite guarding accuracy, long-ctx, and APC."""
    return [
        GateCaseSpec(
            case_id="greedy_math",
            kind="greedy_exact",
            prompt="Compute 37 * 43 and give only the final integer.",
            expected_substring="1591",
            max_tokens=128,
        ),
        GateCaseSpec(
            case_id="greedy_factual",
            kind="greedy_exact",
            prompt="What is the capital of France? Answer in one word.",
            expected_substring="Paris",
            max_tokens=128,
        ),
        GateCaseSpec(
            case_id="needle_4k_repeated_cold",
            kind="needle_repeated_cold",
            target_tokens=4500,
            expected_substring="739184",
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_4k_repeated_warm_apc",
            kind="needle_repeated_warm_apc",
            target_tokens=4500,
            expected_substring="739184",
            min_cached_tokens=2048,
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_32k_long_cold",
            kind="needle_long_cold",
            target_tokens=32768,
            expected_substring="842917",
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_32k_long_warm_apc",
            kind="needle_long_warm_apc",
            target_tokens=32768,
            expected_substring="842917",
            min_cached_tokens=16384,
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="misaligned_concurrent_apc",
            kind="misaligned_concurrent_apc",
            target_tokens=6000,
            expected_substring="519283",
            min_cached_tokens=2048,
            max_tokens=512,
        ),
    ]


def _build_repeated_needle_prefix(target_tokens: int, reference_id: str) -> str:
    # ~16 tokens per repetition; neutral catalog wording avoids safety/prompt-injection refusals.
    reps_each_side = max(20, int(target_tokens / 32))
    return (
        (_REPEATED_FILLER * reps_each_side)
        + f"\nARCHIVE REFERENCE ENTRY: The catalog reference number is {reference_id}.\n"
        + (_REPEATED_FILLER * reps_each_side)
    )


def _build_long_needle_prefix(target_tokens: int, reference_id: str) -> str:
    # ~15 tokens per record; neutral warehouse inventory wording avoids injection heuristics.
    records_each_side = max(100, int(target_tokens / 30))
    part_a = " ".join(
        f"Record {i}: routine telemetry check completed normally on sector {i % 17}."
        for i in range(records_each_side)
    )
    part_b = " ".join(
        f"Archive {i}: ambient sensor calibration verified stable at node {i % 23}."
        for i in range(records_each_side)
    )
    return f"{part_a}\nINVENTORY AUDIT RECORD: The warehouse shipment code is {reference_id}.\n{part_b}"


def run_gate_suite(
    client: OpenAIEndpointClient,
    specs: list[GateCaseSpec] | None = None,
    *,
    fail_fast: bool = False,
    allow_inferred_apc: bool = False,
    inferred_apc_max_ratio: float = 0.55,
) -> GateSuiteResult:
    """Execute fail-stop accuracy, repeated-key stability, long-ctx needle, and APC gates."""
    cases = specs if specs is not None else default_gate_specs()
    results: list[GateCaseResult] = []
    failed_ids: list[str] = []
    prefix_cache: dict[str, str] = {}
    cold_wall_cache: dict[str, float] = {}

    for spec in cases:
        res = _run_single_gate(
            client,
            spec,
            prefix_cache,
            cold_wall_cache,
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        results.append(res)
        if not res.passed:
            failed_ids.append(spec.case_id)
            if fail_fast:
                break

    return GateSuiteResult(
        passed=len(failed_ids) == 0,
        cases=results,
        failed_case_ids=failed_ids,
    )


def _evaluate_apc_check(
    out,
    *,
    expected: str,
    min_cached: int,
    cold_wall_s: float | None,
    allow_inferred_apc: bool,
    inferred_apc_max_ratio: float,
) -> tuple[bool, str, Literal["reported", "inferred_speedup", "unverified", "n/a"]]:
    if not out.ok:
        return False, out.error, "unverified"

    text_ok = expected in out.combined_text
    if out.cached_tokens >= min_cached:
        apc_status: Literal["reported", "inferred_speedup", "unverified", "n/a"] = "reported"
        apc_ok = True
        apc_msg = ""
    elif (
        out.cached_tokens == 0
        and cold_wall_s is not None
        and cold_wall_s >= 0.3
        and (out.wall_s / cold_wall_s) <= inferred_apc_max_ratio
    ):
        ratio = out.wall_s / cold_wall_s
        apc_status = "inferred_speedup"
        apc_ok = allow_inferred_apc
        apc_msg = (
            ""
            if allow_inferred_apc
            else (
                f"APC_TELEMETRY_UNREPORTED: cached_tokens=0 < {min_cached} "
                f"(warm/cold={ratio:.2f}x suggests APC hit without OpenAI usage reporting)"
            )
        )
    else:
        apc_status = "unverified"
        apc_ok = False
        apc_msg = f"cached_tokens={out.cached_tokens} < {min_cached}"

    parts: list[str] = []
    if not text_ok:
        parts.append(f"missing {expected!r}")
    if apc_msg:
        parts.append(apc_msg)
    return (text_ok and apc_ok), "; ".join(parts), apc_status


def _run_single_gate(
    client: OpenAIEndpointClient,
    spec: GateCaseSpec,
    prefix_cache: dict[str, str],
    cold_wall_cache: dict[str, float],
    *,
    allow_inferred_apc: bool,
    inferred_apc_max_ratio: float,
) -> GateCaseResult:
    if spec.kind == "greedy_exact":
        out = client.chat_completion(
            spec.prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_repeated_cold":
        prefix = _build_repeated_needle_prefix(spec.target_tokens or 4500, spec.expected_substring)
        prefix_cache["repeated"] = prefix
        prompt = (
            prefix
            + "\nQuestion: What is the exact 6-digit catalog reference number listed above? "
            "Reply with only the digits."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        cold_wall_cache["repeated"] = out.wall_s
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_repeated_warm_apc":
        prefix = prefix_cache.get("repeated") or _build_repeated_needle_prefix(
            spec.target_tokens or 4500, spec.expected_substring
        )
        prompt = (
            prefix
            + "\nPlease state the 6-digit catalog reference number from the archive entry above."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok, reason, apc_status = _evaluate_apc_check(
            out,
            expected=spec.expected_substring,
            min_cached=spec.min_cached_tokens,
            cold_wall_s=cold_wall_cache.get("repeated"),
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        return _to_case_result(spec, out, ok, reason, apc_telemetry_status=apc_status)

    if spec.kind == "needle_long_cold":
        prefix = _build_long_needle_prefix(spec.target_tokens or 32768, spec.expected_substring)
        prefix_cache["long"] = prefix
        prompt = (
            prefix
            + "\nQuestion: What is the 6-digit warehouse shipment code recorded in the audit log above? "
            "Reply with only the digits."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        cold_wall_cache["long"] = out.wall_s
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_long_warm_apc":
        prefix = prefix_cache.get("long") or _build_long_needle_prefix(
            spec.target_tokens or 32768, spec.expected_substring
        )
        prompt = (
            prefix
            + "\nConfirm the exact 6-digit warehouse shipment code from the inventory audit record above."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok, reason, apc_status = _evaluate_apc_check(
            out,
            expected=spec.expected_substring,
            min_cached=spec.min_cached_tokens,
            cold_wall_s=cold_wall_cache.get("long"),
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        return _to_case_result(spec, out, ok, reason, apc_telemetry_status=apc_status)

    # misaligned_concurrent_apc: fire non-64-aligned req 1 concurrently with req 2,
    # then verify warm APC hit on req 2 restores exact recurrent/KV state.
    ref_code = spec.expected_substring or "519283"
    p_mis1 = " ".join(f"Alpha entry {i} logged cleanly." for i in range(703)) + "\nWhat is 2+2?"
    half_recs = max(200, int((spec.target_tokens or 6000) / 16))
    p_mis2_prefix = (
        " ".join(f"Beta entry {i} archived safely." for i in range(half_recs))
        + f"\nPROJECT MILESTONE NOTE: The document tracking ID is {ref_code}.\n"
        + " ".join(f"Gamma entry {i} verified." for i in range(half_recs))
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            client.chat_completion, p_mis1, max_tokens=64, temperature=0.0, stream=False
        )
        f2 = pool.submit(
            client.chat_completion,
            p_mis2_prefix + "\nWhat is the 6-digit document tracking ID listed above?",
            max_tokens=spec.max_tokens,
            temperature=0.0,
            stream=False,
        )
        _ = f1.result()
        cold2 = f2.result()

    if not cold2.ok or ref_code not in cold2.combined_text:
        return _to_case_result(
            spec,
            cold2,
            False,
            cold2.error or f"concurrent cold recall missing {ref_code!r}",
            apc_telemetry_status="unverified",
        )

    warm2 = client.chat_completion(
        p_mis2_prefix + "\nRepeat only the 6-digit document tracking ID from the note above.",
        max_tokens=spec.max_tokens,
        temperature=0.0,
        stream=False,
    )
    ok, reason, apc_status = _evaluate_apc_check(
        warm2,
        expected=ref_code,
        min_cached=spec.min_cached_tokens,
        cold_wall_s=cold2.wall_s,
        allow_inferred_apc=allow_inferred_apc,
        inferred_apc_max_ratio=inferred_apc_max_ratio,
    )
    return _to_case_result(spec, warm2, ok, reason, apc_telemetry_status=apc_status)


def _to_case_result(
    spec: GateCaseSpec,
    out,
    passed: bool,
    reason: str,
    *,
    apc_telemetry_status: Literal["reported", "inferred_speedup", "unverified", "n/a"] = "n/a",
) -> GateCaseResult:
    return GateCaseResult(
        case_id=spec.case_id,
        kind=spec.kind,
        passed=passed,
        prompt_tokens=out.prompt_tokens,
        cached_tokens=out.cached_tokens,
        completion_tokens=out.completion_tokens,
        elapsed_s=round(out.wall_s, 3),
        reason=reason,
        sample_excerpt=out.combined_text[:180],
        apc_telemetry_status=apc_telemetry_status,
    )
