"""Declarative workload matrix runner with auto token-ratio calibration and cold-JIT checks."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.compare import detect_telemetry_anomalies
from evalith.gates import (
    check_health_generate_probe,
    check_kv_checksum_parity,
    check_zero_runtime_recompilations,
    fetch_kv_checksums_from_endpoint,
    load_kv_checksums_from_file,
    run_gate_suite,
)
from evalith.privacy import sanitize_text
from evalith.schema import (
    EVALITH_VERSION,
    ColdJitFinding,
    EngineFingerprint,
    GateCaseResult,
    GateConfig,
    GateSuiteResult,
    GoodputSummary,
    ReceiptV1,
    ScenarioMetrics,
    ScenarioSpec,
    SloSpec,
    SuiteSpec,
)
from evalith.telemetry import PrometheusMetricsAdapter, TelemetrySnapshot

# Safe common ASCII words that tokenize cleanly across Qwen, DeepSeek, Llama, and Mistral BPEs.
_VOCAB: tuple[str, ...] = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "amber", "basalt", "cedar", "dune", "ember", "fjord",
    "granite", "harbor", "ivory", "jasper", "kelp", "lagoon", "marble", "nebula",
    "obsidian", "prism", "quartz", "ridge", "summit", "timber", "umbra", "valley",
    "willow", "zenith", "anchor", "beacon", "compass", "dynamo", "engine", "falcon",
    "glacier", "horizon", "impulse", "junction", "kernel", "lantern", "matrix", "nexus",
    "orbit", "photon", "quasar", "reactor", "signal", "turbine", "vector", "warden",
)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile without requiring numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


class CalibratedPromptBuilder:
    """Generates exact-length prompts for any model via a single live token-ratio probe."""

    def __init__(self, tokens_per_word: float = 1.15) -> None:
        self.tokens_per_word = tokens_per_word

    @classmethod
    def calibrate(cls, client: OpenAIEndpointClient, *, sample_words: int = 1000) -> CalibratedPromptBuilder:
        sample = cls._words(sample_words, seed=42)
        probe = client.chat_completion(sample, max_tokens=1, temperature=0.0, stream=False)
        if probe.ok and probe.prompt_tokens > 32:
            # Subtract ~24 tokens of chat template framing before computing word density.
            ratio = max(0.5, (probe.prompt_tokens - 24) / float(sample_words))
            return cls(tokens_per_word=ratio)
        return cls()

    @staticmethod
    def _words(n_words: int, seed: int) -> str:
        rng = random.Random(seed)
        return " ".join(rng.choice(_VOCAB) for _ in range(max(1, n_words)))

    def make_text(self, target_tokens: int, seed: int, *, nonce: str | None = None) -> str:
        n_words = max(4, int(round(target_tokens / self.tokens_per_word)))
        body = self._words(n_words, seed)
        if nonce:
            return f"req-{nonce} {body}"
        return body


def probe_render_fingerprint(
    client: OpenAIEndpointClient,
    *,
    metrics_url: str | None = None,
    timeout_s: float = 5.0,
) -> str | None:
    """Capture engine render_fingerprint (rf1) when exposed; returns None if unavailable."""
    probe_fn = getattr(client, "probe_render_fingerprint", None)
    if not callable(probe_fn):
        return None
    val = probe_fn(metrics_url=metrics_url, timeout_s=timeout_s)
    return val if isinstance(val, str) and val.strip() else None


class EffectiveConcurrencyStats(NamedTuple):
    """Dual effective concurrency overlap metrics over ``[first_token_ts, last_token_ts]``.

    - ``effective_concurrency_active_mean``: ``integral(active(t) dt) / active_union_span``.
    - ``effective_concurrency_wall_mean``: ``integral(active(t) dt) / wall_span``, where
      ``wall_span = max(last_token_ts) - min(first_token_ts)`` (matching ZW810E #133).
    - ``stream_active_ratio``: ``active_union_span / wall_span`` in ``[0.0, 1.0]``.
    - ``effective_concurrency_max``: peak simultaneous active streams.
    """

    effective_concurrency_active_mean: float | None
    effective_concurrency_wall_mean: float | None
    stream_active_ratio: float | None
    effective_concurrency_max: int | None

    @property
    def active_mean(self) -> float | None:
        return self.effective_concurrency_active_mean

    @property
    def wall_mean(self) -> float | None:
        return self.effective_concurrency_wall_mean

    @property
    def active_ratio(self) -> float | None:
        return self.stream_active_ratio

    @property
    def max_concurrency(self) -> int | None:
        return self.effective_concurrency_max


def compute_effective_concurrency(
    intervals: Sequence[tuple[float, float]],
) -> EffectiveConcurrencyStats:
    """Compute active-mean, wall-mean, active ratio, and peak overlap over decode intervals.

    - ``effective_concurrency_active_mean`` divides time-weighted active stream area by the
      union length of active intervals (so strictly serial streams with idle gaps yield ``1.0``).
    - ``effective_concurrency_wall_mean`` divides time-weighted active stream area by the
      full wall span ``max(last_token_ts) - min(first_token_ts)``.
    - ``stream_active_ratio`` is ``active_union_span / wall_span``.
    - ``effective_concurrency_max`` is the peak simultaneous stream overlap (half-open ``[s, e)``
      semantics so adjacent ``[0, 1], [1, 2]`` do not double-count at ``t=1``).
    Returns all-``None`` when no valid intervals are provided.
    """
    valid = [(float(s), float(e)) for s, e in intervals if e >= s]
    if not valid:
        return EffectiveConcurrencyStats(None, None, None, None)

    wall_start = min(s for s, _ in valid)
    wall_end = max(e for _, e in valid)
    wall_span = max(0.0, wall_end - wall_start)

    non_degenerate = [(s, e) for s, e in valid if e > s]
    point_counts: dict[float, int] = {}
    for s, e in valid:
        if e == s:
            point_counts[s] = point_counts.get(s, 0) + 1

    if not non_degenerate:
        max_pts = max(point_counts.values(), default=1)
        return EffectiveConcurrencyStats(float(max_pts), 0.0, 0.0, max_pts)

    events: list[tuple[float, int]] = []
    for s, e in non_degenerate:
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda item: (item[0], item[1]))

    active = 0
    max_active = 0
    weighted_area = 0.0
    active_union_time = 0.0
    prev_ts: float | None = None

    idx = 0
    n_events = len(events)
    while idx < n_events:
        ts = events[idx][0]
        if prev_ts is not None and ts > prev_ts and active > 0:
            dt = ts - prev_ts
            weighted_area += active * dt
            active_union_time += dt
        # Apply all departures (-1) before arrivals (+1) at identical timestamps.
        while idx < n_events and events[idx][0] == ts:
            active += events[idx][1]
            idx += 1
        if active > max_active:
            max_active = active
        prev_ts = ts

    for pt_ts, pt_cnt in point_counts.items():
        overlap = pt_cnt + sum(1 for s, e in non_degenerate if s <= pt_ts < e)
        if overlap > max_active:
            max_active = overlap

    if active_union_time <= 0.0 or wall_span <= 0.0:
        max_val = max(1, max_active)
        return EffectiveConcurrencyStats(float(max_val), 0.0, 0.0, max_val)

    active_mean = weighted_area / active_union_time
    wall_mean = weighted_area / wall_span
    active_ratio = min(1.0, active_union_time / wall_span)
    return EffectiveConcurrencyStats(active_mean, wall_mean, active_ratio, max_active)


def compute_goodput_summary(
    results: Sequence[ChatCompletionResult],
    wall_s: float,
    slo: SloSpec,
) -> GoodputSummary:
    """Evaluate request-level joint SLO Goodput aligned 1:1 with Nebula semantics.

    Never fabricates ``0.0`` ms for missing inter-frame SSE gaps. Handles all 6 timing modes:
    1. Multi-frame streaming (``sse_chunk_count >= 2`` and ``len(sse_gap_ms) >= 1``):
       evaluates all configured SLOs normally.
    2. Single-token single-frame streaming (``completion_tokens == 1``, ``sse_chunk_count == 1``):
       ``tpot`` and ``sse_gap`` are not applicable (``N/A``); evaluates applicable SLOs
       (``ttft_ms`` / ``e2el_ms``), or classifies as ``insufficient_evidence`` if none apply.
    3. Multi-token single SSE chunk (``completion_tokens > 1``, ``sse_chunk_count == 1``):
       inter-frame gap was not observable; classifies as ``insufficient_evidence`` whenever
       ``sse_gap_p99_ms`` or ``sse_gap_max_ms`` is configured (never passes).
    4. Non-streaming (``is_streaming=False`` or ``sse_chunk_count == 0`` with tokens > 0):
       only ``e2el_ms`` is applicable; any configured streaming-only SLO yields
       ``insufficient_evidence``.
    5. Usage-only SSE frame / missing usage / 0 completion tokens:
       always ``insufficient_evidence``.
    6. Aborted / failed / incomplete stream (``not ok`` or ``stream_aborted``):
       always ``failed`` (never passes).
    """
    total_requests = len(results)
    passing = 0
    ttft_viol = 0
    tpot_viol = 0
    e2el_viol = 0
    sse_gap_viol = 0
    insufficient_evidence = 0
    not_applicable_checks = 0

    sse_slo_configured = slo.sse_gap_p99_ms is not None or slo.sse_gap_max_ms is not None
    streaming_only_slo = (
        slo.ttft_ms is not None or slo.tpot_ms is not None or sse_slo_configured
    )

    for r in results:
        # Case 6: Aborted / failed / incomplete stream -> always failed.
        if not r.ok or r.stream_aborted:
            continue

        # Case 5: Usage-only SSE frame, missing usage, or 0 completion tokens -> insufficient_evidence.
        if (
            r.completion_tokens <= 0
            or r.missing_usage
            or (r.is_streaming and r.sse_chunk_count == 0 and r.usage_only_chunks > 0)
        ):
            insufficient_evidence += 1
            continue

        req_e2el_ms = r.wall_s * 1000.0

        # Case 4: Non-streaming (or 0 content SSE chunks with positive completion_tokens).
        if not r.is_streaming or r.sse_chunk_count == 0:
            if slo.e2el_ms is not None and req_e2el_ms > slo.e2el_ms:
                e2el_viol += 1
                continue
            if streaming_only_slo or slo.e2el_ms is None:
                insufficient_evidence += 1
                continue
            passing += 1
            continue

        # Case 2: Single-token single-frame streaming (tpot & sse_gap are N/A).
        if r.completion_tokens == 1 and r.sse_chunk_count == 1 and not r.sse_gap_ms:
            if slo.tpot_ms is not None:
                not_applicable_checks += 1
            if slo.sse_gap_p99_ms is not None:
                not_applicable_checks += 1
            if slo.sse_gap_max_ms is not None:
                not_applicable_checks += 1

            applicable_configured = slo.ttft_ms is not None or slo.e2el_ms is not None
            if not applicable_configured:
                insufficient_evidence += 1
                continue

            req_ok = True
            if slo.ttft_ms is not None and r.ttft_ms > slo.ttft_ms:
                ttft_viol += 1
                req_ok = False
            if slo.e2el_ms is not None and req_e2el_ms > slo.e2el_ms:
                e2el_viol += 1
                req_ok = False
            if req_ok:
                passing += 1
            continue

        # Case 3: Multi-token single SSE chunk (inter-frame gap unobservable despite >1 token)
        # or Case 1: Multi-frame streaming (sse_chunk_count >= 2 and len(sse_gap_ms) >= 1).
        if not slo.is_configured():
            insufficient_evidence += 1
            continue

        req_ok = True
        if slo.ttft_ms is not None and r.ttft_ms > slo.ttft_ms:
            ttft_viol += 1
            req_ok = False
        if slo.tpot_ms is not None and r.tpot_ms > slo.tpot_ms:
            tpot_viol += 1
            req_ok = False
        if slo.e2el_ms is not None and req_e2el_ms > slo.e2el_ms:
            e2el_viol += 1
            req_ok = False

        req_sse_gap_p99 = percentile(list(r.sse_gap_ms), 99.0) if r.sse_gap_ms else None
        req_sse_gap_max = max(r.sse_gap_ms) if r.sse_gap_ms else None

        if sse_slo_configured:
            if (
                r.sse_chunk_count < 2
                or req_sse_gap_p99 is None
                or req_sse_gap_max is None
            ):
                # Multi-token single chunk or missing gaps: NEVER default to 0.0ms / pass.
                if req_ok:
                    insufficient_evidence += 1
                continue
            sse_bad = (
                (slo.sse_gap_p99_ms is not None and req_sse_gap_p99 > slo.sse_gap_p99_ms)
                or (slo.sse_gap_max_ms is not None and req_sse_gap_max > slo.sse_gap_max_ms)
            )
            if sse_bad:
                sse_gap_viol += 1
                req_ok = False

        if req_ok:
            passing += 1

    goodput_qps = round(passing / wall_s, 4) if wall_s > 0.0 else 0.0
    slo_pass_rate = round(passing / total_requests, 4) if total_requests > 0 else 0.0
    return GoodputSummary(
        goodput_qps=goodput_qps,
        slo_pass_rate=slo_pass_rate,
        total_requests=total_requests,
        slo_passing_requests=passing,
        ttft_violations=ttft_viol,
        tpot_violations=tpot_viol,
        e2el_violations=e2el_viol,
        sse_gap_violations=sse_gap_viol,
        insufficient_evidence_requests=insufficient_evidence,
        not_applicable_checks=not_applicable_checks,
        slo_spec=slo,
    )


def aggregate_goodput_summaries(scenarios: Sequence[ScenarioMetrics]) -> GoodputSummary | None:
    """Aggregate request-level GoodputSummary across scenarios carrying SLO evaluations."""
    with_gp = [sc for sc in scenarios if sc.goodput is not None]
    if not with_gp:
        return None
    total_req = sum(sc.goodput.total_requests for sc in with_gp if sc.goodput is not None)
    passing = sum(sc.goodput.slo_passing_requests for sc in with_gp if sc.goodput is not None)
    ttft_v = sum(sc.goodput.ttft_violations for sc in with_gp if sc.goodput is not None)
    tpot_v = sum(sc.goodput.tpot_violations for sc in with_gp if sc.goodput is not None)
    e2el_v = sum(sc.goodput.e2el_violations for sc in with_gp if sc.goodput is not None)
    sse_v = sum(sc.goodput.sse_gap_violations for sc in with_gp if sc.goodput is not None)
    insuff_v = sum(
        sc.goodput.insufficient_evidence_requests for sc in with_gp if sc.goodput is not None
    )
    na_v = sum(sc.goodput.not_applicable_checks for sc in with_gp if sc.goodput is not None)
    total_wall = sum(sc.wall_s for sc in with_gp)
    specs = [sc.goodput.slo_spec for sc in with_gp if sc.goodput is not None and sc.goodput.slo_spec is not None]
    shared_spec = specs[0] if specs and all(s == specs[0] for s in specs) else None
    return GoodputSummary(
        goodput_qps=round(passing / total_wall, 4) if total_wall > 0.0 else 0.0,
        slo_pass_rate=round(passing / total_req, 4) if total_req > 0 else 0.0,
        total_requests=total_req,
        slo_passing_requests=passing,
        ttft_violations=ttft_v,
        tpot_violations=tpot_v,
        e2el_violations=e2el_v,
        sse_gap_violations=sse_v,
        insufficient_evidence_requests=insuff_v,
        not_applicable_checks=na_v,
        slo_spec=shared_spec,
    )


def run_suite_scenarios(
    client: OpenAIEndpointClient,
    suite: SuiteSpec,
    *,
    run_nonce: str,
    builder: CalibratedPromptBuilder | None = None,
    slo_override: SloSpec | None = None,
    progress_cb=None,
) -> tuple[list[ScenarioMetrics], list[ColdJitFinding]]:
    """Execute all declarative scenarios in a SuiteSpec and detect cold-JIT anomalies."""
    prompt_builder = builder or CalibratedPromptBuilder.calibrate(client)
    metrics_list: list[ScenarioMetrics] = []
    jit_findings: list[ColdJitFinding] = []

    has_slo_override = slo_override is not None and slo_override.is_configured()
    for idx, spec in enumerate(suite.scenarios):
        active_slo = slo_override if has_slo_override else (spec.slo or suite.slo)
        first = _run_scenario_once(
            client,
            spec,
            prompt_builder,
            seed_base=10_000 * (idx + 1),
            nonce_prefix=f"{run_nonce}-{idx}-a",
            slo=active_slo,
            slo_override_applied=has_slo_override,
        )
        selected = first
        if spec.cold_jit_check and first.completed_requests > 0:
            warm = _run_scenario_once(
                client,
                spec,
                prompt_builder,
                seed_base=10_000 * (idx + 1) + 5000,
                nonce_prefix=f"{run_nonce}-{idx}-b",
                slo=active_slo,
                slo_override_applied=has_slo_override,
            )
            if warm.ttft_mean_ms > 0 and (first.ttft_mean_ms / warm.ttft_mean_ms) >= suite.cold_jit_ratio_threshold:
                ratio = first.ttft_mean_ms / warm.ttft_mean_ms
                jit_findings.append(
                    ColdJitFinding(
                        scenario_id=spec.scenario_id,
                        cold_ttft_ms=round(first.ttft_mean_ms, 1),
                        warm_ttft_ms=round(warm.ttft_mean_ms, 1),
                        ratio=round(ratio, 2),
                        message=(
                            f"Cold pass TTFT ({first.ttft_mean_ms:.1f}ms) was {ratio:.2f}x slower "
                            f"than warm pass ({warm.ttft_mean_ms:.1f}ms); check startup kernel warmup."
                        ),
                    )
                )
            selected = warm

        metrics_list.append(selected)
        if progress_cb is not None:
            progress_cb(selected)

    return metrics_list, jit_findings


def _run_scenario_once(
    client: OpenAIEndpointClient,
    spec: ScenarioSpec,
    builder: CalibratedPromptBuilder,
    *,
    seed_base: int,
    nonce_prefix: str,
    slo: SloSpec | None = None,
    slo_override_applied: bool = False,
) -> ScenarioMetrics:
    n_req = spec.num_requests or spec.concurrency
    prompts: list[str] = []

    if spec.prefix_hit_ratio > 0.0:
        shared_tokens = int(spec.input_tokens * spec.prefix_hit_ratio)
        unique_tokens = max(16, spec.input_tokens - shared_tokens)
        shared_prefix = builder.make_text(shared_tokens, seed=seed_base, nonce=f"{nonce_prefix}-pfx")
        # Warm shared prefix once into server APC before timing the measured batch.
        warm_prompt = f"{shared_prefix} {builder.make_text(64, seed=seed_base + 1)}"
        _ = client.chat_completion(warm_prompt, max_tokens=4, temperature=0.0, stream=False)
        for i in range(n_req):
            suffix = builder.make_text(unique_tokens, seed=seed_base + 100 + i, nonce=f"{nonce_prefix}-{i}")
            prompts.append(f"{shared_prefix} {suffix}")
    else:
        for i in range(n_req):
            prompts.append(
                builder.make_text(spec.input_tokens, seed=seed_base + 100 + i, nonce=f"{nonce_prefix}-{i}")
            )

    t0 = time.perf_counter()
    results: list[ChatCompletionResult]
    if spec.arrival_rate_rps is not None:
        max_workers = min(max(spec.concurrency, n_req), 256)
        futs = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for i, prompt in enumerate(prompts):
                target = t0 + i / spec.arrival_rate_rps
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                futs.append(
                    pool.submit(
                        client.chat_completion,
                        prompt,
                        max_tokens=spec.output_tokens,
                        temperature=0.0,
                        stream=True,
                        ignore_eos=spec.ignore_eos,
                    )
                )
            results = [f.result() for f in futs]
    else:
        with ThreadPoolExecutor(max_workers=spec.concurrency) as pool:
            results = list(
                pool.map(
                    lambda p: client.chat_completion(
                        p,
                        max_tokens=spec.output_tokens,
                        temperature=0.0,
                        stream=True,
                        ignore_eos=spec.ignore_eos,
                    ),
                    prompts,
                )
            )
    wall_s = max(1e-6, time.perf_counter() - t0)
    return aggregate_scenario_metrics(
        spec,
        results,
        wall_s,
        scenario_start=t0,
        slo=slo,
        slo_override_applied=slo_override_applied,
    )


def aggregate_scenario_metrics(
    spec: ScenarioSpec,
    results: list[ChatCompletionResult],
    wall_s: float,
    *,
    scenario_start: float | None = None,
    slo: SloSpec | None = None,
    slo_override_applied: bool = False,
) -> ScenarioMetrics:
    ok_res = [r for r in results if r.ok]
    n_total = len(results)
    n_ok = len(ok_res)
    n_failed = n_total - n_ok
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res]
    e2els = [r.wall_s * 1000.0 for r in ok_res]
    all_itls = [x for r in ok_res for x in r.itl_ms]
    all_sse_gaps = [x for r in ok_res for x in r.sse_gap_ms]
    tot_out = sum(r.completion_tokens for r in ok_res)
    output_cap_violations = (
        sum(1 for r in ok_res if r.completion_tokens > spec.output_tokens)
        if spec.output_tokens > 0
        else 0
    )

    intervals = [
        (r.first_token_ts, r.last_token_ts)
        for r in ok_res
        if r.first_token_ts is not None and r.last_token_ts is not None
    ]
    start = scenario_start
    if start is None and intervals:
        start = min(first for first, _ in intervals)
    timing_violations = 0
    for result in ok_res:
        first, last = result.first_token_ts, result.last_token_ts
        if not 0 <= result.wall_s <= wall_s:
            timing_violations += 1
        elif first is not None and last is not None and start is not None:
            if not start <= first <= last <= start + wall_s or last - first > result.wall_s:
                timing_violations += 1
    eff_stats = compute_effective_concurrency(intervals)

    wall_s_stored = (
        round(wall_s, 4)
        if wall_s >= 1e-4
        else (round(wall_s, 6) if wall_s > 0.0 else 0.0)
    )
    active_slo = slo or spec.slo
    effective_slo = active_slo if (active_slo is not None and active_slo.is_configured()) else None
    goodput = (
        compute_goodput_summary(results, wall_s_stored if wall_s_stored > 0.0 else wall_s, effective_slo)
        if effective_slo is not None
        else None
    )
    completion_rate = round(n_ok / n_total, 4) if n_total else 0.0
    error_rate = round(1.0 - completion_rate, 4) if n_total else 0.0
    output_tps = round(tot_out / wall_s_stored, 2) if wall_s_stored > 0.0 else 0.0

    return ScenarioMetrics(
        scenario_id=spec.scenario_id,
        title=spec.title,
        num_requests=n_total,
        completed_requests=n_ok,
        failed_requests=n_failed,
        avg_input_tokens=round(sum(r.prompt_tokens for r in ok_res) / n_ok, 1) if n_ok else 0.0,
        avg_cached_tokens=round(sum(r.cached_tokens for r in ok_res) / n_ok, 1) if n_ok else 0.0,
        total_output_tokens=tot_out,
        ttft_mean_ms=round(sum(ttfts) / n_ok, 1) if n_ok else 0.0,
        ttft_p50_ms=round(percentile(ttfts, 50.0), 1),
        ttft_p90_ms=round(percentile(ttfts, 90.0), 1),
        ttft_p99_ms=round(percentile(ttfts, 99.0), 1),
        tpot_mean_ms=round(sum(tpots) / n_ok, 2) if n_ok else 0.0,
        tpot_p90_ms=round(percentile(tpots, 90.0), 2),
        tpot_p99_ms=round(percentile(tpots, 99.0), 2),
        itl_p99_ms=round(percentile(all_itls, 99.0), 2),
        output_tps=output_tps,
        wall_s=wall_s_stored,
        completion_rate=completion_rate,
        error_rate=error_rate,
        timing_violations=timing_violations,
        output_cap_violations=output_cap_violations,
        prompt_tokens=spec.input_tokens,
        output_tokens=spec.output_tokens,
        concurrency=spec.concurrency,
        prefix_hit_ratio=spec.prefix_hit_ratio,
        scenario_name=spec.title,
        weight=spec.weight,
        effective_slo=effective_slo,
        slo_override_applied=slo_override_applied,
        e2el_mean_ms=round(sum(e2els) / n_ok, 1) if n_ok else None,
        e2el_p99_ms=round(percentile(e2els, 99.0), 1) if e2els else None,
        sse_gap_p50_ms=round(percentile(all_sse_gaps, 50.0), 2) if all_sse_gaps else None,
        sse_gap_p99_ms=round(percentile(all_sse_gaps, 99.0), 2) if all_sse_gaps else None,
        sse_gap_max_ms=round(max(all_sse_gaps), 2) if all_sse_gaps else None,
        goodput=goodput,
        effective_concurrency_mean=eff_stats.effective_concurrency_active_mean,
        effective_concurrency_active_mean=eff_stats.effective_concurrency_active_mean,
        effective_concurrency_wall_mean=eff_stats.effective_concurrency_wall_mean,
        stream_active_ratio=eff_stats.stream_active_ratio,
        effective_concurrency_max=eff_stats.effective_concurrency_max,
    )


def _merge_gate_case(gate_res: GateSuiteResult, case: GateCaseResult) -> GateSuiteResult:
    cases = [*gate_res.cases, case]
    failed_ids = list(gate_res.failed_case_ids)
    if not case.passed and case.case_id not in failed_ids:
        failed_ids.append(case.case_id)
    passed = gate_res.passed and case.passed and len(failed_ids) == 0
    return GateSuiteResult(passed=passed, cases=cases, failed_case_ids=failed_ids)


def _resolve_gate_config(
    suite_cfg: GateConfig | None,
    override_cfg: GateConfig | None,
) -> GateConfig:
    if suite_cfg is None and override_cfg is None:
        return GateConfig()
    if suite_cfg is None:
        assert override_cfg is not None
        return override_cfg
    if override_cfg is None:
        return suite_cfg
    merged = suite_cfg.model_dump()
    for field_name in override_cfg.model_fields_set:
        merged[field_name] = getattr(override_cfg, field_name)
    return GateConfig.model_validate(merged)


def _run_kv_checksum_gate(
    client: OpenAIEndpointClient,
    gate_cfg: GateConfig,
) -> GateCaseResult:
    assert gate_cfg.kv_checksum_ref is not None
    try:
        ref_map, paired_restored = load_kv_checksums_from_file(Path(gate_cfg.kv_checksum_ref))
    except Exception as exc:
        return GateCaseResult(
            case_id="kv_checksum_parity",
            kind="kv_checksum_parity",
            passed=False,
            reason=f"KV_CHECKSUM_REF_ERROR: {type(exc).__name__}: {sanitize_text(str(exc))}",
        )

    restored_map: dict[str, str] | None = None
    if gate_cfg.kv_checksum_restored is not None:
        try:
            restored_map, _ = load_kv_checksums_from_file(Path(gate_cfg.kv_checksum_restored))
        except Exception as exc:
            return GateCaseResult(
                case_id="kv_checksum_parity",
                kind="kv_checksum_parity",
                passed=False,
                reason=(
                    f"KV_CHECKSUM_RESTORED_ERROR: {type(exc).__name__}: "
                    f"{sanitize_text(str(exc))}"
                ),
            )
    elif paired_restored is not None:
        restored_map = paired_restored
    else:
        restored_map, err = fetch_kv_checksums_from_endpoint(
            client,
            path=gate_cfg.kv_checksum_endpoint_path,
        )
        if err is not None or restored_map is None:
            return GateCaseResult(
                case_id="kv_checksum_parity",
                kind="kv_checksum_parity",
                passed=False,
                reason=err or "KV_CHECKSUM_FETCH_FAILED: empty response",
            )

    return check_kv_checksum_parity(ref_map, restored_map)


def run_suite_with_gates(
    client: OpenAIEndpointClient,
    suite: SuiteSpec,
    fingerprint: EngineFingerprint,
    *,
    run_id: str,
    evalith_version: str = EVALITH_VERSION,
    skip_gates: bool = False,
    allow_inferred_apc: bool = False,
    slo_override: SloSpec | None = None,
    gate_config: GateConfig | None = None,
    builder: CalibratedPromptBuilder | None = None,
    progress_cb=None,
    gate_table_cb=None,
) -> tuple[ReceiptV1, bool]:
    """Execute the formal runner path: pre-gates -> scenarios -> post-gates -> ReceiptV1.

    Wires ``check_health_generate_probe``, ``check_zero_runtime_recompilations``, and
    ``check_kv_checksum_parity`` into ``ReceiptV1.gates`` alongside declarative accuracy/APC
    gates. Returns ``(receipt, aborted_on_gate_failure)``.
    """
    eff_cfg = _resolve_gate_config(suite.gate_config, gate_config)
    render_fp = (
        probe_render_fingerprint(client, metrics_url=eff_cfg.metrics_url)
        or fingerprint.render_fingerprint
    )
    resolved_fp = fingerprint.model_copy(update={"render_fingerprint": render_fp})

    if skip_gates:
        gate_res = GateSuiteResult(passed=False, failed_case_ids=["gates_skipped"])
    else:
        gate_res = run_gate_suite(
            client,
            suite.effective_gates(),
            fail_fast=False,
            allow_inferred_apc=allow_inferred_apc,
        )

    pre_runtime_failed = False
    if eff_cfg.health_generate_probe:
        probe_res = check_health_generate_probe(
            client,
            path=eff_cfg.health_generate_path,
            allow_unsupported=eff_cfg.allow_unsupported_health_generate,
        )
        gate_res = _merge_gate_case(gate_res, probe_res)
        if not probe_res.passed:
            pre_runtime_failed = True

    if gate_table_cb is not None and (not skip_gates or gate_res.cases):
        gate_table_cb(gate_res)

    applied_slo_override = (
        slo_override if (slo_override is not None and slo_override.is_configured()) else None
    )
    if (not skip_gates and not gate_res.passed) or pre_runtime_failed:
        receipt = ReceiptV1(
            evalith_version=evalith_version,
            run_id=run_id,
            suite_id=suite.suite_id,
            suite_digest=suite.compute_digest(),
            protocol_version=suite.protocol_version,
            slo_override=applied_slo_override,
            fingerprint=resolved_fp,
            render_fingerprint=render_fp,
            gates=gate_res,
        )
        return receipt, True

    prom_adapter: PrometheusMetricsAdapter | None = None
    before_snap: TelemetrySnapshot | None = None
    t_run_start = time.perf_counter()
    if eff_cfg.require_zero_recompilations:
        prom_url = eff_cfg.metrics_url or f"{client.base_url}/metrics"
        prom_adapter = PrometheusMetricsAdapter(prom_url, api_key=client.api_key)
        before_snap = prom_adapter.collect(phase="pre_scenarios", elapsed_s=0.0)

    scenarios, jit_findings = run_suite_scenarios(
        client,
        suite,
        run_nonce=run_id,
        builder=builder,
        slo_override=slo_override,
        progress_cb=progress_cb,
    )

    if eff_cfg.require_zero_recompilations:
        assert prom_adapter is not None
        after_snap = prom_adapter.collect(
            phase="post_scenarios",
            elapsed_s=max(0.0, time.perf_counter() - t_run_start),
        )
        recomp_res = check_zero_runtime_recompilations(
            before_snap,
            after_snap,
            require_telemetry=eff_cfg.require_recompilation_telemetry,
        )
        gate_res = _merge_gate_case(gate_res, recomp_res)

    if eff_cfg.kv_checksum_ref is not None:
        kv_res = _run_kv_checksum_gate(client, eff_cfg)
        gate_res = _merge_gate_case(gate_res, kv_res)

    telem_anomalies = detect_telemetry_anomalies(scenarios, source="candidate")
    receipt = ReceiptV1(
        evalith_version=evalith_version,
        run_id=run_id,
        suite_id=suite.suite_id,
        suite_digest=suite.compute_digest(),
        protocol_version=suite.protocol_version,
        slo_override=applied_slo_override,
        fingerprint=resolved_fp,
        render_fingerprint=render_fp,
        gates=gate_res,
        scenarios=scenarios,
        goodput=aggregate_goodput_summaries(scenarios),
        cold_jit_findings=jit_findings,
        telemetry_anomalies=telem_anomalies,
    )
    return receipt, False
