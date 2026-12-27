"""Declarative workload matrix runner with auto token-ratio calibration and cold-JIT checks."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.schema import (
    ColdJitFinding,
    GoodputSummary,
    ScenarioMetrics,
    ScenarioSpec,
    SloSpec,
    SuiteSpec,
)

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


def compute_effective_concurrency(
    intervals: Sequence[tuple[float, float]],
) -> tuple[float | None, int | None]:
    """Compute time-averaged and peak active stream overlap over [first_token_ts, last_token_ts].

    Returns ``(mean, max)`` over the union of active decode intervals (so strictly serial
    streams yield ``(1.0, 1)`` and ``N`` fully overlapping streams yield ``(float(N), N)``).
    Returns ``(None, None)`` when no valid intervals are provided.
    """
    valid = [(float(s), float(e)) for s, e in intervals if e >= s]
    if not valid:
        return None, None

    non_degenerate = [(s, e) for s, e in valid if e > s]
    point_counts: dict[float, int] = {}
    for s, e in valid:
        if e == s:
            point_counts[s] = point_counts.get(s, 0) + 1

    if not non_degenerate:
        max_pts = max(point_counts.values(), default=1)
        return round(float(max_pts), 3), max_pts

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

    if active_union_time <= 0.0:
        return round(float(max(1, max_active)), 3), max(1, max_active)
    return round(weighted_area / active_union_time, 3), max_active


def compute_goodput_summary(
    results: Sequence[ChatCompletionResult],
    wall_s: float,
    slo: SloSpec,
) -> GoodputSummary:
    """Evaluate request-level joint SLO Goodput: ok AND all configured SLOs satisfied / wall_s."""
    total_requests = len(results)
    passing = 0
    ttft_viol = 0
    tpot_viol = 0
    e2el_viol = 0
    sse_gap_viol = 0

    for r in results:
        if not r.ok:
            continue
        req_ok = True
        if slo.ttft_ms is not None and r.ttft_ms > slo.ttft_ms:
            ttft_viol += 1
            req_ok = False
        if slo.tpot_ms is not None and r.tpot_ms > slo.tpot_ms:
            tpot_viol += 1
            req_ok = False
        req_e2el_ms = r.wall_s * 1000.0
        if slo.e2el_ms is not None and req_e2el_ms > slo.e2el_ms:
            e2el_viol += 1
            req_ok = False
        req_sse_gap_p99 = percentile(list(r.sse_gap_ms), 99.0) if r.sse_gap_ms else 0.0
        if slo.sse_gap_p99_ms is not None and req_sse_gap_p99 > slo.sse_gap_p99_ms:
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

    for idx, spec in enumerate(suite.scenarios):
        active_slo = slo_override or spec.slo or suite.slo
        first = _run_scenario_once(
            client,
            spec,
            prompt_builder,
            seed_base=10_000 * (idx + 1),
            nonce_prefix=f"{run_nonce}-{idx}-a",
            slo=active_slo,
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
    return aggregate_scenario_metrics(spec, results, wall_s, slo=slo)


def aggregate_scenario_metrics(
    spec: ScenarioSpec,
    results: list[ChatCompletionResult],
    wall_s: float,
    *,
    slo: SloSpec | None = None,
) -> ScenarioMetrics:
    ok_res = [r for r in results if r.ok]
    n_total = len(results)
    n_ok = len(ok_res)
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res]
    e2els = [r.wall_s * 1000.0 for r in ok_res]
    all_itls = [x for r in ok_res for x in r.itl_ms]
    all_sse_gaps = [x for r in ok_res for x in r.sse_gap_ms]
    tot_out = sum(r.completion_tokens for r in ok_res)

    intervals = [
        (r.first_token_ts, r.last_token_ts)
        for r in ok_res
        if r.first_token_ts is not None and r.last_token_ts is not None
    ]
    eff_conc_mean, eff_conc_max = compute_effective_concurrency(intervals)

    active_slo = slo or spec.slo
    goodput = (
        compute_goodput_summary(results, wall_s, active_slo)
        if active_slo is not None and active_slo.is_configured()
        else None
    )

    return ScenarioMetrics(
        scenario_id=spec.scenario_id,
        title=spec.title,
        num_requests=n_total,
        completed_requests=n_ok,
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
        output_tps=round(tot_out / wall_s, 1),
        wall_s=round(wall_s, 2),
        completion_rate=round(n_ok / n_total, 4) if n_total else 0.0,
        e2el_mean_ms=round(sum(e2els) / n_ok, 1) if n_ok else None,
        e2el_p99_ms=round(percentile(e2els, 99.0), 1) if e2els else None,
        sse_gap_p50_ms=round(percentile(all_sse_gaps, 50.0), 2) if all_sse_gaps else None,
        sse_gap_p99_ms=round(percentile(all_sse_gaps, 99.0), 2) if all_sse_gaps else None,
        goodput=goodput,
        effective_concurrency_mean=eff_conc_mean,
        effective_concurrency_max=eff_conc_max,
    )
