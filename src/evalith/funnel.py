"""Multi-fidelity early-stopping funnel (L0 -> L1 -> L2) and Bootstrap 95% CI evaluation."""

from __future__ import annotations

import random
import subprocess
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from evalith.client import OpenAIEndpointClient
from evalith.compare import detect_telemetry_anomalies, evaluate_verdict
from evalith.gates import run_gate_suite
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    capture_logprob_fingerprint,
    capture_teacher_forced_logprob_fingerprint,
    compare_logprob_fingerprints,
)
from evalith.runner import (
    CalibratedPromptBuilder,
    aggregate_goodput_summaries,
    percentile,
    run_suite_scenarios,
)
from evalith.schema import (
    EVALITH_VERSION,
    BootstrapInterval,
    ComparisonVerdict,
    EngineFingerprint,
    GateSuiteResult,
    GoodputSummary,
    LogprobDriftResult,
    NoiseCalibrationV1,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    SuiteSpec,
    VerdictStatus,
)


class L0MicroResult(BaseModel):
    passed: bool
    command: str
    exit_code: int
    excerpt: str = ""


class FunnelResultV1(BaseModel):
    """Structured outcome of a multi-fidelity L0 -> L1 -> L2 evaluation funnel."""

    schema_version: Literal["evalith.funnel.v1"] = "evalith.funnel.v1"
    stopped_stage: Literal["L0", "L1", "L2"]
    early_stopped: bool
    status: VerdictStatus
    l0: L0MicroResult | None = None
    l1_verdict: ComparisonVerdict | None = None
    l2_receipt: ReceiptV1 | None = None
    l2_verdict: ComparisonVerdict | None = None
    bootstrap_tps_ci: BootstrapInterval | None = None
    reasons: list[str] = Field(default_factory=list)


def bootstrap_gain_ci(
    candidate_samples: list[float],
    incumbent_samples: list[float],
    *,
    metric: str = "output_tps",
    n_resamples: int = 1000,
    seed: int = 2026,
    min_significant_pct: float = 0.0,
) -> BootstrapInterval:
    """Compute a deterministic non-parametric 95% bootstrap CI for % gain (cand vs inc)."""
    if not candidate_samples or not incumbent_samples:
        return BootstrapInterval(
            metric=metric,
            mean_pct=0.0,
            ci95_low_pct=0.0,
            ci95_high_pct=0.0,
            statistically_significant=False,
        )
    inc_mean = sum(incumbent_samples) / len(incumbent_samples)
    cand_mean = sum(candidate_samples) / len(candidate_samples)
    if inc_mean <= 0.0:
        return BootstrapInterval(
            metric=metric,
            mean_pct=0.0,
            ci95_low_pct=0.0,
            ci95_high_pct=0.0,
            statistically_significant=False,
        )
    point_pct = ((cand_mean - inc_mean) / inc_mean) * 100.0
    rng = random.Random(seed)
    n_c = len(candidate_samples)
    n_i = len(incumbent_samples)
    deltas: list[float] = []
    for _ in range(n_resamples):
        mc = sum(candidate_samples[rng.randrange(n_c)] for _ in range(n_c)) / n_c
        mi = sum(incumbent_samples[rng.randrange(n_i)] for _ in range(n_i)) / n_i
        if mi > 0.0:
            deltas.append(((mc - mi) / mi) * 100.0)
    lo = percentile(deltas, 2.5)
    hi = percentile(deltas, 97.5)
    return BootstrapInterval(
        metric=metric,
        mean_pct=round(point_pct, 2),
        ci95_low_pct=round(lo, 2),
        ci95_high_pct=round(hi, 2),
        statistically_significant=(lo > min_significant_pct),
    )


def _median_latency(items: list[ScenarioMetrics], field: str) -> float | None:
    values = [getattr(x, field) for x in items]
    return None if None in values else round(percentile(values, 50.0), 1)


def _median_metrics_across_passes(passes: list[list[ScenarioMetrics]]) -> list[ScenarioMetrics]:
    """Aggregate repeated L2 passes by taking median per scenario."""
    if len(passes) == 1:
        return passes[0]
    by_id: dict[str, list[ScenarioMetrics]] = {}
    order: list[str] = []
    for run in passes:
        for m in run:
            if m.scenario_id not in by_id:
                by_id[m.scenario_id] = []
                order.append(m.scenario_id)
            by_id[m.scenario_id].append(m)

    merged: list[ScenarioMetrics] = []
    for sid in order:
        items = by_id[sid]
        base = items[0]
        comp_req = int(round(percentile([float(x.completed_requests) for x in items], 50.0)))
        tot_out = int(round(percentile([float(x.total_output_tokens) for x in items], 50.0)))
        raw_wall = percentile([x.wall_s for x in items], 50.0)
        wall_s = (
            round(raw_wall, 4)
            if raw_wall >= 1e-4
            else (round(raw_wall, 6) if raw_wall > 0.0 else 0.0)
        )
        output_tps = round(tot_out / wall_s, 2) if wall_s > 0.0 else 0.0
        completion_rate = round(comp_req / base.num_requests, 4) if base.num_requests > 0 else 0.0
        error_rate = round(1.0 - completion_rate, 4) if base.num_requests > 0 else 0.0
        gp_items = [x.goodput for x in items if x.goodput is not None]
        merged_gp: GoodputSummary | None = None
        if gp_items:
            gp_total = base.num_requests
            gp_passing = min(
                comp_req,
                int(round(percentile([float(g.slo_passing_requests) for g in gp_items], 50.0))),
            )
            gp_insuff = min(
                max(0, gp_total - gp_passing),
                int(round(percentile([float(g.insufficient_evidence_requests) for g in gp_items], 50.0))),
            )
            max_viol_budget = max(0, gp_total - gp_passing - gp_insuff)
            merged_gp = GoodputSummary(
                goodput_qps=round(gp_passing / wall_s, 4) if wall_s > 0.0 else 0.0,
                slo_pass_rate=round(gp_passing / gp_total, 4) if gp_total > 0 else 0.0,
                total_requests=gp_total,
                slo_passing_requests=gp_passing,
                ttft_violations=min(
                    max_viol_budget,
                    int(round(percentile([float(g.ttft_violations) for g in gp_items], 50.0))),
                ),
                tpot_violations=min(
                    max_viol_budget,
                    int(round(percentile([float(g.tpot_violations) for g in gp_items], 50.0))),
                ),
                e2el_violations=min(
                    max_viol_budget,
                    int(round(percentile([float(g.e2el_violations) for g in gp_items], 50.0))),
                ),
                sse_gap_violations=min(
                    max_viol_budget,
                    int(round(percentile([float(g.sse_gap_violations) for g in gp_items], 50.0))),
                ),
                insufficient_evidence_requests=gp_insuff,
                not_applicable_checks=int(
                    round(percentile([float(g.not_applicable_checks) for g in gp_items], 50.0))
                ),
                slo_spec=gp_items[0].slo_spec,
            )
        merged.append(
            ScenarioMetrics(
                scenario_id=sid,
                title=base.title,
                num_requests=base.num_requests,
                completed_requests=comp_req,
                failed_requests=max(0, base.num_requests - comp_req),
                avg_input_tokens=round(percentile([x.avg_input_tokens for x in items], 50.0), 1),
                avg_cached_tokens=round(percentile([x.avg_cached_tokens for x in items], 50.0), 1),
                total_output_tokens=tot_out,
                ttft_mean_ms=round(percentile([x.ttft_mean_ms for x in items], 50.0), 1),
                ttft_p50_ms=round(percentile([x.ttft_p50_ms for x in items], 50.0), 1),
                ttft_p90_ms=round(percentile([x.ttft_p90_ms for x in items], 50.0), 1),
                ttft_p99_ms=round(percentile([x.ttft_p99_ms for x in items], 50.0), 1),
                tpot_mean_ms=round(percentile([x.tpot_mean_ms for x in items], 50.0), 2),
                tpot_p90_ms=round(percentile([x.tpot_p90_ms for x in items], 50.0), 2),
                tpot_p99_ms=round(percentile([x.tpot_p99_ms for x in items], 50.0), 2),
                itl_p99_ms=round(percentile([x.itl_p99_ms for x in items], 50.0), 2),
                output_tps=output_tps,
                wall_s=wall_s,
                timing_violations=sum(x.timing_violations for x in items),
                output_cap_violations=sum(x.output_cap_violations or 0 for x in items),
                e2el_mean_ms=_median_latency(items, "e2el_mean_ms"),
                e2el_p99_ms=_median_latency(items, "e2el_p99_ms"),
                completion_rate=completion_rate,
                error_rate=error_rate,
                prompt_tokens=base.prompt_tokens,
                output_tokens=base.output_tokens,
                concurrency=base.concurrency,
                prefix_hit_ratio=base.prefix_hit_ratio,
                scenario_name=base.scenario_name,
                weight=base.weight,
                effective_slo=base.effective_slo,
                slo_override_applied=base.slo_override_applied,
                goodput=merged_gp,
            )
        )
    return merged


def run_multi_fidelity_funnel(
    client: OpenAIEndpointClient,
    suite: SuiteSpec,
    fingerprint: EngineFingerprint,
    *,
    run_id: str,
    l0_micro_cmd: str | None = None,
    l0_timeout_s: int = 120,
    l1_probe_ids: list[str] | None = None,
    l1_min_tps_gain_pct: float = 0.0,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
    ref_logprob_fp: LogprobFingerprintV1 | None = None,
    noise_calibration: NoiseCalibrationV1 | None = None,
    require_bit_exact: bool = False,
    changed_files: Sequence[str] | None = None,
    policy: RegressionPolicy | None = None,
    l2_repeats: int = 1,
    progress_cb=None,
) -> FunnelResultV1:
    """Execute L0 (micro) -> L1 (gates + logprob + probe) -> L2 (full matrix + optional repeats)."""
    pol = policy or RegressionPolicy()
    l0_res: L0MicroResult | None = None

    # ---- Stage L0: Optional fast microbenchmark / FP64 parity command ----
    if l0_micro_cmd:
        proc = subprocess.run(
            l0_micro_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=l0_timeout_s,
            check=False,
        )
        excerpt = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
        l0_res = L0MicroResult(
            passed=proc.returncode == 0,
            command=l0_micro_cmd,
            exit_code=proc.returncode,
            excerpt=excerpt,
        )
        if not l0_res.passed:
            return FunnelResultV1(
                stopped_stage="L0",
                early_stopped=True,
                status=VerdictStatus.REJECTED,
                l0=l0_res,
                reasons=[f"L0 micro gate exited with code {proc.returncode}"],
            )

    # ---- Stage L1: Fail-stop accuracy/APC gates + optional logprob drift + probe scenarios ----
    gate_res: GateSuiteResult = run_gate_suite(client, suite.effective_gates(), fail_fast=False)
    lp_drift: LogprobDriftResult | None = None
    if gate_res.passed and ref_logprob_fp is not None:
        if ref_logprob_fp.mode == "teacher_forced":
            cand_lp = capture_teacher_forced_logprob_fingerprint(
                client,
                ref_logprob_fp,
                engine=fingerprint.engine,
                version=fingerprint.version,
            )
        else:
            cand_lp = capture_logprob_fingerprint(
                client, engine=fingerprint.engine, version=fingerprint.version
            )
        lp_drift = compare_logprob_fingerprints(
            cand_lp,
            ref_logprob_fp,
            calibration=noise_calibration,
            require_bit_exact=require_bit_exact,
            changed_files=changed_files,
        )

    if not gate_res.passed or (lp_drift is not None and not lp_drift.passed):
        reasons: list[str] = []
        if not gate_res.passed:
            reasons.append(f"L1 gates failed: {', '.join(gate_res.failed_case_ids)}")
        if lp_drift is not None and not lp_drift.passed:
            reasons.append(f"L1 logprob drift failed: {lp_drift.reason}")
        failed_receipt = ReceiptV1(
            evalith_version=EVALITH_VERSION,
            run_id=run_id,
            suite_id=suite.suite_id,
            suite_digest=suite.compute_digest(),
            protocol_version=suite.protocol_version,
            fingerprint=fingerprint,
            gates=gate_res,
            logprob_drift=lp_drift,
        )
        return FunnelResultV1(
            stopped_stage="L1",
            early_stopped=True,
            status=VerdictStatus.REJECTED,
            l0=l0_res,
            l2_receipt=failed_receipt,
            reasons=reasons,
        )

    suite_digest = suite.compute_digest()
    builder = CalibratedPromptBuilder.calibrate(client)
    l1_verdict: ComparisonVerdict | None = None
    probe_ids = set(l1_probe_ids or [])
    if probe_ids and incumbent is not None:
        probe_scenarios = [s for s in suite.scenarios if s.scenario_id in probe_ids]
        if probe_scenarios:
            probe_suite = SuiteSpec(
                suite_id=suite.suite_id,
                protocol_version=suite.protocol_version,
                gates=suite.gates,
                gate_config=suite.gate_config,
                slo=suite.slo,
                scenarios=probe_scenarios,
                cold_jit_ratio_threshold=suite.cold_jit_ratio_threshold,
            )
            probe_digest = probe_suite.compute_digest()
            probe_metrics, probe_jit = run_suite_scenarios(
                client,
                probe_suite,
                run_nonce=f"{run_id}-l1",
                builder=builder,
                progress_cb=progress_cb,
            )
            probe_receipt = ReceiptV1(
                evalith_version=EVALITH_VERSION,
                run_id=f"{run_id}-l1",
                suite_id=probe_suite.suite_id,
                suite_digest=probe_digest,
                protocol_version=probe_suite.protocol_version,
                fingerprint=fingerprint,
                gates=gate_res,
                scenarios=probe_metrics,
                goodput=aggregate_goodput_summaries(probe_metrics),
                cold_jit_findings=probe_jit,
                logprob_drift=lp_drift,
            )
            l1_policy = RegressionPolicy(
                max_tps_regression_pct=pol.max_tps_regression_pct,
                max_ttft_regression_pct=pol.max_ttft_regression_pct,
                max_tpot_regression_pct=pol.max_tpot_regression_pct,
                min_weighted_tps_gain_pct=l1_min_tps_gain_pct,
                min_completion_rate=pol.min_completion_rate,
                strict_evidence=pol.strict_evidence,
                require_trusted_suite=pol.require_trusted_suite,
            )
            inc_probe_scenarios = [s for s in incumbent.scenarios if s.scenario_id in probe_ids]
            inc_probe_updates: dict[str, object] = {
                "scenarios": inc_probe_scenarios,
                "goodput": aggregate_goodput_summaries(inc_probe_scenarios),
            }
            if incumbent.suite_digest == suite_digest:
                inc_probe_updates["suite_digest"] = probe_digest
            inc_probe = (
                incumbent.model_copy(update=inc_probe_updates)
                if inc_probe_scenarios
                else incumbent
            )
            l1_verdict = evaluate_verdict(
                probe_receipt,
                incumbent=inc_probe,
                policy=l1_policy,
                trusted_suite=probe_suite,
            )
            if l1_verdict.status == VerdictStatus.REJECTED:
                return FunnelResultV1(
                    stopped_stage="L1",
                    early_stopped=True,
                    status=VerdictStatus.REJECTED,
                    l0=l0_res,
                    l1_verdict=l1_verdict,
                    l2_receipt=probe_receipt,
                    reasons=[
                        "Early-stopped at L1 probe before running full L2 suite.",
                        *l1_verdict.reasons,
                    ],
                )

    # ---- Stage L2: Full declarative serving matrix (+ optional repeated passes for 95% CI) ----
    repeats = max(1, l2_repeats)
    all_passes: list[list[ScenarioMetrics]] = []
    all_jit = []
    for rep in range(repeats):
        m_pass, jit_pass = run_suite_scenarios(
            client,
            suite,
            run_nonce=f"{run_id}-l2-{rep}",
            builder=builder,
            progress_cb=progress_cb,
        )
        all_passes.append(m_pass)
        all_jit.extend(jit_pass)

    merged_metrics = _median_metrics_across_passes(all_passes)
    l2_receipt = ReceiptV1(
        evalith_version=EVALITH_VERSION,
        run_id=run_id,
        suite_id=suite.suite_id,
        suite_digest=suite_digest,
        protocol_version=suite.protocol_version,
        fingerprint=fingerprint,
        gates=gate_res,
        scenarios=merged_metrics,
        goodput=aggregate_goodput_summaries(merged_metrics),
        cold_jit_findings=all_jit,
        telemetry_anomalies=detect_telemetry_anomalies(merged_metrics, source="candidate"),
        logprob_drift=lp_drift,
    )
    weights = {s.scenario_id: s.weight for s in suite.scenarios}
    l2_verdict = evaluate_verdict(
        l2_receipt,
        incumbent=incumbent,
        competitor=competitor,
        policy=pol,
        scenario_weights=weights,
        trusted_suite=suite,
    )

    ci_interval: BootstrapInterval | None = None
    if repeats >= 2 and incumbent is not None:
        inc_map = incumbent.scenario_map()
        cand_ratios: list[float] = []
        inc_ones: list[float] = []
        for rep_metrics in all_passes:
            for sc in rep_metrics:
                inc_sc = inc_map.get(sc.scenario_id)
                baseline = inc_sc.measured_output_tps if inc_sc else None
                measured = sc.measured_output_tps
                if baseline is not None and baseline > 0 and measured is not None:
                    cand_ratios.append(measured / baseline)
                    inc_ones.append(1.0)
        if cand_ratios:
            ci_interval = bootstrap_gain_ci(
                cand_ratios,
                inc_ones,
                metric="output_tps_ratio",
                min_significant_pct=pol.min_weighted_tps_gain_pct,
            )

    return FunnelResultV1(
        stopped_stage="L2",
        early_stopped=False,
        status=l2_verdict.status,
        l0=l0_res,
        l1_verdict=l1_verdict,
        l2_receipt=l2_receipt,
        l2_verdict=l2_verdict,
        bootstrap_tps_ci=ci_interval,
        reasons=list(l2_verdict.reasons),
    )
