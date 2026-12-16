"""Admission verdict engine, telemetry sanity checks, receipt ledger, and PR Markdown renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import statistics
from typing import Any, Literal

from evalith.privacy import sanitize_receipt, sanitize_text
from evalith.schema import (
    BaselineDriftAssessment,
    ComparisonVerdict,
    ReceiptV1,
    RegressionPolicy,
    ScenarioDelta,
    ScenarioMetrics,
    TelemetryAnomaly,
    VerdictStatus,
)


def _pct_change(new: float, old: float | None) -> float | None:
    if old is None or old <= 0.0:
        return None
    return round(((new - old) / old) * 100.0, 2)


def detect_systematic_baseline_drift(
    history: Sequence[Mapping[str, Any]],
    accepted_val: float | None,
    *,
    direction: Literal["max", "min"] = "max",
    window: int = 6,
    min_rejected_samples: int = 4,
    min_drop_pct: float = 0.5,
    max_drop_pct: float = 5.8,
    max_cluster_spread_pct: float = 2.2,
) -> BaselineDriftAssessment:
    """Detect if recent rejected runs cluster tightly below an outlier/throttled incumbent baseline.

    When >= ``min_rejected_samples`` rejected runs inside the last ``window`` trials all fall inside
    ``[-max_drop_pct, -min_drop_pct]`` relative to ``accepted_val`` with a tight intra-cluster spread
    (``<= max_cluster_spread_pct``), the incumbent baseline is likely an optimistic outlier or the host
    has thermally/allocator-drifted, so recalibrating the incumbent prevents overnight false rejections.
    """
    if not isinstance(accepted_val, (int, float)) or float(accepted_val) <= 0.0:
        return BaselineDriftAssessment(
            drift_suspected=False,
            direction=direction,
            reason="Accepted incumbent metric is missing or non-positive.",
        )

    recent = list(history)[-max(1, int(window)) :]
    measured_vals: list[float] = []
    for entry in recent:
        verdict_raw = str(entry.get("verdict") or entry.get("status") or "").strip().lower()
        if verdict_raw not in {"reject", "rejected", "verify_rejected", "screen_rejected"}:
            continue
        raw_val = entry.get("measured_primary")
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and float(raw_val) > 0.0:
            measured_vals.append(float(raw_val))

    ref = float(accepted_val)
    if len(measured_vals) < min_rejected_samples:
        return BaselineDriftAssessment(
            drift_suspected=False,
            sample_count=len(measured_vals),
            accepted_value=round(ref, 4),
            direction=direction,
            reason=(
                f"Insufficient rejected samples ({len(measured_vals)} < {min_rejected_samples}) "
                "to diagnose systematic baseline drift."
            ),
        )

    rel_deltas = [
        round(((ref / v) - 1.0) * 100.0 if direction == "min" else ((v / ref) - 1.0) * 100.0, 3)
        for v in measured_vals
    ]
    mean_v = statistics.mean(measured_vals)
    spread_pct = ((max(measured_vals) - min(measured_vals)) / max(1e-6, mean_v)) * 100.0
    all_in_band = all(-max_drop_pct <= d <= -min_drop_pct for d in rel_deltas)
    suspected = all_in_band and spread_pct <= max_cluster_spread_pct
    if suspected:
        reason = (
            f"Systematic baseline drift suspected: {len(measured_vals)} recent rejected runs "
            f"clustered in [{min(rel_deltas):+.2f}%, {max(rel_deltas):+.2f}%] vs incumbent={ref:.3f} "
            f"(spread={spread_pct:.2f}% <= {max_cluster_spread_pct:.2f}%); recommend incumbent recalibration."
        )
    else:
        reason = (
            f"No systematic drift: {len(measured_vals)} rejected runs in "
            f"[{min(rel_deltas):+.2f}%, {max(rel_deltas):+.2f}%], spread={spread_pct:.2f}%."
        )
    return BaselineDriftAssessment(
        drift_suspected=suspected,
        sample_count=len(measured_vals),
        accepted_value=round(ref, 4),
        recent_mean_value=round(mean_v, 4),
        rel_deltas_pct=rel_deltas,
        cluster_spread_pct=round(spread_pct, 3),
        direction=direction,
        recommended_action="recalibrate_incumbent" if suspected else "none",
        reason=reason,
    )


def _weighted_receipt_tps(
    receipt: ReceiptV1,
    scenario_ids: set[str],
    scenario_weights: Mapping[str, float] | None = None,
) -> float | None:
    weights = scenario_weights or {}
    num = 0.0
    den = 0.0
    for sc in receipt.scenarios:
        if sc.scenario_id not in scenario_ids or sc.output_tps <= 0.0:
            continue
        w = float(weights.get(sc.scenario_id, 1.0))
        num += w * sc.output_tps
        den += w
    if den <= 0.0:
        return None
    return num / den


def detect_receipt_baseline_drift(
    incumbent: ReceiptV1,
    rejected_receipts: Sequence[ReceiptV1],
    *,
    scenario_weights: Mapping[str, float] | None = None,
    window: int = 6,
    min_rejected_samples: int = 4,
    min_drop_pct: float = 0.5,
    max_drop_pct: float = 5.8,
    max_cluster_spread_pct: float = 2.2,
) -> BaselineDriftAssessment:
    """Run systematic baseline drift detection directly over saved ReceiptV1 artifacts."""
    inc_ids = {s.scenario_id for s in incumbent.scenarios if s.output_tps > 0.0}
    inc_primary = _weighted_receipt_tps(incumbent, inc_ids, scenario_weights)
    if inc_primary is None:
        return BaselineDriftAssessment(
            drift_suspected=False,
            direction="max",
            reason="Incumbent receipt has no positive-TPS scenarios for drift detection.",
        )

    history: list[dict[str, Any]] = []
    for rec in rejected_receipts:
        val = _weighted_receipt_tps(rec, inc_ids, scenario_weights)
        if val is not None:
            history.append({"verdict": "reject", "measured_primary": val})

    return detect_systematic_baseline_drift(
        history,
        inc_primary,
        direction="max",
        window=window,
        min_rejected_samples=min_rejected_samples,
        min_drop_pct=min_drop_pct,
        max_drop_pct=max_drop_pct,
        max_cluster_spread_pct=max_cluster_spread_pct,
    )


def detect_telemetry_anomalies(
    scenarios: list[ScenarioMetrics],
    *,
    source: Literal["candidate", "incumbent", "competitor"] = "candidate",
    min_wall_s: float = 0.25,
    min_avg_output_tokens: float = 16.0,
    min_valid_tpot_ms: float = 0.2,
    max_single_req_ttft_ratio: float = 0.92,
) -> list[TelemetryAnomaly]:
    """Detect broken streaming timing (e.g., missed reasoning delta keys or buffered SSE)."""
    anomalies: list[TelemetryAnomaly] = []
    for sc in scenarios:
        if sc.completed_requests <= 0:
            continue
        if sc.total_output_tokens <= 0:
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="ZERO_OUTPUT_TOKENS",
                    source=source,
                    message=(
                        f"{sc.scenario_id} ({source}): completed {sc.completed_requests} req(s) "
                        "but recorded 0 output tokens."
                    ),
                )
            )
            continue

        avg_out = sc.total_output_tokens / sc.completed_requests
        if avg_out < min_avg_output_tokens or sc.wall_s < min_wall_s:
            continue

        if sc.tpot_mean_ms < min_valid_tpot_ms:
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="TPOT_NEAR_ZERO",
                    source=source,
                    message=(
                        f"{sc.scenario_id} ({source}): tpot_mean_ms={sc.tpot_mean_ms:.2f}ms with "
                        f"avg_out={avg_out:.0f} tokens over wall={sc.wall_s:.2f}s — likely "
                        "unparsed reasoning delta or buffered non-streaming SSE chunks."
                    ),
                )
            )
            continue

        if sc.num_requests == 1:
            ttft_ratio = sc.ttft_mean_ms / (sc.wall_s * 1000.0)
            if ttft_ratio > max_single_req_ttft_ratio:
                anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sc.scenario_id,
                        code="TTFT_DOMINATES_WALL",
                        source=source,
                        message=(
                            f"{sc.scenario_id} ({source}): single-request TTFT "
                            f"({sc.ttft_mean_ms:.1f}ms) is {ttft_ratio * 100:.1f}% of wall time "
                            f"({sc.wall_s * 1000:.1f}ms) with avg_out={avg_out:.0f} tokens."
                        ),
                    )
                )
    return anomalies


def evaluate_verdict(
    candidate: ReceiptV1,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
    policy: RegressionPolicy | None = None,
    scenario_weights: dict[str, float] | None = None,
) -> ComparisonVerdict:
    """Compare candidate against incumbent & optional competitor under deterministic rules."""
    pol = policy or RegressionPolicy()
    weights = scenario_weights or {}
    inc_map = incumbent.scenario_map() if incumbent is not None else {}
    comp_map = competitor.scenario_map() if competitor is not None else {}

    cand_anomalies = detect_telemetry_anomalies(candidate.scenarios, source="candidate")
    inc_anomalies = (
        detect_telemetry_anomalies(incumbent.scenarios, source="incumbent")
        if incumbent is not None
        else []
    )
    comp_anomalies = (
        detect_telemetry_anomalies(competitor.scenarios, source="competitor")
        if competitor is not None
        else []
    )

    # Merge any pre-recorded anomalies on candidate receipt without duplicates.
    seen_anom: set[tuple[str, str, str]] = {
        (a.source, a.scenario_id, a.code) for a in cand_anomalies
    }
    for existing in candidate.telemetry_anomalies:
        key = (existing.source, existing.scenario_id, existing.code)
        if key not in seen_anom:
            cand_anomalies.append(existing)
            seen_anom.add(key)

    all_anomalies = [*cand_anomalies, *inc_anomalies, *comp_anomalies]
    cand_bad_sids = {a.scenario_id for a in cand_anomalies}
    inc_bad_sids = {a.scenario_id for a in inc_anomalies}
    comp_bad_sids = {a.scenario_id for a in comp_anomalies}

    reasons: list[str] = []
    deltas: list[ScenarioDelta] = []
    any_regression = False

    if pol.require_gates_pass and not candidate.gates.passed:
        reasons.append(
            f"Correctness/APC gate failed: {', '.join(candidate.gates.failed_case_ids)}"
        )

    if pol.reject_telemetry_anomalies and cand_anomalies:
        any_regression = True
        codes = ", ".join(f"{a.scenario_id}:{a.code}" for a in cand_anomalies)
        reasons.append(f"Candidate telemetry anomaly detected ({codes})")

    weighted_gain_num = 0.0
    weighted_gain_den = 0.0

    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        comp = comp_map.get(sc.scenario_id)
        cand_bad = sc.scenario_id in cand_bad_sids
        inc_bad = sc.scenario_id in inc_bad_sids
        comp_bad = sc.scenario_id in comp_bad_sids

        inc_ttft_pct = (
            None
            if (cand_bad or inc_bad)
            else _pct_change(sc.ttft_mean_ms, inc.ttft_mean_ms if inc else None)
        )
        inc_tpot_pct = (
            None
            if (cand_bad or inc_bad)
            else _pct_change(sc.tpot_mean_ms, inc.tpot_mean_ms if inc else None)
        )
        inc_itl_pct = (
            None
            if (cand_bad or inc_bad)
            else _pct_change(sc.itl_p99_ms, inc.itl_p99_ms if inc else None)
        )
        inc_tps_pct = _pct_change(sc.output_tps, inc.output_tps if inc else None)

        comp_ttft_pct = (
            None
            if (cand_bad or comp_bad)
            else _pct_change(sc.ttft_mean_ms, comp.ttft_mean_ms if comp else None)
        )
        comp_tpot_pct = (
            None
            if (cand_bad or comp_bad)
            else _pct_change(sc.tpot_mean_ms, comp.tpot_mean_ms if comp else None)
        )
        comp_itl_pct = (
            None
            if (cand_bad or comp_bad)
            else _pct_change(sc.itl_p99_ms, comp.itl_p99_ms if comp else None)
        )
        comp_tps_pct = _pct_change(sc.output_tps, comp.output_tps if comp else None)

        reg_reasons: list[str] = []
        if sc.completion_rate < pol.min_completion_rate:
            reg_reasons.append(
                f"completion_rate={sc.completion_rate:.3f} < {pol.min_completion_rate:.3f}"
            )
        if inc_tps_pct is not None and inc_tps_pct < -pol.max_tps_regression_pct:
            reg_reasons.append(
                f"TPS regressed {inc_tps_pct:+.2f}% (limit -{pol.max_tps_regression_pct:.1f}%)"
            )
        if inc_ttft_pct is not None and inc_ttft_pct > pol.max_ttft_regression_pct:
            reg_reasons.append(
                f"TTFT regressed {inc_ttft_pct:+.2f}% (limit +{pol.max_ttft_regression_pct:.1f}%)"
            )
        if inc_tpot_pct is not None and inc_tpot_pct > pol.max_tpot_regression_pct:
            reg_reasons.append(
                f"TPOT regressed {inc_tpot_pct:+.2f}% (limit +{pol.max_tpot_regression_pct:.1f}%)"
            )
        if (
            inc is not None
            and inc_itl_pct is not None
            and sc.itl_p99_ms >= pol.min_itl_p99_gate_ms
            and inc.itl_p99_ms >= pol.min_itl_p99_gate_ms
            and inc_itl_pct > pol.max_itl_p99_regression_pct
        ):
            reg_reasons.append(
                f"ITL p99 regressed {inc_itl_pct:+.2f}% "
                f"({inc.itl_p99_ms:.1f}ms -> {sc.itl_p99_ms:.1f}ms, "
                f"limit +{pol.max_itl_p99_regression_pct:.1f}%)"
            )
        if (
            pol.max_itl_p99_absolute_ms is not None
            and not cand_bad
            and sc.itl_p99_ms > pol.max_itl_p99_absolute_ms
        ):
            reg_reasons.append(
                f"ITL p99={sc.itl_p99_ms:.1f}ms exceeds cap {pol.max_itl_p99_absolute_ms:.1f}ms"
            )

        if reg_reasons:
            any_regression = True
            reasons.append(f"{sc.scenario_id}: {'; '.join(reg_reasons)}")

        if inc_tps_pct is not None:
            w = weights.get(sc.scenario_id, 1.0)
            weighted_gain_num += w * inc_tps_pct
            weighted_gain_den += w

        deltas.append(
            ScenarioDelta(
                scenario_id=sc.scenario_id,
                title=sc.title,
                candidate_ttft_ms=sc.ttft_mean_ms,
                candidate_tpot_ms=sc.tpot_mean_ms,
                candidate_itl_p99_ms=sc.itl_p99_ms,
                candidate_tps=sc.output_tps,
                incumbent_ttft_ms=inc.ttft_mean_ms if inc else None,
                incumbent_tpot_ms=inc.tpot_mean_ms if inc else None,
                incumbent_itl_p99_ms=inc.itl_p99_ms if inc else None,
                incumbent_tps=inc.output_tps if inc else None,
                vs_incumbent_ttft_pct=inc_ttft_pct,
                vs_incumbent_tpot_pct=inc_tpot_pct,
                vs_incumbent_itl_p99_pct=inc_itl_pct,
                vs_incumbent_tps_pct=inc_tps_pct,
                competitor_ttft_ms=comp.ttft_mean_ms if comp else None,
                competitor_tpot_ms=comp.tpot_mean_ms if comp else None,
                competitor_itl_p99_ms=comp.itl_p99_ms if comp else None,
                competitor_tps=comp.output_tps if comp else None,
                vs_competitor_ttft_pct=comp_ttft_pct,
                vs_competitor_tpot_pct=comp_tpot_pct,
                vs_competitor_itl_p99_pct=comp_itl_pct,
                vs_competitor_tps_pct=comp_tps_pct,
                telemetry_anomalous=(cand_bad or inc_bad or comp_bad),
                regressed=bool(reg_reasons),
                regression_reasons=reg_reasons,
            )
        )

    weighted_tps_gain = (
        round(weighted_gain_num / weighted_gain_den, 2) if weighted_gain_den > 0.0 else None
    )

    # Agent-Trace Strict SLO Goodput comparison (Phase 3) when receipts carry `agent_trace`.
    agent_goodput_gain: float | None = None
    cand_at = candidate.agent_trace
    inc_at = incumbent.agent_trace if incumbent is not None else None
    if cand_at is not None:
        if cand_at.total_turns > 0:
            turn_completion = cand_at.completed_turns / float(cand_at.total_turns)
            if turn_completion < pol.min_completion_rate:
                any_regression = True
                reasons.append(
                    f"agent_trace: turn completion_rate={turn_completion:.3f} < {pol.min_completion_rate:.3f}"
                )
        if inc_at is not None:
            agent_goodput_gain = _pct_change(
                cand_at.goodput_output_tps, inc_at.goodput_output_tps
            )
            if (
                agent_goodput_gain is not None
                and agent_goodput_gain < -pol.max_goodput_regression_pct
            ):
                any_regression = True
                reasons.append(
                    f"agent_trace: strict-SLO goodput regressed {agent_goodput_gain:+.2f}% "
                    f"(limit -{pol.max_goodput_regression_pct:.1f}%)"
                )
            lost_kv_delta_pp = (
                cand_at.lost_kv_reuse_ratio - inc_at.lost_kv_reuse_ratio
            ) * 100.0
            if lost_kv_delta_pp > pol.max_lost_kv_reuse_regression_pct:
                any_regression = True
                reasons.append(
                    f"agent_trace: lost_kv_reuse_ratio increased +{lost_kv_delta_pp:.2f}pp "
                    f"({inc_at.lost_kv_reuse_ratio * 100:.1f}% -> {cand_at.lost_kv_reuse_ratio * 100:.1f}%, "
                    f"limit +{pol.max_lost_kv_reuse_regression_pct:.1f}pp)"
                )

    primary_gain = weighted_tps_gain if weighted_tps_gain is not None else agent_goodput_gain
    diag_or_ineligible = (
        candidate.receipt_kind == "diagnostic"
        or not candidate.certification_eligible
        or bool(candidate.fingerprint.extra_flags.get("diagnostic_only"))
    )

    if (pol.require_gates_pass and not candidate.gates.passed) or any_regression:
        status = VerdictStatus.REJECTED
    elif diag_or_ineligible:
        status = VerdictStatus.INCONCLUSIVE
        block_detail = (
            "; ".join(candidate.certification_block_reasons)
            if candidate.certification_block_reasons
            else f"receipt_kind={candidate.receipt_kind}"
        )
        reasons.append(f"Receipt is not eligible for certification ({block_detail}).")
    elif incumbent is None:
        if candidate.receipt_kind == "measurement":
            status = VerdictStatus.INCONCLUSIVE
            reasons.append(
                "Measurement receipt requires a matched incumbent baseline for certification."
            )
        else:
            status = VerdictStatus.ACCEPTED if candidate.gates.passed else VerdictStatus.REJECTED
            if not reasons:
                reasons.append("Gates passed; no incumbent provided for relative regression check.")
    elif primary_gain is None:
        status = VerdictStatus.INCONCLUSIVE
        reasons.append("No overlapping scenarios or agent-trace metrics between candidate and incumbent.")
    elif primary_gain >= pol.min_weighted_tps_gain_pct:
        status = VerdictStatus.ACCEPTED
        metric_name = "Weighted TPS" if weighted_tps_gain is not None else "Agent-Trace goodput"
        reasons.append(
            f"{metric_name} gain {primary_gain:+.2f}% >= {pol.min_weighted_tps_gain_pct:.1f}% "
            "with zero regressions and 100% gate pass."
        )
    else:
        status = VerdictStatus.REJECTED
        metric_name = "Weighted TPS" if weighted_tps_gain is not None else "Agent-Trace goodput"
        reasons.append(
            f"{metric_name} gain {primary_gain:+.2f}% < {pol.min_weighted_tps_gain_pct:.1f}%."
        )

    return ComparisonVerdict(
        status=status,
        weighted_tps_gain_pct=weighted_tps_gain,
        agent_trace_goodput_gain_pct=agent_goodput_gain,
        gates_passed=candidate.gates.passed,
        reasons=reasons,
        cold_jit_warnings=list(candidate.cold_jit_findings),
        telemetry_anomalies=all_anomalies,
        deltas=deltas,
    )


def save_receipt(
    receipt: ReceiptV1,
    path: Path,
    *,
    ledger_path: Path | None = None,
) -> ReceiptV1:
    """Sanitize and persist a ReceiptV1 JSON file and optionally append to JSONL ledger."""
    clean = sanitize_receipt(receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(clean.model_dump_json() + "\n")
    return clean


def load_receipt(path: Path) -> ReceiptV1:
    return ReceiptV1.model_validate_json(path.read_text(encoding="utf-8"))


def render_markdown_report(
    candidate: ReceiptV1,
    verdict: ComparisonVerdict,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
) -> str:
    """Render a sanitized PR-ready Markdown comparison table and verdict summary."""
    fp = candidate.fingerprint
    lines: list[str] = [
        f"### Evalith Verdict: **{verdict.status.value}**",
        "",
        f"- **Candidate**: `{fp.engine} {fp.version}` | `{fp.model}` | `{fp.hardware}` (`TP={fp.tp_size}`)",
        f"- **Suite**: `{candidate.suite_id}` | **Run ID**: `{candidate.run_id}`",
        f"- **Gates**: {'PASS' if candidate.gates.passed else 'FAIL'} "
        f"({sum(1 for c in candidate.gates.cases if c.passed)}/{len(candidate.gates.cases)})",
    ]
    if verdict.weighted_tps_gain_pct is not None:
        lines.append(f"- **Weighted TPS Gain vs Incumbent**: `{verdict.weighted_tps_gain_pct:+.2f}%`")
    if verdict.agent_trace_goodput_gain_pct is not None:
        lines.append(
            f"- **Agent-Trace Strict-SLO Goodput Gain vs Incumbent**: "
            f"`{verdict.agent_trace_goodput_gain_pct:+.2f}%`"
        )
    for r in verdict.reasons:
        lines.append(f"- **Note**: {r}")

    if verdict.telemetry_anomalies:
        lines.append("")
        lines.append("#### Telemetry Anomalies")
        for a in verdict.telemetry_anomalies:
            lines.append(f"- `{a.code}` (`{a.source}` / `{a.scenario_id}`): {a.message}")

    if verdict.cold_jit_warnings:
        lines.append("")
        lines.append("#### Cold-JIT Warnings")
        for w in verdict.cold_jit_warnings:
            lines.append(f"- `{w.scenario_id}`: {w.message}")

    if verdict.deltas:
        lines.append("")
        headers = ["Scenario", "Candidate (TTFT / TPOT / ITL p99 / TPS)"]
        if incumbent is not None:
            inc_label = f"{incumbent.fingerprint.engine} {incumbent.fingerprint.version}"
            headers.extend([f"Incumbent `{inc_label}`", "vs Incumbent (TPS)"])
        if competitor is not None:
            comp_label = f"{competitor.fingerprint.engine} {competitor.fingerprint.version}"
            headers.extend([f"Competitor `{comp_label}`", "vs Competitor (TPS)"])
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")

        for d in verdict.deltas:
            title_cell = f"{d.title} ⚠️" if d.telemetry_anomalous else d.title
            row = [
                title_cell,
                f"`{d.candidate_ttft_ms:.1f} / {d.candidate_tpot_ms:.2f} / "
                f"{d.candidate_itl_p99_ms:.1f} / {d.candidate_tps:.1f}`",
            ]
            if incumbent is not None:
                if d.incumbent_tps is not None:
                    inc_itl = d.incumbent_itl_p99_ms or 0.0
                    row.append(
                        f"`{d.incumbent_ttft_ms:.1f} / {d.incumbent_tpot_ms:.2f} / "
                        f"{inc_itl:.1f} / {d.incumbent_tps:.1f}`"
                    )
                    pct = f"**`{d.vs_incumbent_tps_pct:+.1f}%`**" if d.vs_incumbent_tps_pct is not None else "—"
                    row.append(pct)
                else:
                    row.extend(["—", "—"])
            if competitor is not None:
                if d.competitor_tps is not None:
                    comp_itl = d.competitor_itl_p99_ms or 0.0
                    row.append(
                        f"`{d.competitor_ttft_ms:.1f} / {d.competitor_tpot_ms:.2f} / "
                        f"{comp_itl:.1f} / {d.competitor_tps:.1f}`"
                    )
                    pct = f"**`{d.vs_competitor_tps_pct:+.1f}%`**" if d.vs_competitor_tps_pct is not None else "—"
                    row.append(pct)
                else:
                    row.extend(["—", "—"])
            lines.append("| " + " | ".join(row) + " |")

    if candidate.agent_trace is not None:
        at = candidate.agent_trace
        lines.append("")
        lines.append("#### Agent-Trace Strict SLO Goodput")
        lines.append(
            "| SLO (TTFT / TPOT) | Goodput Ratio | Goodput TPS | Goodput TPS/GPU | "
            "TTFT p50/p95/p99 (ms) | TPOT p50/p95 (ms) | Lost KV Reuse | Compactions / Forks |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        lines.append(
            f"| `<= {at.ttft_slo_ms:.0f}ms / <= {at.tpot_slo_ms:.1f}ms` "
            f"| `{at.strict_slo_goodput_ratio * 100:.1f}%` (`{at.slo_compliant_turns}/{at.total_turns}`) "
            f"| `{at.goodput_output_tps:.1f}` "
            f"| `{at.goodput_tps_per_gpu:.2f}` "
            f"| `{at.ttft_p50_ms:.1f} / {at.ttft_p95_ms:.1f} / {at.ttft_p99_ms:.1f}` "
            f"| `{at.tpot_p50_ms:.2f} / {at.tpot_p95_ms:.2f}` "
            f"| `{at.lost_kv_reuse_ratio * 100:.1f}%` "
            f"| `{at.compaction_events} / {at.fork_events}` |"
        )

    return sanitize_text("\n".join(lines) + "\n")
