"""Admission verdict engine, telemetry sanity checks, receipt ledger, and PR Markdown renderer."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from evalith.privacy import sanitize_receipt, sanitize_text
from evalith.schema import (
    BaselineDriftAssessment,
    ComparisonVerdict,
    GoodputSummary,
    ReceiptV1,
    RegressionPolicy,
    ScenarioDelta,
    ScenarioMetrics,
    ScenarioSpec,
    SloSpec,
    SuiteSpec,
    TelemetryAnomaly,
    VerdictStatus,
    validate_goodput_summary,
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


_SLO_THRESHOLD_FIELDS: tuple[str, ...] = (
    "ttft_ms",
    "tpot_ms",
    "e2el_ms",
    "sse_gap_p99_ms",
    "sse_gap_max_ms",
)


def _effective_slo_spec(
    scenario: ScenarioMetrics | None,
    receipt: ReceiptV1,
) -> SloSpec | None:
    raw = (
        scenario.goodput.slo_spec
        if (scenario is not None and scenario.goodput is not None and scenario.goodput.slo_spec is not None)
        else (receipt.goodput.slo_spec if receipt.goodput is not None else None)
    )
    if raw is None or not raw.is_configured():
        return None
    return raw


def check_slo_contract_comparability(
    cand_scenario: ScenarioMetrics | None,
    inc_scenario: ScenarioMetrics | None,
    cand_receipt: ReceiptV1,
    inc_receipt: ReceiptV1,
) -> list[str]:
    """Verify candidate & incumbent share an identical SLO, workload, and receipt contract.

    Returns a list of mismatch descriptions (empty means comparable). Checks:
    - Receipt ``schema_version`` and ``suite_id`` contract.
    - Effective ``SloSpec`` enabled metric set and exact thresholds (``ttft_ms``, ``tpot_ms``,
      ``e2el_ms``, ``sse_gap_p99_ms``, ``sse_gap_max_ms``).
    - Scenario workload geometry (``scenario_id``, ``scenario_name``, ``prompt_tokens``,
      ``output_tokens``, ``concurrency``, ``prefix_hit_ratio``) when populated on both sides.
    - Agent-trace SLO thresholds when comparing agent-trace receipts.
    """
    mismatches: list[str] = []

    if cand_receipt.schema_version != inc_receipt.schema_version:
        mismatches.append(
            f"schema_version mismatch: candidate={cand_receipt.schema_version!r} "
            f"!= incumbent={inc_receipt.schema_version!r}"
        )

    if cand_receipt.suite_id != inc_receipt.suite_id:
        mismatches.append(
            f"suite_id mismatch: candidate={cand_receipt.suite_id!r} "
            f"!= incumbent={inc_receipt.suite_id!r}"
        )

    if (
        cand_receipt.suite_digest is not None
        and inc_receipt.suite_digest is not None
        and cand_receipt.suite_digest != inc_receipt.suite_digest
    ):
        mismatches.append(
            f"suite_digest mismatch: candidate={cand_receipt.suite_digest!r} "
            f"!= incumbent={inc_receipt.suite_digest!r}"
        )

    if (
        cand_receipt.protocol_version is not None
        and inc_receipt.protocol_version is not None
        and cand_receipt.protocol_version != inc_receipt.protocol_version
    ):
        mismatches.append(
            f"protocol_version mismatch: candidate={cand_receipt.protocol_version!r} "
            f"!= incumbent={inc_receipt.protocol_version!r}"
        )

    cand_slo = _effective_slo_spec(cand_scenario, cand_receipt)
    inc_slo = _effective_slo_spec(inc_scenario, inc_receipt)
    if (cand_slo is None) != (inc_slo is None):
        mismatches.append(
            f"effective SloSpec presence mismatch: candidate={cand_slo.model_dump(exclude_none=True) if cand_slo else None} "
            f"!= incumbent={inc_slo.model_dump(exclude_none=True) if inc_slo else None}"
        )
    elif cand_slo is not None and inc_slo is not None:
        cand_enabled = {
            f: getattr(cand_slo, f)
            for f in _SLO_THRESHOLD_FIELDS
            if getattr(cand_slo, f) is not None
        }
        inc_enabled = {
            f: getattr(inc_slo, f)
            for f in _SLO_THRESHOLD_FIELDS
            if getattr(inc_slo, f) is not None
        }
        if set(cand_enabled.keys()) != set(inc_enabled.keys()):
            mismatches.append(
                f"enabled SLO metrics differ: candidate={sorted(cand_enabled.keys())} "
                f"!= incumbent={sorted(inc_enabled.keys())}"
            )
        for field_name in sorted(set(cand_enabled.keys()) & set(inc_enabled.keys())):
            c_val = float(cand_enabled[field_name])
            i_val = float(inc_enabled[field_name])
            if not math.isclose(c_val, i_val, rel_tol=1e-9, abs_tol=1e-9):
                mismatches.append(
                    f"SLO threshold {field_name} mismatch: candidate={c_val} != incumbent={i_val}"
                )

    if cand_scenario is not None and inc_scenario is not None:
        if cand_scenario.scenario_id != inc_scenario.scenario_id:
            mismatches.append(
                f"scenario_id mismatch: candidate={cand_scenario.scenario_id!r} "
                f"!= incumbent={inc_scenario.scenario_id!r}"
            )
        for geom_field in ("scenario_name", "prompt_tokens", "output_tokens", "concurrency"):
            c_val = getattr(cand_scenario, geom_field, None)
            i_val = getattr(inc_scenario, geom_field, None)
            if c_val is not None and i_val is not None and c_val != i_val:
                mismatches.append(
                    f"workload {geom_field} mismatch: candidate={c_val!r} != incumbent={i_val!r}"
                )
        c_phr = cand_scenario.prefix_hit_ratio
        i_phr = inc_scenario.prefix_hit_ratio
        if (
            c_phr is not None
            and i_phr is not None
            and not math.isclose(c_phr, i_phr, rel_tol=1e-6, abs_tol=1e-6)
        ):
            mismatches.append(
                f"workload prefix_hit_ratio mismatch: candidate={c_phr} != incumbent={i_phr}"
            )
        c_w = cand_scenario.weight
        i_w = inc_scenario.weight
        if (
            c_w is not None
            and i_w is not None
            and not math.isclose(c_w, i_w, rel_tol=1e-6, abs_tol=1e-6)
        ):
            mismatches.append(
                f"workload weight mismatch: candidate={c_w} != incumbent={i_w}"
            )

    if (
        cand_scenario is None
        and inc_scenario is None
        and cand_receipt.agent_trace is not None
        and inc_receipt.agent_trace is not None
    ):
        c_at = cand_receipt.agent_trace
        i_at = inc_receipt.agent_trace
        for at_field in ("ttft_slo_ms", "tpot_slo_ms", "min_median_user_tps"):
            cv = float(getattr(c_at, at_field))
            iv = float(getattr(i_at, at_field))
            if not math.isclose(cv, iv, rel_tol=1e-9, abs_tol=1e-9):
                mismatches.append(
                    f"agent_trace {at_field} mismatch: candidate={cv} != incumbent={iv}"
                )

    return mismatches


def _find_duplicate_scenario_ids(
    scenarios: Sequence[ScenarioMetrics | ScenarioSpec],
) -> list[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for sc in scenarios:
        if sc.scenario_id in seen:
            dups.add(sc.scenario_id)
        seen.add(sc.scenario_id)
    return sorted(dups)


def _check_goodput_validity(
    gp: GoodputSummary,
    label: str,
    reasons: list[str],
    warnings: list[str],
) -> bool:
    """Validate GoodputSummary counts and non-zero sample size; returns True if invalid."""
    invalid = False
    issues = validate_goodput_summary(gp)
    if issues:
        msg = f"CONTRADICTORY_GOODPUT_COUNTS ({label}): {'; '.join(issues)}"
        reasons.append(msg)
        warnings.append(msg)
        invalid = True
    if gp.total_requests == 0:
        msg = f"INSUFFICIENT_GOODPUT_SAMPLES ({label}): total_requests=0; cannot certify Goodput."
        reasons.append(msg)
        warnings.append(msg)
        invalid = True
    return invalid


def _check_scenario_goodput_consistency(
    sc: ScenarioMetrics,
    label: str,
    reasons: list[str],
    warnings: list[str],
    anomalies: list[TelemetryAnomaly],
) -> bool:
    """Cross-check ScenarioMetrics wall_s and request counts against its GoodputSummary."""
    gp = sc.goodput
    if gp is None:
        return False
    invalid = False

    if sc.num_requests < 0 or sc.completed_requests < 0 or sc.completed_requests > sc.num_requests:
        msg = (
            f"GOODPUT_SCENARIO_COUNT_MISMATCH ({label}): invalid scenario counts "
            f"completed_requests={sc.completed_requests}, num_requests={sc.num_requests}."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id=sc.scenario_id,
                code="GOODPUT_SCENARIO_COUNT_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True

    if (sc.num_requests > 0 or gp.total_requests > 0) and gp.total_requests != sc.num_requests:
        msg = (
            f"GOODPUT_SCENARIO_COUNT_MISMATCH ({label}): "
            f"goodput.total_requests={gp.total_requests} != scenario.num_requests={sc.num_requests}."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id=sc.scenario_id,
                code="GOODPUT_SCENARIO_COUNT_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True

    if gp.slo_passing_requests > sc.completed_requests:
        msg = (
            f"GOODPUT_SCENARIO_COUNT_MISMATCH ({label}): "
            f"goodput.slo_passing_requests={gp.slo_passing_requests} > "
            f"scenario.completed_requests={sc.completed_requests}."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id=sc.scenario_id,
                code="GOODPUT_SCENARIO_COUNT_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True

    if not math.isfinite(sc.wall_s) or sc.wall_s <= 0.0:
        msg = (
            f"GOODPUT_WALL_TIME_MISMATCH ({label}): scenario wall_s={sc.wall_s!r} "
            "must be finite and > 0 when Goodput is evaluated."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id=sc.scenario_id,
                code="GOODPUT_WALL_TIME_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True
    else:
        expected_qps = gp.slo_passing_requests / float(sc.wall_s)
        tol = max(1e-3, 0.01 * expected_qps)
        if abs(gp.goodput_qps - expected_qps) > tol:
            msg = (
                f"GOODPUT_WALL_TIME_MISMATCH ({label}): goodput_qps={gp.goodput_qps:.4f} "
                f"inconsistent with slo_passing_requests/wall_s="
                f"{gp.slo_passing_requests}/{sc.wall_s:.4f}={expected_qps:.4f} "
                f"(tol={tol:.4f})."
            )
            reasons.append(msg)
            warnings.append(msg)
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="GOODPUT_WALL_TIME_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )
            invalid = True

    return invalid


def _check_receipt_goodput_aggregate(
    receipt: ReceiptV1,
    label: str,
    reasons: list[str],
    warnings: list[str],
    anomalies: list[TelemetryAnomaly],
) -> bool:
    """Cross-check receipt.goodput aggregate against per-scenario GoodputSummary sums."""
    if receipt.goodput is None or not receipt.scenarios:
        return False
    with_gp = [sc for sc in receipt.scenarios if sc.goodput is not None]
    if not with_gp:
        return False
    invalid = False
    sum_total = sum(sc.goodput.total_requests for sc in with_gp if sc.goodput is not None)
    sum_passing = sum(sc.goodput.slo_passing_requests for sc in with_gp if sc.goodput is not None)
    sum_wall = sum(sc.wall_s for sc in with_gp)

    if receipt.goodput.total_requests != sum_total:
        msg = (
            f"GOODPUT_RECEIPT_AGGREGATE_MISMATCH ({label}): "
            f"receipt.goodput.total_requests={receipt.goodput.total_requests} != "
            f"sum(scenario.goodput.total_requests)={sum_total}."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id="receipt",
                code="GOODPUT_RECEIPT_AGGREGATE_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True

    if receipt.goodput.slo_passing_requests != sum_passing:
        msg = (
            f"GOODPUT_RECEIPT_AGGREGATE_MISMATCH ({label}): "
            f"receipt.goodput.slo_passing_requests={receipt.goodput.slo_passing_requests} != "
            f"sum(scenario.goodput.slo_passing_requests)={sum_passing}."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id="receipt",
                code="GOODPUT_RECEIPT_AGGREGATE_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True

    if not math.isfinite(sum_wall) or sum_wall <= 0.0:
        msg = (
            f"GOODPUT_RECEIPT_AGGREGATE_MISMATCH ({label}): "
            f"sum(scenario.wall_s)={sum_wall!r} must be finite and > 0."
        )
        reasons.append(msg)
        warnings.append(msg)
        anomalies.append(
            TelemetryAnomaly(
                scenario_id="receipt",
                code="GOODPUT_RECEIPT_AGGREGATE_MISMATCH",
                source="comparison",
                message=msg,
            )
        )
        invalid = True
    else:
        expected_agg_qps = sum_passing / float(sum_wall)
        tol = max(1e-3, 0.01 * expected_agg_qps)
        if abs(receipt.goodput.goodput_qps - expected_agg_qps) > tol:
            msg = (
                f"GOODPUT_RECEIPT_AGGREGATE_MISMATCH ({label}): "
                f"receipt.goodput.goodput_qps={receipt.goodput.goodput_qps:.4f} inconsistent with "
                f"sum(slo_passing_requests)/sum(wall_s)={sum_passing}/{sum_wall:.4f}="
                f"{expected_agg_qps:.4f} (tol={tol:.4f})."
            )
            reasons.append(msg)
            warnings.append(msg)
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id="receipt",
                    code="GOODPUT_RECEIPT_AGGREGATE_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )
            invalid = True

    return invalid


def evaluate_verdict(
    candidate: ReceiptV1,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
    policy: RegressionPolicy | None = None,
    scenario_weights: dict[str, float] | None = None,
    trusted_suite: SuiteSpec | None = None,
) -> ComparisonVerdict:
    """Compare candidate against incumbent & optional competitor under deterministic rules."""
    pol = policy or RegressionPolicy()
    weights = scenario_weights or {}
    inc_map = incumbent.scenario_map() if incumbent is not None else {}
    comp_map = competitor.scenario_map() if competitor is not None else {}
    trusted_map: dict[str, ScenarioSpec] = (
        {s.scenario_id: s for s in trusted_suite.scenarios} if trusted_suite is not None else {}
    )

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
    warnings: list[str] = []
    deltas: list[ScenarioDelta] = []
    any_regression = False

    # Cross-run render_fingerprint (rf1) identity and completeness check.
    cand_rf = (candidate.render_fingerprint or candidate.fingerprint.render_fingerprint or "").strip() or None
    inc_rf = (
        (incumbent.render_fingerprint or incumbent.fingerprint.render_fingerprint or "").strip() or None
        if incumbent is not None
        else None
    )
    comp_rf = (
        (competitor.render_fingerprint or competitor.fingerprint.render_fingerprint or "").strip() or None
        if competitor is not None
        else None
    )
    rf_mismatch = False
    if incumbent is not None:
        if cand_rf is not None and inc_rf is not None and cand_rf != inc_rf:
            rf_mismatch = True
            rf_msg = (
                f"RENDER_FINGERPRINT_MISMATCH: candidate={cand_rf!r} != incumbent={inc_rf!r}; "
                "runs used incompatible chat/tokenizer/render configurations."
            )
            warnings.append(rf_msg)
            if pol.fail_on_render_fingerprint_mismatch:
                any_regression = True
                reasons.append(rf_msg)
        elif (cand_rf is None) != (inc_rf is None):
            rf_inc_msg = (
                f"RENDER_FINGERPRINT_INCOMPLETE: candidate={cand_rf!r} vs incumbent={inc_rf!r}; "
                "one side is missing render_fingerprint."
            )
            warnings.append(rf_inc_msg)
            if (
                (pol.fail_on_render_fingerprint_mismatch and not pol.allow_legacy_missing_rf1)
                or pol.require_render_fingerprint
                or pol.strict_evidence
            ):
                any_regression = True
                reasons.append(rf_inc_msg)
        elif cand_rf is None and inc_rf is None and (
            pol.require_render_fingerprint or pol.strict_evidence
        ):
            rf_req_msg = (
                "RENDER_FINGERPRINT_INCOMPLETE: render_fingerprint is missing on both "
                "candidate and incumbent under strict/required render_fingerprint policy."
            )
            warnings.append(rf_req_msg)
            any_regression = True
            reasons.append(rf_req_msg)
    elif cand_rf is None and (pol.require_render_fingerprint or pol.strict_evidence):
        rf_req_msg = (
            "RENDER_FINGERPRINT_INCOMPLETE: candidate render_fingerprint is missing under "
            "strict/required render_fingerprint policy."
        )
        warnings.append(rf_req_msg)
        any_regression = True
        reasons.append(rf_req_msg)

    if cand_rf is not None and comp_rf is not None and cand_rf != comp_rf:
        warnings.append(
            f"RENDER_FINGERPRINT_MISMATCH (competitor): candidate={cand_rf!r} != competitor={comp_rf!r}."
        )

    # Gate pass enforcement (covers accuracy/APC gates + wired runtime gates such as
    # zero_runtime_recompilations, kv_checksum_parity, and health_generate_probe).
    failed_case_objs = [c for c in candidate.gates.cases if not c.passed]
    gates_effectively_passed = candidate.gates.passed and not failed_case_objs
    if failed_case_objs:
        any_regression = True
        detail = ", ".join(
            f"{c.case_id} ({c.reason})" if c.reason else c.case_id for c in failed_case_objs
        )
        reasons.append(f"Gate failed: {detail}")
    elif pol.require_gates_pass and not candidate.gates.passed:
        reasons.append(
            f"Correctness/APC gate failed: {', '.join(candidate.gates.failed_case_ids)}"
        )

    if pol.reject_telemetry_anomalies and cand_anomalies:
        any_regression = True
        codes = ", ".join(f"{a.scenario_id}:{a.code}" for a in cand_anomalies)
        reasons.append(f"Candidate telemetry anomaly detected ({codes})")

    # Suite & protocol identity enforcement (R16).
    if incumbent is not None:
        if candidate.suite_id != incumbent.suite_id:
            any_regression = True
            msg = (
                f"SUITE_IDENTITY_MISMATCH: candidate suite_id={candidate.suite_id!r} "
                f"!= incumbent suite_id={incumbent.suite_id!r}."
            )
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )
        if candidate.schema_version != incumbent.schema_version:
            any_regression = True
            msg = (
                f"SUITE_IDENTITY_MISMATCH: candidate schema_version={candidate.schema_version!r} "
                f"!= incumbent schema_version={incumbent.schema_version!r}."
            )
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )
        if candidate.suite_digest is not None and incumbent.suite_digest is not None:
            if candidate.suite_digest != incumbent.suite_digest:
                any_regression = True
                msg = (
                    f"SUITE_IDENTITY_MISMATCH: candidate suite_digest={candidate.suite_digest!r} "
                    f"!= incumbent suite_digest={incumbent.suite_digest!r}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="SUITE_IDENTITY_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )
        elif (candidate.suite_digest is None) != (incumbent.suite_digest is None):
            msg = (
                f"INSUFFICIENT_SUITE_EVIDENCE: one-sided suite_digest "
                f"(candidate={candidate.suite_digest!r}, incumbent={incumbent.suite_digest!r})."
            )
            warnings.append(msg)
            if pol.strict_evidence:
                any_regression = True
                reasons.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="INSUFFICIENT_SUITE_EVIDENCE",
                        source="comparison",
                        message=msg,
                    )
                )
        if candidate.protocol_version is not None and incumbent.protocol_version is not None:
            if candidate.protocol_version != incumbent.protocol_version:
                any_regression = True
                msg = (
                    f"SUITE_IDENTITY_MISMATCH: candidate protocol_version="
                    f"{candidate.protocol_version!r} != incumbent protocol_version="
                    f"{incumbent.protocol_version!r}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="SUITE_IDENTITY_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )
        elif (candidate.protocol_version is None) != (incumbent.protocol_version is None):
            msg = (
                f"INSUFFICIENT_SUITE_EVIDENCE: one-sided protocol_version "
                f"(candidate={candidate.protocol_version!r}, incumbent={incumbent.protocol_version!r})."
            )
            warnings.append(msg)
            if pol.strict_evidence:
                any_regression = True
                reasons.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="INSUFFICIENT_SUITE_EVIDENCE",
                        source="comparison",
                        message=msg,
                    )
                )

    if trusted_suite is not None:
        trusted_digest = trusted_suite.compute_digest()
        for rec_label, rec_obj in (
            ("candidate", candidate),
            *( [("incumbent", incumbent)] if incumbent is not None else [] ),
        ):
            if rec_obj.suite_id != trusted_suite.suite_id:
                any_regression = True
                msg = (
                    f"SUITE_IDENTITY_MISMATCH ({rec_label}): suite_id={rec_obj.suite_id!r} "
                    f"!= trusted_suite.suite_id={trusted_suite.suite_id!r}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="SUITE_IDENTITY_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )
            if rec_obj.suite_digest is not None and rec_obj.suite_digest != trusted_digest:
                any_regression = True
                msg = (
                    f"SUITE_IDENTITY_MISMATCH ({rec_label}): suite_digest={rec_obj.suite_digest!r} "
                    f"!= trusted_suite digest={trusted_digest!r}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="SUITE_IDENTITY_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )
            if (
                trusted_suite.protocol_version is not None
                and rec_obj.protocol_version is not None
                and rec_obj.protocol_version != trusted_suite.protocol_version
            ):
                any_regression = True
                msg = (
                    f"SUITE_IDENTITY_MISMATCH ({rec_label}): protocol_version="
                    f"{rec_obj.protocol_version!r} != trusted_suite.protocol_version="
                    f"{trusted_suite.protocol_version!r}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id="receipt",
                        code="SUITE_IDENTITY_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )

    # Scenario set integrity: duplicates, missing scenarios, and undeclared extras (R15).
    cand_dups = _find_duplicate_scenario_ids(candidate.scenarios)
    if cand_dups:
        any_regression = True
        msg = f"DUPLICATE_SCENARIO (candidate): duplicate scenario_id(s): {', '.join(cand_dups)}."
        reasons.append(msg)
        warnings.append(msg)
        for sid in cand_dups:
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sid,
                    code="DUPLICATE_SCENARIO",
                    source="candidate",
                    message=msg,
                )
            )
    if incumbent is not None:
        inc_dups = _find_duplicate_scenario_ids(incumbent.scenarios)
        if inc_dups:
            any_regression = True
            msg = f"DUPLICATE_SCENARIO (incumbent): duplicate scenario_id(s): {', '.join(inc_dups)}."
            reasons.append(msg)
            warnings.append(msg)
            for sid in inc_dups:
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sid,
                        code="DUPLICATE_SCENARIO",
                        source="incumbent",
                        message=msg,
                    )
                )
    if trusted_suite is not None:
        suite_dups = _find_duplicate_scenario_ids(trusted_suite.scenarios)
        if suite_dups:
            any_regression = True
            msg = f"DUPLICATE_SCENARIO (trusted_suite): duplicate scenario_id(s): {', '.join(suite_dups)}."
            reasons.append(msg)
            warnings.append(msg)
            for sid in suite_dups:
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sid,
                        code="DUPLICATE_SCENARIO",
                        source="comparison",
                        message=msg,
                    )
                )

    cand_sids = {sc.scenario_id for sc in candidate.scenarios}
    inc_sids = {sc.scenario_id for sc in incumbent.scenarios} if incumbent is not None else set()
    trusted_sids = set(trusted_map.keys())

    if incumbent is not None:
        missing_from_cand = sorted(inc_sids - cand_sids)
        for sid in missing_from_cand:
            any_regression = True
            msg = (
                f"MISSING_SCENARIO ({sid}): scenario present in incumbent is missing from "
                "candidate (receipt summary cannot mask dropped scenarios)."
            )
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sid,
                    code="MISSING_SCENARIO",
                    source="comparison",
                    message=msg,
                )
            )

    if trusted_suite is not None:
        missing_vs_suite = sorted(trusted_sids - cand_sids)
        for sid in missing_vs_suite:
            any_regression = True
            msg = (
                f"MISSING_SCENARIO ({sid}): scenario required by trusted_suite "
                f"{trusted_suite.suite_id!r} is missing from candidate."
            )
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sid,
                    code="MISSING_SCENARIO",
                    source="comparison",
                    message=msg,
                )
            )
        if incumbent is not None:
            inc_missing_vs_suite = sorted(trusted_sids - inc_sids)
            for sid in inc_missing_vs_suite:
                any_regression = True
                msg = (
                    f"MISSING_SCENARIO ({sid}): scenario required by trusted_suite "
                    f"{trusted_suite.suite_id!r} is missing from incumbent."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sid,
                        code="MISSING_SCENARIO",
                        source="comparison",
                        message=msg,
                    )
                )

    undeclared_sids: set[str] = set()
    if incumbent is not None:
        undeclared_sids.update(cand_sids - inc_sids)
    if trusted_suite is not None:
        undeclared_sids.update(cand_sids - trusted_sids)
    for sid in sorted(undeclared_sids):
        msg = (
            f"UNDECLARED_SCENARIO ({sid}): candidate includes scenario absent from "
            f"{'trusted_suite/incumbent' if trusted_suite is not None else 'incumbent'}."
        )
        warnings.append(msg)
        if pol.strict_evidence or trusted_suite is not None:
            any_regression = True
            reasons.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sid,
                    code="UNDECLARED_SCENARIO",
                    source="comparison",
                    message=msg,
                )
            )

    # Receipt-level SLO & workload contract comparability check.
    if incumbent is not None:
        receipt_contract_issues = check_slo_contract_comparability(
            None, None, candidate, incumbent
        )
        if receipt_contract_issues:
            any_regression = True
            msg = f"SLO_CONTRACT_MISMATCH (receipt): {'; '.join(receipt_contract_issues)}"
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id="receipt",
                    code="SLO_CONTRACT_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )

    # Validate receipt-level Goodput summaries and aggregate consistency whenever present (R17).
    if candidate.goodput is not None:
        if _check_goodput_validity(candidate.goodput, "candidate receipt", reasons, warnings):
            any_regression = True
        if _check_receipt_goodput_aggregate(
            candidate, "candidate receipt", reasons, warnings, all_anomalies
        ):
            any_regression = True
    if incumbent is not None and incumbent.goodput is not None:
        if _check_goodput_validity(incumbent.goodput, "incumbent receipt", reasons, warnings):
            any_regression = True
        if _check_receipt_goodput_aggregate(
            incumbent, "incumbent receipt", reasons, warnings, all_anomalies
        ):
            any_regression = True

    goodput_policy_required = (
        pol.min_slo_pass_rate is not None
        or pol.strict_evidence
        or (
            "max_goodput_regression_pct" in pol.model_fields_set
            and pol.max_goodput_regression_pct is not None
        )
    )
    any_goodput_present = (
        candidate.goodput is not None
        or any(sc.goodput is not None for sc in candidate.scenarios)
        or (
            incumbent is not None
            and (
                incumbent.goodput is not None
                or any(sc.goodput is not None for sc in incumbent.scenarios)
            )
        )
    )
    require_scenario_goodput = bool(candidate.scenarios) and (
        goodput_policy_required or any_goodput_present
    )

    if not candidate.scenarios and candidate.agent_trace is None and (
        goodput_policy_required or any_goodput_present
    ):
        if candidate.goodput is None:
            msg = "MISSING_GOODPUT_EVIDENCE (candidate receipt): required Goodput evidence is missing."
            reasons.append(msg)
            warnings.append(msg)
            any_regression = True
        if incumbent is not None and incumbent.goodput is None:
            msg = "MISSING_GOODPUT_EVIDENCE (incumbent receipt): required Goodput evidence is missing."
            reasons.append(msg)
            warnings.append(msg)
            any_regression = True

    weighted_gain_num = 0.0
    weighted_gain_den = 0.0
    weighted_gp_num = 0.0
    weighted_gp_den = 0.0

    _required_geom_fields = ("prompt_tokens", "output_tokens", "concurrency", "prefix_hit_ratio")

    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        comp = comp_map.get(sc.scenario_id)
        trusted_spec = trusted_map.get(sc.scenario_id)
        cand_bad = sc.scenario_id in cand_bad_sids
        inc_bad = sc.scenario_id in inc_bad_sids
        comp_bad = sc.scenario_id in comp_bad_sids

        # Per-scenario SLO & workload contract comparability check (R16).
        if inc is not None and incumbent is not None:
            sc_contract_issues = check_slo_contract_comparability(sc, inc, candidate, incumbent)
            if sc_contract_issues:
                any_regression = True
                sc_msg = (
                    f"SLO_CONTRACT_MISMATCH ({sc.scenario_id}): "
                    f"{'; '.join(sc_contract_issues)}"
                )
                reasons.append(sc_msg)
                warnings.append(sc_msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sc.scenario_id,
                        code="SLO_CONTRACT_MISMATCH",
                        source="comparison",
                        message=sc_msg,
                    )
                )

            if pol.strict_evidence:
                missing_geom = [
                    f
                    for f in _required_geom_fields
                    if getattr(sc, f, None) is None or getattr(inc, f, None) is None
                ]
                if missing_geom:
                    any_regression = True
                    msg = (
                        f"INSUFFICIENT_SUITE_EVIDENCE ({sc.scenario_id}): missing workload "
                        f"geometry field(s) in strict mode: {', '.join(missing_geom)}."
                    )
                    reasons.append(msg)
                    warnings.append(msg)
                    all_anomalies.append(
                        TelemetryAnomaly(
                            scenario_id=sc.scenario_id,
                            code="INSUFFICIENT_SUITE_EVIDENCE",
                            source="comparison",
                            message=msg,
                        )
                    )
        elif pol.strict_evidence:
            missing_geom = [f for f in _required_geom_fields if getattr(sc, f, None) is None]
            if missing_geom:
                any_regression = True
                msg = (
                    f"INSUFFICIENT_SUITE_EVIDENCE ({sc.scenario_id}): candidate missing workload "
                    f"geometry field(s) in strict mode: {', '.join(missing_geom)}."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sc.scenario_id,
                        code="INSUFFICIENT_SUITE_EVIDENCE",
                        source="comparison",
                        message=msg,
                    )
                )

        # Trusted-suite geometry & sample-count / weight checks (R15 & R16).
        if trusted_spec is not None:
            suite_geom_issues: list[str] = []
            if sc.prompt_tokens is not None and sc.prompt_tokens != trusted_spec.input_tokens:
                suite_geom_issues.append(
                    f"prompt_tokens={sc.prompt_tokens} != trusted_suite.input_tokens={trusted_spec.input_tokens}"
                )
            if sc.output_tokens is not None and sc.output_tokens != trusted_spec.output_tokens:
                suite_geom_issues.append(
                    f"output_tokens={sc.output_tokens} != trusted_suite.output_tokens={trusted_spec.output_tokens}"
                )
            if sc.concurrency is not None and sc.concurrency != trusted_spec.concurrency:
                suite_geom_issues.append(
                    f"concurrency={sc.concurrency} != trusted_suite.concurrency={trusted_spec.concurrency}"
                )
            if (
                sc.prefix_hit_ratio is not None
                and not math.isclose(
                    sc.prefix_hit_ratio, trusted_spec.prefix_hit_ratio, rel_tol=1e-6, abs_tol=1e-6
                )
            ):
                suite_geom_issues.append(
                    f"prefix_hit_ratio={sc.prefix_hit_ratio} != trusted_suite={trusted_spec.prefix_hit_ratio}"
                )
            if suite_geom_issues:
                any_regression = True
                msg = f"SLO_CONTRACT_MISMATCH ({sc.scenario_id}): {'; '.join(suite_geom_issues)}"
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sc.scenario_id,
                        code="SLO_CONTRACT_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )

        # Sample-count integrity (R15).
        if pol.strict_evidence or trusted_suite is not None:
            if inc is not None:
                if sc.num_requests < inc.num_requests:
                    any_regression = True
                    msg = (
                        f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                        f"candidate num_requests={sc.num_requests} < incumbent={inc.num_requests}."
                    )
                    reasons.append(msg)
                    warnings.append(msg)
                    all_anomalies.append(
                        TelemetryAnomaly(
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            source="comparison",
                            message=msg,
                        )
                    )
                if (
                    sc.goodput is not None
                    and inc.goodput is not None
                    and sc.goodput.total_requests < inc.goodput.total_requests
                ):
                    any_regression = True
                    msg = (
                        f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                        f"candidate goodput.total_requests={sc.goodput.total_requests} < "
                        f"incumbent={inc.goodput.total_requests}."
                    )
                    reasons.append(msg)
                    warnings.append(msg)
                    all_anomalies.append(
                        TelemetryAnomaly(
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            source="comparison",
                            message=msg,
                        )
                    )
            if trusted_spec is not None:
                expected_n = trusted_spec.num_requests or trusted_spec.concurrency
                if sc.num_requests < expected_n:
                    any_regression = True
                    msg = (
                        f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                        f"candidate num_requests={sc.num_requests} < trusted_suite={expected_n}."
                    )
                    reasons.append(msg)
                    warnings.append(msg)
                    all_anomalies.append(
                        TelemetryAnomaly(
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            source="comparison",
                            message=msg,
                        )
                    )
                if sc.goodput is not None and sc.goodput.total_requests < expected_n:
                    any_regression = True
                    msg = (
                        f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                        f"candidate goodput.total_requests={sc.goodput.total_requests} < "
                        f"trusted_suite={expected_n}."
                    )
                    reasons.append(msg)
                    warnings.append(msg)
                    all_anomalies.append(
                        TelemetryAnomaly(
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            source="comparison",
                            message=msg,
                        )
                    )

        # Scenario weight integrity (R15).
        weight_issues: list[str] = []
        if inc is not None:
            if (
                sc.weight is not None
                and inc.weight is not None
                and not math.isclose(sc.weight, inc.weight, rel_tol=1e-6, abs_tol=1e-6)
            ):
                weight_issues.append(f"candidate weight={sc.weight} != incumbent weight={inc.weight}")
            elif pol.strict_evidence and (sc.weight is None) != (inc.weight is None):
                weight_issues.append(
                    f"one-sided weight in strict mode (candidate={sc.weight!r}, incumbent={inc.weight!r})"
                )
        if trusted_spec is not None:
            if sc.weight is not None and not math.isclose(
                sc.weight, trusted_spec.weight, rel_tol=1e-6, abs_tol=1e-6
            ):
                weight_issues.append(
                    f"candidate weight={sc.weight} != trusted_suite weight={trusted_spec.weight}"
                )
            if (
                inc is not None
                and inc.weight is not None
                and not math.isclose(inc.weight, trusted_spec.weight, rel_tol=1e-6, abs_tol=1e-6)
            ):
                weight_issues.append(
                    f"incumbent weight={inc.weight} != trusted_suite weight={trusted_spec.weight}"
                )
            if sc.scenario_id in weights and not math.isclose(
                weights[sc.scenario_id], trusted_spec.weight, rel_tol=1e-6, abs_tol=1e-6
            ):
                weight_issues.append(
                    f"scenario_weights[{sc.scenario_id!r}]={weights[sc.scenario_id]} "
                    f"!= trusted_suite weight={trusted_spec.weight}"
                )
        if sc.scenario_id in weights:
            if sc.weight is not None and not math.isclose(
                weights[sc.scenario_id], sc.weight, rel_tol=1e-6, abs_tol=1e-6
            ):
                weight_issues.append(
                    f"scenario_weights[{sc.scenario_id!r}]={weights[sc.scenario_id]} "
                    f"!= candidate weight={sc.weight}"
                )
            if (
                inc is not None
                and inc.weight is not None
                and not math.isclose(
                    weights[sc.scenario_id], inc.weight, rel_tol=1e-6, abs_tol=1e-6
                )
            ):
                weight_issues.append(
                    f"scenario_weights[{sc.scenario_id!r}]={weights[sc.scenario_id]} "
                    f"!= incumbent weight={inc.weight}"
                )
        if weight_issues:
            any_regression = True
            msg = f"SCENARIO_WEIGHT_MISMATCH ({sc.scenario_id}): {'; '.join(weight_issues)}"
            reasons.append(msg)
            warnings.append(msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="SCENARIO_WEIGHT_MISMATCH",
                    source="comparison",
                    message=msg,
                )
            )

        # Per-scenario Goodput presence, arithmetic validity, & wall_s/count consistency (R17).
        if sc.goodput is not None:
            if _check_goodput_validity(
                sc.goodput, f"candidate {sc.scenario_id}", reasons, warnings
            ):
                any_regression = True
            if _check_scenario_goodput_consistency(
                sc, f"candidate {sc.scenario_id}", reasons, warnings, all_anomalies
            ):
                any_regression = True
        elif require_scenario_goodput:
            miss_msg = (
                f"MISSING_GOODPUT_EVIDENCE ({sc.scenario_id}): candidate scenario missing "
                "Goodput summary (receipt summary cannot mask missing scenario Goodput)."
            )
            reasons.append(miss_msg)
            warnings.append(miss_msg)
            any_regression = True

        if pol.strict_evidence and (not math.isfinite(sc.wall_s) or sc.wall_s <= 0.0):
            if sc.goodput is None:
                any_regression = True
                msg = (
                    f"GOODPUT_WALL_TIME_MISMATCH (candidate {sc.scenario_id}): "
                    f"wall_s={sc.wall_s!r} must be finite and > 0 in strict mode."
                )
                reasons.append(msg)
                warnings.append(msg)
                all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sc.scenario_id,
                        code="GOODPUT_WALL_TIME_MISMATCH",
                        source="comparison",
                        message=msg,
                    )
                )

        if inc is not None:
            if inc.goodput is not None:
                if _check_goodput_validity(
                    inc.goodput, f"incumbent {sc.scenario_id}", reasons, warnings
                ):
                    any_regression = True
                if _check_scenario_goodput_consistency(
                    inc, f"incumbent {sc.scenario_id}", reasons, warnings, all_anomalies
                ):
                    any_regression = True
            elif require_scenario_goodput:
                miss_msg = (
                    f"MISSING_GOODPUT_EVIDENCE ({sc.scenario_id}): incumbent scenario missing "
                    "Goodput summary."
                )
                reasons.append(miss_msg)
                warnings.append(miss_msg)
                any_regression = True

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
        inc_gp_pct = (
            _pct_change(sc.goodput.goodput_qps, inc.goodput.goodput_qps)
            if (sc.goodput is not None and inc is not None and inc.goodput is not None)
            else None
        )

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
        overlap_mismatch = False
        cand_active_c = (
            sc.effective_concurrency_active_mean
            if sc.effective_concurrency_active_mean is not None
            else sc.effective_concurrency_mean
        )
        inc_active_c = (
            (
                inc.effective_concurrency_active_mean
                if inc.effective_concurrency_active_mean is not None
                else inc.effective_concurrency_mean
            )
            if inc is not None
            else None
        )
        overlap_details: list[str] = []
        if (
            cand_active_c is not None
            and inc_active_c is not None
            and cand_active_c > 0.0
            and inc_active_c > 0.0
        ):
            c_ratio = max(cand_active_c, inc_active_c) / min(cand_active_c, inc_active_c)
            if c_ratio >= pol.max_concurrency_overlap_ratio:
                overlap_mismatch = True
                overlap_details.append(
                    f"active_mean candidate={cand_active_c:.2f} vs incumbent={inc_active_c:.2f} "
                    f"(ratio={c_ratio:.2f}x >= {pol.max_concurrency_overlap_ratio:.2f}x)"
                )
        if (
            inc is not None
            and sc.effective_concurrency_wall_mean is not None
            and inc.effective_concurrency_wall_mean is not None
            and sc.effective_concurrency_wall_mean > 0.0
            and inc.effective_concurrency_wall_mean > 0.0
        ):
            w_ratio = max(
                sc.effective_concurrency_wall_mean, inc.effective_concurrency_wall_mean
            ) / min(sc.effective_concurrency_wall_mean, inc.effective_concurrency_wall_mean)
            if w_ratio >= pol.max_concurrency_overlap_ratio:
                overlap_mismatch = True
                overlap_details.append(
                    f"wall_mean candidate={sc.effective_concurrency_wall_mean:.2f} vs "
                    f"incumbent={inc.effective_concurrency_wall_mean:.2f} "
                    f"(ratio={w_ratio:.2f}x >= {pol.max_concurrency_overlap_ratio:.2f}x)"
                )
        if overlap_mismatch:
            ov_msg = (
                f"CONCURRENCY_OVERLAP_MISMATCH ({sc.scenario_id}): "
                f"{'; '.join(overlap_details)}; TPOT comparison may not be apples-to-apples."
            )
            warnings.append(ov_msg)
            all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="CONCURRENCY_OVERLAP_MISMATCH",
                    source="comparison",
                    message=ov_msg,
                )
            )
            if pol.reject_concurrency_overlap_mismatch:
                reg_reasons.append(
                    f"CONCURRENCY_OVERLAP_MISMATCH ({'; '.join(overlap_details)})"
                )

        if sc.completion_rate < pol.min_completion_rate:
            reg_reasons.append(
                f"completion_rate={sc.completion_rate:.3f} < {pol.min_completion_rate:.3f}"
            )
        if (
            sc.goodput is not None
            and pol.min_slo_pass_rate is not None
            and sc.goodput.slo_pass_rate < pol.min_slo_pass_rate
        ):
            reg_reasons.append(
                f"SLO pass rate={sc.goodput.slo_pass_rate:.3f} < {pol.min_slo_pass_rate:.3f}"
            )
        if inc_tps_pct is not None and inc_tps_pct < -pol.max_tps_regression_pct:
            reg_reasons.append(
                f"TPS regressed {inc_tps_pct:+.2f}% (limit -{pol.max_tps_regression_pct:.1f}%)"
            )
        if (
            inc_gp_pct is not None
            and pol.max_goodput_regression_pct is not None
            and inc_gp_pct < -pol.max_goodput_regression_pct
        ):
            assert sc.goodput is not None and inc is not None and inc.goodput is not None
            reg_reasons.append(
                f"Goodput QPS regressed {inc_gp_pct:+.2f}% "
                f"({inc.goodput.goodput_qps:.3f} -> {sc.goodput.goodput_qps:.3f} qps, "
                f"limit -{pol.max_goodput_regression_pct:.1f}%)"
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

        default_w = (
            trusted_spec.weight
            if trusted_spec is not None
            else (sc.weight if sc.weight is not None else 1.0)
        )
        w = weights.get(sc.scenario_id, default_w)
        if inc_tps_pct is not None:
            weighted_gain_num += w * inc_tps_pct
            weighted_gain_den += w
        if inc_gp_pct is not None:
            weighted_gp_num += w * inc_gp_pct
            weighted_gp_den += w

        deltas.append(
            ScenarioDelta(
                scenario_id=sc.scenario_id,
                title=sc.title,
                candidate_ttft_ms=sc.ttft_mean_ms,
                candidate_tpot_ms=sc.tpot_mean_ms,
                candidate_itl_p99_ms=sc.itl_p99_ms,
                candidate_sse_gap_p99_ms=sc.sse_gap_p99_ms,
                candidate_sse_gap_max_ms=sc.sse_gap_max_ms,
                candidate_tps=sc.output_tps,
                candidate_goodput_qps=sc.goodput.goodput_qps if sc.goodput else None,
                candidate_slo_pass_rate=sc.goodput.slo_pass_rate if sc.goodput else None,
                candidate_effective_concurrency_mean=cand_active_c,
                candidate_effective_concurrency_active_mean=cand_active_c,
                candidate_effective_concurrency_wall_mean=sc.effective_concurrency_wall_mean,
                candidate_stream_active_ratio=sc.stream_active_ratio,
                incumbent_ttft_ms=inc.ttft_mean_ms if inc else None,
                incumbent_tpot_ms=inc.tpot_mean_ms if inc else None,
                incumbent_itl_p99_ms=inc.itl_p99_ms if inc else None,
                incumbent_sse_gap_p99_ms=inc.sse_gap_p99_ms if inc else None,
                incumbent_sse_gap_max_ms=inc.sse_gap_max_ms if inc else None,
                incumbent_tps=inc.output_tps if inc else None,
                incumbent_goodput_qps=inc.goodput.goodput_qps if (inc and inc.goodput) else None,
                incumbent_slo_pass_rate=inc.goodput.slo_pass_rate if (inc and inc.goodput) else None,
                incumbent_effective_concurrency_mean=inc_active_c,
                incumbent_effective_concurrency_active_mean=inc_active_c,
                incumbent_effective_concurrency_wall_mean=(
                    inc.effective_concurrency_wall_mean if inc else None
                ),
                incumbent_stream_active_ratio=inc.stream_active_ratio if inc else None,
                vs_incumbent_ttft_pct=inc_ttft_pct,
                vs_incumbent_tpot_pct=inc_tpot_pct,
                vs_incumbent_itl_p99_pct=inc_itl_pct,
                vs_incumbent_tps_pct=inc_tps_pct,
                vs_incumbent_goodput_qps_pct=inc_gp_pct,
                competitor_ttft_ms=comp.ttft_mean_ms if comp else None,
                competitor_tpot_ms=comp.tpot_mean_ms if comp else None,
                competitor_itl_p99_ms=comp.itl_p99_ms if comp else None,
                competitor_tps=comp.output_tps if comp else None,
                vs_competitor_ttft_pct=comp_ttft_pct,
                vs_competitor_tpot_pct=comp_tpot_pct,
                vs_competitor_itl_p99_pct=comp_itl_pct,
                vs_competitor_tps_pct=comp_tps_pct,
                concurrency_overlap_mismatch=overlap_mismatch,
                telemetry_anomalous=(cand_bad or inc_bad or comp_bad),
                regressed=bool(reg_reasons),
                regression_reasons=reg_reasons,
            )
        )

    weighted_tps_gain = (
        round(weighted_gain_num / weighted_gain_den, 2) if weighted_gain_den > 0.0 else None
    )
    weighted_goodput_gain = (
        round(weighted_gp_num / weighted_gp_den, 2) if weighted_gp_den > 0.0 else None
    )

    # Receipt-level Goodput fallback ONLY when there are no scenarios (never masks missing scenario Goodput).
    if weighted_goodput_gain is None and not candidate.scenarios and candidate.goodput is not None:
        if (
            pol.min_slo_pass_rate is not None
            and candidate.goodput.slo_pass_rate < pol.min_slo_pass_rate
        ):
            any_regression = True
            reasons.append(
                f"receipt goodput: SLO pass rate={candidate.goodput.slo_pass_rate:.3f} "
                f"< {pol.min_slo_pass_rate:.3f}"
            )
        if incumbent is not None and incumbent.goodput is not None:
            weighted_goodput_gain = _pct_change(
                candidate.goodput.goodput_qps, incumbent.goodput.goodput_qps
            )
            if (
                weighted_goodput_gain is not None
                and pol.max_goodput_regression_pct is not None
                and weighted_goodput_gain < -pol.max_goodput_regression_pct
            ):
                any_regression = True
                reasons.append(
                    f"receipt goodput: Goodput QPS regressed {weighted_goodput_gain:+.2f}% "
                    f"({incumbent.goodput.goodput_qps:.3f} -> {candidate.goodput.goodput_qps:.3f} qps, "
                    f"limit -{pol.max_goodput_regression_pct:.1f}%)"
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
                and pol.max_goodput_regression_pct is not None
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

    if (pol.require_gates_pass and not gates_effectively_passed) or any_regression:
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
            status = VerdictStatus.ACCEPTED if gates_effectively_passed else VerdictStatus.REJECTED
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
        weighted_goodput_gain_pct=weighted_goodput_gain,
        agent_trace_goodput_gain_pct=agent_goodput_gain,
        gates_passed=gates_effectively_passed,
        render_fingerprint_mismatch=rf_mismatch,
        reasons=reasons,
        warnings=warnings,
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
    if candidate.render_fingerprint:
        lines.append(f"- **Render Fingerprint**: `{candidate.render_fingerprint}`")
    if verdict.weighted_tps_gain_pct is not None:
        lines.append(f"- **Weighted TPS Gain vs Incumbent**: `{verdict.weighted_tps_gain_pct:+.2f}%`")
    if verdict.weighted_goodput_gain_pct is not None:
        lines.append(
            f"- **Weighted Goodput QPS Gain vs Incumbent**: `{verdict.weighted_goodput_gain_pct:+.2f}%`"
        )
    if verdict.agent_trace_goodput_gain_pct is not None:
        lines.append(
            f"- **Agent-Trace Strict-SLO Goodput Gain vs Incumbent**: "
            f"`{verdict.agent_trace_goodput_gain_pct:+.2f}%`"
        )
    for r in verdict.reasons:
        lines.append(f"- **Note**: {r}")

    if verdict.warnings:
        lines.append("")
        lines.append("#### Comparison Warnings")
        for w in verdict.warnings:
            lines.append(f"- ⚠️ {w}")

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

    if any(
        d.candidate_goodput_qps is not None
        or d.candidate_effective_concurrency_mean is not None
        or d.candidate_effective_concurrency_wall_mean is not None
        for d in verdict.deltas
    ):
        lines.append("")
        lines.append("#### Goodput & Effective Concurrency Telemetry")
        lines.append(
            "| Scenario | Goodput QPS | SLO Pass Rate | vs Incumbent Goodput | "
            "SSE Gap p99 / max (ms) | Effective Concurrency Active / Wall (Cand / Inc) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for d in verdict.deltas:
            gp_s = f"`{d.candidate_goodput_qps:.3f}`" if d.candidate_goodput_qps is not None else "—"
            pr_s = (
                f"`{d.candidate_slo_pass_rate * 100:.1f}%`"
                if d.candidate_slo_pass_rate is not None
                else "—"
            )
            gp_pct = (
                f"**`{d.vs_incumbent_goodput_qps_pct:+.1f}%`**"
                if d.vs_incumbent_goodput_qps_pct is not None
                else "—"
            )
            if d.candidate_sse_gap_p99_ms is not None and d.candidate_sse_gap_max_ms is not None:
                sse_s = f"`{d.candidate_sse_gap_p99_ms:.1f} / {d.candidate_sse_gap_max_ms:.1f}`"
            elif d.candidate_sse_gap_p99_ms is not None:
                sse_s = f"`{d.candidate_sse_gap_p99_ms:.1f}`"
            else:
                sse_s = "—"
            c_eff = (
                f"{d.candidate_effective_concurrency_mean:.2f}"
                if d.candidate_effective_concurrency_mean is not None
                else "—"
            )
            if d.candidate_effective_concurrency_wall_mean is not None:
                c_eff = f"{c_eff} (wall {d.candidate_effective_concurrency_wall_mean:.2f})"
            i_eff = (
                f"{d.incumbent_effective_concurrency_mean:.2f}"
                if d.incumbent_effective_concurrency_mean is not None
                else "—"
            )
            if d.incumbent_effective_concurrency_wall_mean is not None:
                i_eff = f"{i_eff} (wall {d.incumbent_effective_concurrency_wall_mean:.2f})"
            eff_cell = f"`{c_eff} / {i_eff}` ⚠️" if d.concurrency_overlap_mismatch else f"`{c_eff} / {i_eff}`"
            lines.append(
                f"| {d.title} | {gp_s} | {pr_s} | {gp_pct} | {sse_s} | {eff_cell} |"
            )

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
