"""Admission verdict engine, telemetry sanity checks, receipt ledger, and PR Markdown renderer."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
        if sc.output_cap_violations is not None and sc.output_cap_violations > 0:
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
                    source=source,
                    message=(
                        f"{sc.scenario_id} ({source}): {sc.output_cap_violations} request(s) "
                        f"exceeded per-request output_tokens cap ({sc.output_tokens})."
                    ),
                )
            )
        elif (
            sc.output_tokens is not None
            and sc.output_tokens > 0
            and sc.completed_requests >= 0
            and sc.total_output_tokens > sc.completed_requests * sc.output_tokens
        ):
            anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
                    source=source,
                    message=(
                        f"{sc.scenario_id} ({source}): total_output_tokens={sc.total_output_tokens} "
                        f"exceeds completed_requests({sc.completed_requests}) * "
                        f"output_tokens({sc.output_tokens}) = "
                        f"{sc.completed_requests * sc.output_tokens}."
                    ),
                )
            )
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


_SCENARIO_REQUIRED_FLOAT_FIELDS: tuple[str, ...] = (
    "avg_input_tokens",
    "avg_cached_tokens",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p99_ms",
    "tpot_mean_ms",
    "tpot_p90_ms",
    "tpot_p99_ms",
    "itl_p99_ms",
    "output_tps",
    "wall_s",
    "completion_rate",
)

_SCENARIO_OPTIONAL_FLOAT_FIELDS: tuple[str, ...] = (
    "error_rate",
    "prefix_hit_ratio",
    "weight",
    "e2el_mean_ms",
    "e2el_p99_ms",
    "sse_gap_p50_ms",
    "sse_gap_p99_ms",
    "sse_gap_max_ms",
    "effective_concurrency_mean",
    "effective_concurrency_active_mean",
    "effective_concurrency_wall_mean",
    "stream_active_ratio",
)

_REQUIRED_GEOM_FIELDS: tuple[str, ...] = (
    "prompt_tokens",
    "output_tokens",
    "concurrency",
    "prefix_hit_ratio",
)


def _normalize_slo(slo: SloSpec | None) -> SloSpec | None:
    if slo is None or not slo.is_configured():
        return None
    return slo


def _diff_slo_specs(actual: SloSpec | None, expected: SloSpec | None) -> list[str]:
    """Compare two SloSpec contracts; returns mismatch descriptions (empty means exact match)."""
    act = _normalize_slo(actual)
    exp = _normalize_slo(expected)
    if (act is None) != (exp is None):
        return [
            f"SLO presence mismatch: actual={act.model_dump(exclude_none=True) if act else None} "
            f"!= expected={exp.model_dump(exclude_none=True) if exp else None}"
        ]
    if act is None or exp is None:
        return []

    act_enabled = {
        f: getattr(act, f) for f in _SLO_THRESHOLD_FIELDS if getattr(act, f) is not None
    }
    exp_enabled = {
        f: getattr(exp, f) for f in _SLO_THRESHOLD_FIELDS if getattr(exp, f) is not None
    }
    diffs: list[str] = []
    if set(act_enabled.keys()) != set(exp_enabled.keys()):
        diffs.append(
            f"enabled SLO metrics differ: actual={sorted(act_enabled.keys())} "
            f"!= expected={sorted(exp_enabled.keys())}"
        )
    for field_name in sorted(set(act_enabled.keys()) & set(exp_enabled.keys())):
        a_val = float(act_enabled[field_name])
        e_val = float(exp_enabled[field_name])
        if not math.isclose(a_val, e_val, rel_tol=1e-9, abs_tol=1e-9):
            diffs.append(f"SLO {field_name}={a_val} != expected={e_val}")
    return diffs


@dataclass
class _VerdictContext:
    """Mutable evaluation state flowing sequentially across the 6 verdict pipeline stages."""

    candidate: ReceiptV1
    incumbent: ReceiptV1 | None
    competitor: ReceiptV1 | None
    policy: RegressionPolicy
    weights: dict[str, float]
    trusted_suite: SuiteSpec | None
    effective_slo_override: SloSpec | None
    inc_map: dict[str, ScenarioMetrics]
    comp_map: dict[str, ScenarioMetrics]
    trusted_map: dict[str, ScenarioSpec]
    cand_anomalies: list[TelemetryAnomaly] = field(default_factory=list)
    inc_anomalies: list[TelemetryAnomaly] = field(default_factory=list)
    comp_anomalies: list[TelemetryAnomaly] = field(default_factory=list)
    all_anomalies: list[TelemetryAnomaly] = field(default_factory=list)
    cand_bad_sids: set[str] = field(default_factory=set)
    inc_bad_sids: set[str] = field(default_factory=set)
    comp_bad_sids: set[str] = field(default_factory=set)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    deltas: list[ScenarioDelta] = field(default_factory=list)
    any_regression: bool = False
    gates_effectively_passed: bool = True
    rf_mismatch: bool = False
    verified_cand_tps: dict[str, float | None] = field(default_factory=dict)
    verified_inc_tps: dict[str, float | None] = field(default_factory=dict)
    verified_cand_gp_qps: dict[str, float | None] = field(default_factory=dict)
    verified_inc_gp_qps: dict[str, float | None] = field(default_factory=dict)
    weighted_tps_gain: float | None = None
    weighted_goodput_gain: float | None = None
    agent_goodput_gain: float | None = None


def _record_violation(
    ctx: _VerdictContext,
    *,
    scenario_id: str,
    code: str | None,
    message: str,
    source: Literal["candidate", "incumbent", "competitor", "comparison"] = "comparison",
) -> None:
    ctx.any_regression = True
    ctx.reasons.append(message)
    ctx.warnings.append(message)
    if code is not None:
        ctx.all_anomalies.append(
            TelemetryAnomaly(
                scenario_id=scenario_id,
                code=code,  # type: ignore[arg-type]
                source=source,
                message=message,
            )
        )


def _iter_sides(ctx: _VerdictContext) -> list[tuple[Literal["candidate", "incumbent"], ReceiptV1]]:
    sides: list[tuple[Literal["candidate", "incumbent"], ReceiptV1]] = [
        ("candidate", ctx.candidate)
    ]
    if ctx.incumbent is not None:
        sides.append(("incumbent", ctx.incumbent))
    return sides


# ---------------------------------------------------------------------------
# Stage 1: Receipt structural validation (duplicates, finiteness, counts)
# ---------------------------------------------------------------------------


def _stage_receipt_validation(ctx: _VerdictContext) -> None:
    """Validate receipt structure: duplicate scenarios, finite metrics, non-negative counts."""
    cand_dups = _find_duplicate_scenario_ids(ctx.candidate.scenarios)
    if cand_dups:
        msg = f"DUPLICATE_SCENARIO (candidate): duplicate scenario_id(s): {', '.join(cand_dups)}."
        ctx.any_regression = True
        ctx.reasons.append(msg)
        ctx.warnings.append(msg)
        for sid in cand_dups:
            ctx.all_anomalies.append(
                TelemetryAnomaly(
                    scenario_id=sid,
                    code="DUPLICATE_SCENARIO",
                    source="candidate",
                    message=msg,
                )
            )

    if ctx.incumbent is not None:
        inc_dups = _find_duplicate_scenario_ids(ctx.incumbent.scenarios)
        if inc_dups:
            msg = f"DUPLICATE_SCENARIO (incumbent): duplicate scenario_id(s): {', '.join(inc_dups)}."
            ctx.any_regression = True
            ctx.reasons.append(msg)
            ctx.warnings.append(msg)
            for sid in inc_dups:
                ctx.all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sid,
                        code="DUPLICATE_SCENARIO",
                        source="incumbent",
                        message=msg,
                    )
                )

    if ctx.trusted_suite is not None:
        suite_dups = _find_duplicate_scenario_ids(ctx.trusted_suite.scenarios)
        if suite_dups:
            msg = (
                f"DUPLICATE_SCENARIO (trusted_suite): duplicate scenario_id(s): "
                f"{', '.join(suite_dups)}."
            )
            ctx.any_regression = True
            ctx.reasons.append(msg)
            ctx.warnings.append(msg)
            for sid in suite_dups:
                ctx.all_anomalies.append(
                    TelemetryAnomaly(
                        scenario_id=sid,
                        code="DUPLICATE_SCENARIO",
                        source="comparison",
                        message=msg,
                    )
                )

    for side_label, receipt in _iter_sides(ctx):
        for sc in receipt.scenarios:
            for field_name in _SCENARIO_REQUIRED_FLOAT_FIELDS:
                val = getattr(sc, field_name)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="NON_FINITE_METRIC",
                        message=(
                            f"NON_FINITE_METRIC ({side_label} {sc.scenario_id}): "
                            f"{field_name}={val!r} must be finite."
                        ),
                    )
            for field_name in _SCENARIO_OPTIONAL_FLOAT_FIELDS:
                val = getattr(sc, field_name, None)
                if val is not None and (
                    not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val))
                ):
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="NON_FINITE_METRIC",
                        message=(
                            f"NON_FINITE_METRIC ({side_label} {sc.scenario_id}): "
                            f"{field_name}={val!r} must be finite."
                        ),
                    )
            if sc.total_output_tokens < 0:
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TPS_WALL_TIME_MISMATCH",
                    message=(
                        f"OUTPUT_TPS_WALL_TIME_MISMATCH ({side_label} {sc.scenario_id}): "
                        f"total_output_tokens={sc.total_output_tokens} must be >= 0."
                    ),
                )
            if math.isfinite(sc.output_tps) and sc.output_tps < 0.0:
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TPS_WALL_TIME_MISMATCH",
                    message=(
                        f"OUTPUT_TPS_WALL_TIME_MISMATCH ({side_label} {sc.scenario_id}): "
                        f"output_tps={sc.output_tps!r} must be >= 0."
                    ),
                )
            if sc.num_requests < 0 or sc.completed_requests < 0 or sc.completed_requests > sc.num_requests:
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="COMPLETION_RATE_MISMATCH",
                    message=(
                        f"COMPLETION_RATE_MISMATCH ({side_label} {sc.scenario_id}): "
                        f"invalid counts completed_requests={sc.completed_requests}, "
                        f"num_requests={sc.num_requests}."
                    ),
                )


# ---------------------------------------------------------------------------
# Stage 2: Evidence consistency (R23 + R17, symmetrical on BOTH sides)
# ---------------------------------------------------------------------------


def _stage_evidence_consistency(ctx: _VerdictContext) -> None:
    """Recompute output_tps, goodput_qps, and completion/error rate on BOTH sides before gain."""
    pol = ctx.policy
    for side_label, receipt in _iter_sides(ctx):
        tps_store = ctx.verified_cand_tps if side_label == "candidate" else ctx.verified_inc_tps
        gp_store = ctx.verified_cand_gp_qps if side_label == "candidate" else ctx.verified_inc_gp_qps

        # Receipt-level Goodput validity and aggregate consistency (R17).
        if receipt.goodput is not None:
            if _check_goodput_validity(
                receipt.goodput, f"{side_label} receipt", ctx.reasons, ctx.warnings
            ):
                ctx.any_regression = True
            if _check_receipt_goodput_aggregate(
                receipt, f"{side_label} receipt", ctx.reasons, ctx.warnings, ctx.all_anomalies
            ):
                ctx.any_regression = True

        for sc in receipt.scenarios:
            label = f"{side_label} {sc.scenario_id}"
            wall_valid = math.isfinite(sc.wall_s) and sc.wall_s > 0.0

            # Both E2EL and wall time are rounded to 0.1 ms.
            timing_invalid = sc.timing_violations > 0
            if timing_invalid:
                _record_violation(
                    ctx, scenario_id=sc.scenario_id, code="REQUEST_TIMING_MISMATCH",
                    source=side_label, message=f"REQUEST_TIMING_MISMATCH ({label}): "
                    f"{sc.timing_violations} request(s) outside the scenario interval.",
                )
            for metric in ("e2el_mean_ms", "e2el_p99_ms", "ttft_mean_ms", "ttft_p99_ms"):
                value = getattr(sc, metric)
                if value is None:
                    if not pol.strict_evidence or not sc.completed_requests:
                        continue
                elif 0 <= value <= sc.wall_s * 1000 + 0.1 + 1e-9:
                    continue
                timing_invalid = True
                _record_violation(
                    ctx, scenario_id=sc.scenario_id, code="REQUEST_TIMING_MISMATCH",
                    source=side_label, message=f"REQUEST_TIMING_MISMATCH ({label}): "
                    f"{metric}={value} missing or outside wall_s={sc.wall_s}.",
                )

            # 2a. wall_s & output_tps recomputation (R23).
            if not wall_valid:
                tps_store[sc.scenario_id] = None
                needs_positive_wall = (
                    pol.strict_evidence
                    or sc.total_output_tokens > 0
                    or (math.isfinite(sc.output_tps) and sc.output_tps > 0.0)
                    or sc.goodput is not None
                )
                if needs_positive_wall:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="OUTPUT_TPS_WALL_TIME_MISMATCH",
                        message=(
                            f"OUTPUT_TPS_WALL_TIME_MISMATCH ({label}): wall_s={sc.wall_s!r} "
                            "must be finite and > 0."
                        ),
                    )
                    if sc.goodput is None and pol.strict_evidence:
                        _record_violation(
                            ctx,
                            scenario_id=sc.scenario_id,
                            code="GOODPUT_WALL_TIME_MISMATCH",
                            message=(
                                f"GOODPUT_WALL_TIME_MISMATCH ({label}): wall_s={sc.wall_s!r} "
                                "must be finite and > 0 in strict mode."
                            ),
                        )
            elif sc.total_output_tokens > 0:
                expected_tps = sc.total_output_tokens / float(sc.wall_s)
                tol = max(0.05, 0.01 * expected_tps)
                if not math.isfinite(sc.output_tps) or abs(sc.output_tps - expected_tps) > tol:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="OUTPUT_TPS_WALL_TIME_MISMATCH",
                        message=(
                            f"OUTPUT_TPS_WALL_TIME_MISMATCH ({label}): declared "
                            f"output_tps={sc.output_tps!r} contradicts "
                            f"total_output_tokens/wall_s={sc.total_output_tokens}/{sc.wall_s:.4f}"
                            f"={expected_tps:.2f} (tol={tol:.2f})."
                        ),
                    )
                    tps_store[sc.scenario_id] = round(expected_tps, 2)
                else:
                    tps_store[sc.scenario_id] = sc.output_tps
            else:
                if math.isfinite(sc.output_tps) and sc.output_tps > 0.05:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="OUTPUT_TPS_WALL_TIME_MISMATCH",
                        message=(
                            f"OUTPUT_TPS_WALL_TIME_MISMATCH ({label}): declared "
                            f"output_tps={sc.output_tps:.2f} > 0 with total_output_tokens=0."
                        ),
                    )
                    tps_store[sc.scenario_id] = 0.0
                else:
                    tps_store[sc.scenario_id] = sc.output_tps if math.isfinite(sc.output_tps) else None

            # 2a-cap. Physical output token ceiling enforcement on BOTH sides (R30).
            cap_violated = False
            if sc.output_cap_violations is not None and sc.output_cap_violations > 0:
                cap_violated = True
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
                    source=side_label,
                    message=(
                        f"OUTPUT_TOKENS_EXCEED_SCENARIO_CAP ({label}): "
                        f"{sc.output_cap_violations} request(s) exceeded per-request "
                        "max output_tokens cap."
                    ),
                )

            if sc.completed_requests == 0 and sc.total_output_tokens > 0:
                cap_violated = True
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
                    source=side_label,
                    message=(
                        f"OUTPUT_TOKENS_EXCEED_SCENARIO_CAP ({label}): "
                        f"total_output_tokens={sc.total_output_tokens} > 0 with "
                        "completed_requests=0."
                    ),
                )
            else:
                trusted_spec = ctx.trusted_map.get(sc.scenario_id)
                if trusted_spec is not None and trusted_spec.output_tokens > 0:
                    max_output_per_req: int | None = trusted_spec.output_tokens
                elif sc.output_tokens is not None and sc.output_tokens > 0:
                    max_output_per_req = sc.output_tokens
                else:
                    max_output_per_req = None

                if max_output_per_req is not None and sc.completed_requests >= 0:
                    max_total_tokens = sc.completed_requests * max_output_per_req
                    if sc.total_output_tokens > max_total_tokens:
                        cap_violated = True
                        _record_violation(
                            ctx,
                            scenario_id=sc.scenario_id,
                            code="OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
                            source=side_label,
                            message=(
                                f"OUTPUT_TOKENS_EXCEED_SCENARIO_CAP ({label}): "
                                f"total_output_tokens={sc.total_output_tokens} exceeds physical "
                                f"ceiling completed_requests({sc.completed_requests}) * "
                                f"max_output_tokens({max_output_per_req}) = {max_total_tokens}."
                            ),
                        )

            if cap_violated or timing_invalid:
                tps_store[sc.scenario_id] = None

            # 2b. completion_rate / error_rate / failed_requests consistency (R23).
            if sc.failed_requests is not None:
                if sc.failed_requests < 0 or sc.completed_requests + sc.failed_requests != sc.num_requests:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="COMPLETION_RATE_MISMATCH",
                        message=(
                            f"COMPLETION_RATE_MISMATCH ({label}): "
                            f"completed_requests({sc.completed_requests}) + "
                            f"failed_requests({sc.failed_requests}) != num_requests({sc.num_requests})."
                        ),
                    )
            if sc.num_requests > 0:
                expected_cr = sc.completed_requests / float(sc.num_requests)
                if not math.isfinite(sc.completion_rate) or abs(sc.completion_rate - expected_cr) > 1e-3:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="COMPLETION_RATE_MISMATCH",
                        message=(
                            f"COMPLETION_RATE_MISMATCH ({label}): declared "
                            f"completion_rate={sc.completion_rate!r} contradicts "
                            f"completed_requests/num_requests={sc.completed_requests}/{sc.num_requests}"
                            f"={expected_cr:.4f}."
                        ),
                    )
                if sc.error_rate is not None:
                    expected_err = 1.0 - expected_cr
                    cr_err_contradiction = (
                        not math.isfinite(sc.error_rate)
                        or abs(sc.error_rate - expected_err) > 1e-3
                        or (
                            math.isfinite(sc.completion_rate)
                            and abs((sc.completion_rate + sc.error_rate) - 1.0) > 1e-3
                        )
                    )
                    if cr_err_contradiction:
                        _record_violation(
                            ctx,
                            scenario_id=sc.scenario_id,
                            code="COMPLETION_RATE_MISMATCH",
                            message=(
                                f"COMPLETION_RATE_MISMATCH ({label}): declared "
                                f"error_rate={sc.error_rate!r} contradicts 1 - completion_rate "
                                f"({expected_err:.4f}, completed_requests="
                                f"{sc.completed_requests}/{sc.num_requests})."
                            ),
                        )
            elif sc.num_requests == 0:
                if (math.isfinite(sc.completion_rate) and sc.completion_rate != 0.0) or (
                    sc.error_rate is not None and math.isfinite(sc.error_rate) and sc.error_rate != 0.0
                ):
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="COMPLETION_RATE_MISMATCH",
                        message=(
                            f"COMPLETION_RATE_MISMATCH ({label}): non-zero completion_rate="
                            f"{sc.completion_rate!r} or error_rate={sc.error_rate!r} with num_requests=0."
                        ),
                    )

            # 2c. Per-scenario Goodput validity & wall_s/count parity (R17, symmetrical).
            if sc.goodput is not None:
                gp_invalid = _check_goodput_validity(
                    sc.goodput, label, ctx.reasons, ctx.warnings
                )
                gp_inconsistent = _check_scenario_goodput_consistency(
                    sc, label, ctx.reasons, ctx.warnings, ctx.all_anomalies
                )
                if gp_invalid or gp_inconsistent:
                    ctx.any_regression = True
                if wall_valid and not timing_invalid:
                    recomputed_qps = round(sc.goodput.slo_passing_requests / float(sc.wall_s), 4)
                    gp_store[sc.scenario_id] = (
                        recomputed_qps if (gp_invalid or gp_inconsistent) else sc.goodput.goodput_qps
                    )
                else:
                    gp_store[sc.scenario_id] = None


# ---------------------------------------------------------------------------
# Stage 3: Trusted contract validation (R24 + R25 + R15 + R16)
# ---------------------------------------------------------------------------


def _stage_trusted_contract_validation(ctx: _VerdictContext) -> None:
    """Enforce suite identity, trusted effective SLO contract, scenario completeness, weights, samples."""
    pol = ctx.policy
    candidate = ctx.candidate
    incumbent = ctx.incumbent
    trusted_suite = ctx.trusted_suite
    inc_map = ctx.inc_map
    trusted_map = ctx.trusted_map
    weights = ctx.weights

    # 3a. Optional strict operator enforcement requiring an explicit trusted_suite (R25).
    if pol.require_trusted_suite and trusted_suite is None:
        _record_violation(
            ctx,
            scenario_id="receipt",
            code="MISSING_SUITE_IDENTITY_EVIDENCE",
            message=(
                "MISSING_SUITE_IDENTITY_EVIDENCE: policy requires trusted_suite "
                "(require_trusted_suite=True), but none was provided."
            ),
        )

    # 3b. Strict-mode suite identity completeness on BOTH sides — NEVER pass None == None (R25).
    if pol.strict_evidence:
        for side_label, rec_obj in _iter_sides(ctx):
            has_digest = bool((rec_obj.suite_digest or "").strip())
            has_proto = bool((rec_obj.protocol_version or "").strip())
            if not has_digest:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="MISSING_SUITE_IDENTITY_EVIDENCE",
                    message=(
                        f"MISSING_SUITE_IDENTITY_EVIDENCE ({side_label}): suite_digest is "
                        "missing or empty under strict_evidence policy."
                    ),
                )
            if not has_proto:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="MISSING_SUITE_IDENTITY_EVIDENCE",
                    message=(
                        f"MISSING_SUITE_IDENTITY_EVIDENCE ({side_label}): protocol_version is "
                        "missing or empty under strict_evidence policy."
                    ),
                )

    # 3c. Cross-receipt suite & protocol identity parity (R16).
    if incumbent is not None:
        if candidate.suite_id != incumbent.suite_id:
            _record_violation(
                ctx,
                scenario_id="receipt",
                code="SUITE_IDENTITY_MISMATCH",
                message=(
                    f"SUITE_IDENTITY_MISMATCH: candidate suite_id={candidate.suite_id!r} "
                    f"!= incumbent suite_id={incumbent.suite_id!r}."
                ),
            )
        if candidate.schema_version != incumbent.schema_version:
            _record_violation(
                ctx,
                scenario_id="receipt",
                code="SUITE_IDENTITY_MISMATCH",
                message=(
                    f"SUITE_IDENTITY_MISMATCH: candidate schema_version={candidate.schema_version!r} "
                    f"!= incumbent schema_version={incumbent.schema_version!r}."
                ),
            )
        if candidate.suite_digest is not None and incumbent.suite_digest is not None:
            if candidate.suite_digest != incumbent.suite_digest:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    message=(
                        f"SUITE_IDENTITY_MISMATCH: candidate suite_digest={candidate.suite_digest!r} "
                        f"!= incumbent suite_digest={incumbent.suite_digest!r}."
                    ),
                )
        elif (candidate.suite_digest is None) != (incumbent.suite_digest is None):
            msg = (
                f"INSUFFICIENT_SUITE_EVIDENCE: one-sided suite_digest "
                f"(candidate={candidate.suite_digest!r}, incumbent={incumbent.suite_digest!r})."
            )
            ctx.warnings.append(msg)
            if pol.strict_evidence:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="INSUFFICIENT_SUITE_EVIDENCE",
                    message=msg,
                )

        if candidate.protocol_version is not None and incumbent.protocol_version is not None:
            if candidate.protocol_version != incumbent.protocol_version:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    message=(
                        f"SUITE_IDENTITY_MISMATCH: candidate protocol_version="
                        f"{candidate.protocol_version!r} != incumbent protocol_version="
                        f"{incumbent.protocol_version!r}."
                    ),
                )
        elif (candidate.protocol_version is None) != (incumbent.protocol_version is None):
            msg = (
                f"INSUFFICIENT_SUITE_EVIDENCE: one-sided protocol_version "
                f"(candidate={candidate.protocol_version!r}, incumbent={incumbent.protocol_version!r})."
            )
            ctx.warnings.append(msg)
            if pol.strict_evidence:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="INSUFFICIENT_SUITE_EVIDENCE",
                    message=msg,
                )

    # 3d. Authoritative trusted_suite identity verification on BOTH sides (R16 + R25).
    if trusted_suite is not None:
        trusted_digest = trusted_suite.compute_digest()
        for rec_label, rec_obj in _iter_sides(ctx):
            if rec_obj.suite_id != trusted_suite.suite_id:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    message=(
                        f"SUITE_IDENTITY_MISMATCH ({rec_label}): suite_id={rec_obj.suite_id!r} "
                        f"!= trusted_suite.suite_id={trusted_suite.suite_id!r}."
                    ),
                )
            if rec_obj.suite_digest is not None and rec_obj.suite_digest != trusted_digest:
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    message=(
                        f"SUITE_IDENTITY_MISMATCH ({rec_label}): suite_digest={rec_obj.suite_digest!r} "
                        f"!= trusted_suite digest={trusted_digest!r}."
                    ),
                )
            if (
                trusted_suite.protocol_version is not None
                and rec_obj.protocol_version is not None
                and rec_obj.protocol_version != trusted_suite.protocol_version
            ):
                _record_violation(
                    ctx,
                    scenario_id="receipt",
                    code="SUITE_IDENTITY_MISMATCH",
                    message=(
                        f"SUITE_IDENTITY_MISMATCH ({rec_label}): protocol_version="
                        f"{rec_obj.protocol_version!r} != trusted_suite.protocol_version="
                        f"{trusted_suite.protocol_version!r}."
                    ),
                )

    # 3e. Scenario completeness: missing & undeclared scenarios (R15).
    cand_sids = {sc.scenario_id for sc in candidate.scenarios}
    inc_sids = {sc.scenario_id for sc in incumbent.scenarios} if incumbent is not None else set()
    trusted_sids = set(trusted_map.keys())

    if incumbent is not None:
        for sid in sorted(inc_sids - cand_sids):
            _record_violation(
                ctx,
                scenario_id=sid,
                code="MISSING_SCENARIO",
                message=(
                    f"MISSING_SCENARIO ({sid}): scenario present in incumbent is missing from "
                    "candidate (receipt summary cannot mask dropped scenarios)."
                ),
            )

    if trusted_suite is not None:
        for sid in sorted(trusted_sids - cand_sids):
            _record_violation(
                ctx,
                scenario_id=sid,
                code="MISSING_SCENARIO",
                message=(
                    f"MISSING_SCENARIO ({sid}): scenario required by trusted_suite "
                    f"{trusted_suite.suite_id!r} is missing from candidate."
                ),
            )
        if incumbent is not None:
            for sid in sorted(trusted_sids - inc_sids):
                _record_violation(
                    ctx,
                    scenario_id=sid,
                    code="MISSING_SCENARIO",
                    message=(
                        f"MISSING_SCENARIO ({sid}): scenario required by trusted_suite "
                        f"{trusted_suite.suite_id!r} is missing from incumbent."
                    ),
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
        ctx.warnings.append(msg)
        if pol.strict_evidence or trusted_suite is not None:
            _record_violation(ctx, scenario_id=sid, code="UNDECLARED_SCENARIO", message=msg)

    # 3f. Receipt-level SLO & workload contract comparability check.
    if incumbent is not None:
        receipt_contract_issues = check_slo_contract_comparability(
            None, None, candidate, incumbent
        )
        if receipt_contract_issues:
            _record_violation(
                ctx,
                scenario_id="receipt",
                code="SLO_CONTRACT_MISMATCH",
                message=f"SLO_CONTRACT_MISMATCH (receipt): {'; '.join(receipt_contract_issues)}",
            )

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
            _record_violation(
                ctx,
                scenario_id="receipt",
                code=None,
                message="MISSING_GOODPUT_EVIDENCE (candidate receipt): required Goodput evidence is missing.",
            )
        if incumbent is not None and incumbent.goodput is None:
            _record_violation(
                ctx,
                scenario_id="receipt",
                code=None,
                message="MISSING_GOODPUT_EVIDENCE (incumbent receipt): required Goodput evidence is missing.",
            )

    # 3g. Per-scenario contract comparability, geometry, sample counts, weights, & Goodput presence.
    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        trusted_spec = trusted_map.get(sc.scenario_id)

        if inc is not None and incumbent is not None:
            sc_contract_issues = check_slo_contract_comparability(sc, inc, candidate, incumbent)
            if sc_contract_issues:
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="SLO_CONTRACT_MISMATCH",
                    message=(
                        f"SLO_CONTRACT_MISMATCH ({sc.scenario_id}): "
                        f"{'; '.join(sc_contract_issues)}"
                    ),
                )
            if pol.strict_evidence:
                missing_geom = [
                    f
                    for f in _REQUIRED_GEOM_FIELDS
                    if getattr(sc, f, None) is None or getattr(inc, f, None) is None
                ]
                if missing_geom:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="INSUFFICIENT_SUITE_EVIDENCE",
                        message=(
                            f"INSUFFICIENT_SUITE_EVIDENCE ({sc.scenario_id}): missing workload "
                            f"geometry field(s) in strict mode: {', '.join(missing_geom)}."
                        ),
                    )
        elif pol.strict_evidence:
            missing_geom = [f for f in _REQUIRED_GEOM_FIELDS if getattr(sc, f, None) is None]
            if missing_geom:
                _record_violation(
                    ctx,
                    scenario_id=sc.scenario_id,
                    code="INSUFFICIENT_SUITE_EVIDENCE",
                    message=(
                        f"INSUFFICIENT_SUITE_EVIDENCE ({sc.scenario_id}): candidate missing workload "
                        f"geometry field(s) in strict mode: {', '.join(missing_geom)}."
                    ),
                )

        # Trusted-suite workload geometry parity on BOTH candidate and incumbent (R16).
        if trusted_spec is not None:
            for side_label, sc_obj in (
                ("candidate", sc),
                *( [("incumbent", inc)] if inc is not None else [] ),
            ):
                suite_geom_issues: list[str] = []
                if sc_obj.prompt_tokens is not None and sc_obj.prompt_tokens != trusted_spec.input_tokens:
                    suite_geom_issues.append(
                        f"prompt_tokens={sc_obj.prompt_tokens} != trusted_suite.input_tokens={trusted_spec.input_tokens}"
                    )
                if sc_obj.output_tokens is not None and sc_obj.output_tokens != trusted_spec.output_tokens:
                    suite_geom_issues.append(
                        f"output_tokens={sc_obj.output_tokens} != trusted_suite.output_tokens={trusted_spec.output_tokens}"
                    )
                if sc_obj.concurrency is not None and sc_obj.concurrency != trusted_spec.concurrency:
                    suite_geom_issues.append(
                        f"concurrency={sc_obj.concurrency} != trusted_suite.concurrency={trusted_spec.concurrency}"
                    )
                if (
                    sc_obj.prefix_hit_ratio is not None
                    and not math.isclose(
                        sc_obj.prefix_hit_ratio,
                        trusted_spec.prefix_hit_ratio,
                        rel_tol=1e-6,
                        abs_tol=1e-6,
                    )
                ):
                    suite_geom_issues.append(
                        f"prefix_hit_ratio={sc_obj.prefix_hit_ratio} != trusted_suite={trusted_spec.prefix_hit_ratio}"
                    )
                if suite_geom_issues:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="SLO_CONTRACT_MISMATCH",
                        message=(
                            f"SLO_CONTRACT_MISMATCH ({side_label} {sc.scenario_id}): "
                            f"{'; '.join(suite_geom_issues)}"
                        ),
                    )

        # Sample-count integrity (R15).
        if pol.strict_evidence or trusted_suite is not None:
            if inc is not None:
                if sc.num_requests < inc.num_requests:
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                        message=(
                            f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                            f"candidate num_requests={sc.num_requests} < incumbent={inc.num_requests}."
                        ),
                    )
                if (
                    sc.goodput is not None
                    and inc.goodput is not None
                    and sc.goodput.total_requests < inc.goodput.total_requests
                ):
                    _record_violation(
                        ctx,
                        scenario_id=sc.scenario_id,
                        code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                        message=(
                            f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                            f"candidate goodput.total_requests={sc.goodput.total_requests} < "
                            f"incumbent={inc.goodput.total_requests}."
                        ),
                    )
            if trusted_spec is not None:
                expected_n = trusted_spec.num_requests or trusted_spec.concurrency
                for side_label, sc_obj in (
                    ("candidate", sc),
                    *( [("incumbent", inc)] if inc is not None else [] ),
                ):
                    if sc_obj.num_requests < expected_n:
                        _record_violation(
                            ctx,
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            message=(
                                f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                                f"{side_label} num_requests={sc_obj.num_requests} < trusted_suite={expected_n}."
                            ),
                        )
                    if sc_obj.goodput is not None and sc_obj.goodput.total_requests < expected_n:
                        _record_violation(
                            ctx,
                            scenario_id=sc.scenario_id,
                            code="SCENARIO_SAMPLE_COUNT_MISMATCH",
                            message=(
                                f"SCENARIO_SAMPLE_COUNT_MISMATCH ({sc.scenario_id}): "
                                f"{side_label} goodput.total_requests={sc_obj.goodput.total_requests} < "
                                f"trusted_suite={expected_n}."
                            ),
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
            _record_violation(
                ctx,
                scenario_id=sc.scenario_id,
                code="SCENARIO_WEIGHT_MISMATCH",
                message=f"SCENARIO_WEIGHT_MISMATCH ({sc.scenario_id}): {'; '.join(weight_issues)}",
            )

        # Required per-scenario Goodput presence.
        if sc.goodput is None and require_scenario_goodput:
            _record_violation(
                ctx,
                scenario_id=sc.scenario_id,
                code=None,
                message=(
                    f"MISSING_GOODPUT_EVIDENCE ({sc.scenario_id}): candidate scenario missing "
                    "Goodput summary (receipt summary cannot mask missing scenario Goodput)."
                ),
            )
        if inc is not None and inc.goodput is None and require_scenario_goodput:
            _record_violation(
                ctx,
                scenario_id=sc.scenario_id,
                code=None,
                message=(
                    f"MISSING_GOODPUT_EVIDENCE ({sc.scenario_id}): incumbent scenario missing "
                    "Goodput summary."
                ),
            )

    # 3h. Trusted-suite effective SLO contract enforcement on BOTH candidate & incumbent (R24).
    if trusted_suite is not None:
        override_slo = _normalize_slo(ctx.effective_slo_override)
        cand_map = candidate.scenario_map()
        for trusted_spec in trusted_suite.scenarios:
            sid = trusted_spec.scenario_id
            expected_slo = (
                override_slo
                if override_slo is not None
                else _normalize_slo(trusted_spec.slo or trusted_suite.slo)
            )
            if expected_slo is None:
                continue
            expected_dict = expected_slo.model_dump(exclude_none=True)
            side_scenarios: list[tuple[str, ScenarioMetrics | None]] = [
                ("candidate", cand_map.get(sid))
            ]
            if incumbent is not None:
                side_scenarios.append(("incumbent", inc_map.get(sid)))
            for side_label, sc_obj in side_scenarios:
                if sc_obj is None:
                    continue
                if sc_obj.goodput is None:
                    _record_violation(
                        ctx,
                        scenario_id=sid,
                        code="TRUSTED_SLO_CONTRACT_VIOLATION",
                        message=(
                            f"TRUSTED_SLO_CONTRACT_VIOLATION ({side_label} {sid}): trusted_suite "
                            f"requires effective SLO {expected_dict}, but Goodput summary is missing."
                        ),
                    )
                else:
                    slo_diffs = _diff_slo_specs(sc_obj.goodput.slo_spec, expected_slo)
                    if slo_diffs:
                        _record_violation(
                            ctx,
                            scenario_id=sid,
                            code="TRUSTED_SLO_CONTRACT_VIOLATION",
                            message=(
                                f"TRUSTED_SLO_CONTRACT_VIOLATION ({side_label} {sid}): "
                                f"{'; '.join(slo_diffs)} (authoritative contract={expected_dict})."
                            ),
                        )
                if sc_obj.effective_slo is not None:
                    eff_diffs = _diff_slo_specs(sc_obj.effective_slo, expected_slo)
                    if eff_diffs:
                        _record_violation(
                            ctx,
                            scenario_id=sid,
                            code="TRUSTED_SLO_CONTRACT_VIOLATION",
                            message=(
                                f"TRUSTED_SLO_CONTRACT_VIOLATION ({side_label} {sid} effective_slo): "
                                f"{'; '.join(eff_diffs)} (authoritative contract={expected_dict})."
                            ),
                        )


# ---------------------------------------------------------------------------
# Stage 4: Correctness gates, telemetry anomalies, and rf1 parity
# ---------------------------------------------------------------------------


def _stage_correctness_gates(ctx: _VerdictContext) -> None:
    """Enforce fail-stop gates, streaming telemetry sanity, and render_fingerprint (rf1) parity."""
    pol = ctx.policy
    candidate = ctx.candidate
    incumbent = ctx.incumbent
    competitor = ctx.competitor

    ctx.cand_anomalies = detect_telemetry_anomalies(candidate.scenarios, source="candidate")
    ctx.inc_anomalies = (
        detect_telemetry_anomalies(incumbent.scenarios, source="incumbent")
        if incumbent is not None
        else []
    )
    ctx.comp_anomalies = (
        detect_telemetry_anomalies(competitor.scenarios, source="competitor")
        if competitor is not None
        else []
    )

    seen_anom: set[tuple[str, str, str]] = {
        (a.source, a.scenario_id, a.code) for a in ctx.cand_anomalies
    }
    for existing in candidate.telemetry_anomalies:
        key = (existing.source, existing.scenario_id, existing.code)
        if key not in seen_anom:
            ctx.cand_anomalies.append(existing)
            seen_anom.add(key)

    merged_anomalies: list[TelemetryAnomaly] = []
    merged_keys: set[tuple[str, str, str]] = set()
    for anom in (
        *ctx.cand_anomalies,
        *ctx.inc_anomalies,
        *ctx.comp_anomalies,
        *ctx.all_anomalies,
    ):
        key = (anom.source, anom.scenario_id, anom.code)
        if key not in merged_keys:
            merged_anomalies.append(anom)
            merged_keys.add(key)
    ctx.all_anomalies = merged_anomalies
    ctx.cand_bad_sids = {a.scenario_id for a in ctx.cand_anomalies}
    ctx.inc_bad_sids = {a.scenario_id for a in ctx.inc_anomalies}
    ctx.comp_bad_sids = {a.scenario_id for a in ctx.comp_anomalies}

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
    if incumbent is not None:
        if cand_rf is not None and inc_rf is not None and cand_rf != inc_rf:
            ctx.rf_mismatch = True
            rf_msg = (
                f"RENDER_FINGERPRINT_MISMATCH: candidate={cand_rf!r} != incumbent={inc_rf!r}; "
                "runs used incompatible chat/tokenizer/render configurations."
            )
            ctx.warnings.append(rf_msg)
            if pol.fail_on_render_fingerprint_mismatch:
                ctx.any_regression = True
                ctx.reasons.append(rf_msg)
        elif (cand_rf is None) != (inc_rf is None):
            rf_inc_msg = (
                f"RENDER_FINGERPRINT_INCOMPLETE: candidate={cand_rf!r} vs incumbent={inc_rf!r}; "
                "one side is missing render_fingerprint."
            )
            ctx.warnings.append(rf_inc_msg)
            if (
                (pol.fail_on_render_fingerprint_mismatch and not pol.allow_legacy_missing_rf1)
                or pol.require_render_fingerprint
                or pol.strict_evidence
            ):
                ctx.any_regression = True
                ctx.reasons.append(rf_inc_msg)
        elif cand_rf is None and inc_rf is None and (
            pol.require_render_fingerprint or pol.strict_evidence
        ):
            rf_req_msg = (
                "RENDER_FINGERPRINT_INCOMPLETE: render_fingerprint is missing on both "
                "candidate and incumbent under strict/required render_fingerprint policy."
            )
            ctx.warnings.append(rf_req_msg)
            ctx.any_regression = True
            ctx.reasons.append(rf_req_msg)
    elif cand_rf is None and (pol.require_render_fingerprint or pol.strict_evidence):
        rf_req_msg = (
            "RENDER_FINGERPRINT_INCOMPLETE: candidate render_fingerprint is missing under "
            "strict/required render_fingerprint policy."
        )
        ctx.warnings.append(rf_req_msg)
        ctx.any_regression = True
        ctx.reasons.append(rf_req_msg)

    if cand_rf is not None and comp_rf is not None and cand_rf != comp_rf:
        ctx.warnings.append(
            f"RENDER_FINGERPRINT_MISMATCH (competitor): candidate={cand_rf!r} != competitor={comp_rf!r}."
        )

    # Gate pass, internal consistency, and required-gate completeness enforcement (R31).
    required_gate_kinds = ctx.trusted_suite.required_gate_kinds() if ctx.trusted_suite else {}

    def _validate_side_gates(
        side_label: Literal["candidate", "incumbent"],
        receipt: ReceiptV1,
    ) -> bool:
        """Validate GateSuiteResult consistency & required gate coverage; return True if invalid."""
        gates = receipt.gates
        invalid = False

        seen_gate_ids: set[str] = set()
        dup_gate_ids: set[str] = set()
        case_map: dict[str, bool] = {}
        for case in gates.cases:
            expected = required_gate_kinds.get(case.case_id)
            if expected is not None and case.kind != expected:
                invalid = True
                _record_violation(
                    ctx, scenario_id="gates", code="GATE_KIND_MISMATCH", source=side_label,
                    message=f"GATE_KIND_MISMATCH ({side_label} {case.case_id}): "
                    f"expected {expected}, got {case.kind}.",
                )
            if case.case_id in seen_gate_ids:
                dup_gate_ids.add(case.case_id)
            seen_gate_ids.add(case.case_id)
            # If duplicated, any failed entry taints pass state.
            case_map[case.case_id] = case_map.get(case.case_id, True) and case.passed

        if dup_gate_ids:
            invalid = True
            _record_violation(
                ctx,
                scenario_id="gates",
                code="DUPLICATE_GATE_RESULT",
                source=side_label,
                message=(
                    f"DUPLICATE_GATE_RESULT ({side_label}): duplicate gate case_id(s): "
                    f"{', '.join(sorted(dup_gate_ids))}."
                ),
            )

        actual_failed = {c.case_id for c in gates.cases if not c.passed}
        declared_failed = set(gates.failed_case_ids)
        if gates.passed and (bool(gates.failed_case_ids) or bool(actual_failed)):
            invalid = True
            _record_violation(
                ctx,
                scenario_id="gates",
                code="CONTRADICTORY_GATE_SUMMARY",
                source=side_label,
                message=(
                    f"CONTRADICTORY_GATE_SUMMARY ({side_label}): gates.passed=True contradicts "
                    f"failed_case_ids={sorted(declared_failed)} / failing_cases={sorted(actual_failed)}."
                ),
            )
        elif gates.cases and declared_failed != actual_failed:
            invalid = True
            _record_violation(
                ctx,
                scenario_id="gates",
                code="CONTRADICTORY_GATE_SUMMARY",
                source=side_label,
                message=(
                    f"CONTRADICTORY_GATE_SUMMARY ({side_label}): failed_case_ids="
                    f"{sorted(declared_failed)} disagrees with failing cases={sorted(actual_failed)}."
                ),
            )
        elif not gates.passed and gates.cases and not actual_failed and not declared_failed:
            invalid = True
            _record_violation(
                ctx,
                scenario_id="gates",
                code="CONTRADICTORY_GATE_SUMMARY",
                source=side_label,
                message=(
                    f"CONTRADICTORY_GATE_SUMMARY ({side_label}): gates.passed=False with "
                    f"all {len(gates.cases)} gate case(s) passing and empty failed_case_ids."
                ),
            )

        if pol.require_gates_pass:
            enforce_required = side_label == "candidate" or pol.strict_evidence
            if enforce_required and required_gate_kinds:
                missing_req = [gid for gid in required_gate_kinds if gid not in case_map]
                if missing_req:
                    invalid = True
                    _record_violation(
                        ctx,
                        scenario_id="gates",
                        code="MISSING_REQUIRED_GATE",
                        source=side_label,
                        message=(
                            f"MISSING_REQUIRED_GATE ({side_label}): required gate(s) missing from "
                            f"gates.cases: {', '.join(missing_req)}."
                        ),
                    )
                if side_label == "incumbent":
                    failed_req = [
                        gid for gid in required_gate_kinds if gid in case_map and not case_map[gid]
                    ]
                    if failed_req:
                        invalid = True
                        _record_violation(
                            ctx,
                            scenario_id="gates",
                            code=None,
                            source=side_label,
                            message=(
                                f"Incumbent required gate(s) failed: {', '.join(failed_req)}."
                            ),
                        )

            if pol.strict_evidence and len(gates.cases) == 0:
                invalid = True
                _record_violation(
                    ctx,
                    scenario_id="gates",
                    code="EMPTY_GATE_EVIDENCE",
                    source=side_label,
                    message=(
                        f"EMPTY_GATE_EVIDENCE ({side_label}): gates.cases is empty "
                        "(PASS 0/0 is forbidden under strict_evidence)."
                    ),
                )

        return invalid

    cand_gate_invalid = _validate_side_gates("candidate", candidate)
    if incumbent is not None:
        _validate_side_gates("incumbent", incumbent)
        if pol.strict_evidence and pol.require_gates_pass:
            inc_failed_objs = [c for c in incumbent.gates.cases if not c.passed]
            if inc_failed_objs or not incumbent.gates.passed:
                ctx.any_regression = True
                inc_detail = (
                    ", ".join(c.case_id for c in inc_failed_objs)
                    if inc_failed_objs
                    else ", ".join(incumbent.gates.failed_case_ids) or "gates.passed=False"
                )
                ctx.reasons.append(f"Incumbent correctness/APC gate failed: {inc_detail}")

    failed_case_objs = [c for c in candidate.gates.cases if not c.passed]
    ctx.gates_effectively_passed = (
        candidate.gates.passed and not failed_case_objs and not cand_gate_invalid
    )
    if failed_case_objs:
        ctx.any_regression = True
        detail = ", ".join(
            f"{c.case_id} ({c.reason})" if c.reason else c.case_id for c in failed_case_objs
        )
        ctx.reasons.append(f"Gate failed: {detail}")
    elif pol.require_gates_pass and not candidate.gates.passed:
        ctx.reasons.append(
            f"Correctness/APC gate failed: {', '.join(candidate.gates.failed_case_ids)}"
        )

    if pol.reject_telemetry_anomalies and ctx.cand_anomalies:
        ctx.any_regression = True
        codes = ", ".join(f"{a.scenario_id}:{a.code}" for a in ctx.cand_anomalies)
        ctx.reasons.append(f"Candidate telemetry anomaly detected ({codes})")


# ---------------------------------------------------------------------------
# Stage 5: Performance comparison using Stage-2 verified/recomputed metrics
# ---------------------------------------------------------------------------


def _stage_performance_comparison(ctx: _VerdictContext) -> None:
    """Compute per-scenario deltas, weighted TPS/Goodput gains, latency & overlap regressions."""
    pol = ctx.policy
    candidate = ctx.candidate
    incumbent = ctx.incumbent
    inc_map = ctx.inc_map
    comp_map = ctx.comp_map
    trusted_map = ctx.trusted_map
    weights = ctx.weights

    weighted_gain_num = 0.0
    weighted_gain_den = 0.0
    weighted_gp_num = 0.0
    weighted_gp_den = 0.0

    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        comp = comp_map.get(sc.scenario_id)
        trusted_spec = trusted_map.get(sc.scenario_id)
        cand_bad = sc.scenario_id in ctx.cand_bad_sids
        inc_bad = sc.scenario_id in ctx.inc_bad_sids
        comp_bad = sc.scenario_id in ctx.comp_bad_sids

        cand_tps_verified = ctx.verified_cand_tps.get(sc.scenario_id, sc.output_tps)
        inc_tps_verified = (
            ctx.verified_inc_tps.get(sc.scenario_id, inc.output_tps) if inc is not None else None
        )
        cand_gp_qps_verified = (
            ctx.verified_cand_gp_qps.get(sc.scenario_id, sc.goodput.goodput_qps)
            if sc.goodput is not None
            else None
        )
        inc_gp_qps_verified = (
            ctx.verified_inc_gp_qps.get(sc.scenario_id, inc.goodput.goodput_qps)
            if (inc is not None and inc.goodput is not None)
            else None
        )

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
        inc_tps_pct = (
            _pct_change(cand_tps_verified, inc_tps_verified)
            if cand_tps_verified is not None
            else None
        )
        inc_gp_pct = (
            _pct_change(cand_gp_qps_verified, inc_gp_qps_verified)
            if (cand_gp_qps_verified is not None and inc_gp_qps_verified is not None)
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
        comp_tps_pct = (
            _pct_change(cand_tps_verified, comp.output_tps if comp else None)
            if cand_tps_verified is not None
            else None
        )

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
            ctx.warnings.append(ov_msg)
            ctx.all_anomalies.append(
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

        if math.isfinite(sc.completion_rate) and sc.completion_rate < pol.min_completion_rate:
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
            assert cand_gp_qps_verified is not None and inc_gp_qps_verified is not None
            reg_reasons.append(
                f"Goodput QPS regressed {inc_gp_pct:+.2f}% "
                f"({inc_gp_qps_verified:.3f} -> {cand_gp_qps_verified:.3f} qps, "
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
            ctx.any_regression = True
            ctx.reasons.append(f"{sc.scenario_id}: {'; '.join(reg_reasons)}")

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

        ctx.deltas.append(
            ScenarioDelta(
                scenario_id=sc.scenario_id,
                title=sc.title,
                candidate_ttft_ms=sc.ttft_mean_ms,
                candidate_tpot_ms=sc.tpot_mean_ms,
                candidate_itl_p99_ms=sc.itl_p99_ms,
                candidate_sse_gap_p99_ms=sc.sse_gap_p99_ms,
                candidate_sse_gap_max_ms=sc.sse_gap_max_ms,
                candidate_tps=cand_tps_verified if cand_tps_verified is not None else 0.0,
                candidate_goodput_qps=cand_gp_qps_verified,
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
                incumbent_tps=inc_tps_verified,
                incumbent_goodput_qps=inc_gp_qps_verified,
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

    ctx.weighted_tps_gain = (
        round(weighted_gain_num / weighted_gain_den, 2) if weighted_gain_den > 0.0 else None
    )
    ctx.weighted_goodput_gain = (
        round(weighted_gp_num / weighted_gp_den, 2) if weighted_gp_den > 0.0 else None
    )

    # Receipt-level Goodput fallback ONLY when there are no scenarios.
    if ctx.weighted_goodput_gain is None and not candidate.scenarios and candidate.goodput is not None:
        if (
            pol.min_slo_pass_rate is not None
            and candidate.goodput.slo_pass_rate < pol.min_slo_pass_rate
        ):
            ctx.any_regression = True
            ctx.reasons.append(
                f"receipt goodput: SLO pass rate={candidate.goodput.slo_pass_rate:.3f} "
                f"< {pol.min_slo_pass_rate:.3f}"
            )
        if incumbent is not None and incumbent.goodput is not None:
            ctx.weighted_goodput_gain = _pct_change(
                candidate.goodput.goodput_qps, incumbent.goodput.goodput_qps
            )
            if (
                ctx.weighted_goodput_gain is not None
                and pol.max_goodput_regression_pct is not None
                and ctx.weighted_goodput_gain < -pol.max_goodput_regression_pct
            ):
                ctx.any_regression = True
                ctx.reasons.append(
                    f"receipt goodput: Goodput QPS regressed {ctx.weighted_goodput_gain:+.2f}% "
                    f"({incumbent.goodput.goodput_qps:.3f} -> {candidate.goodput.goodput_qps:.3f} qps, "
                    f"limit -{pol.max_goodput_regression_pct:.1f}%)"
                )

    # Agent-Trace Strict SLO Goodput comparison when receipts carry `agent_trace`.
    cand_at = candidate.agent_trace
    inc_at = incumbent.agent_trace if incumbent is not None else None
    if cand_at is not None:
        if cand_at.total_turns > 0:
            turn_completion = cand_at.completed_turns / float(cand_at.total_turns)
            if turn_completion < pol.min_completion_rate:
                ctx.any_regression = True
                ctx.reasons.append(
                    f"agent_trace: turn completion_rate={turn_completion:.3f} < {pol.min_completion_rate:.3f}"
                )
        if inc_at is not None:
            ctx.agent_goodput_gain = _pct_change(
                cand_at.goodput_output_tps, inc_at.goodput_output_tps
            )
            if (
                ctx.agent_goodput_gain is not None
                and pol.max_goodput_regression_pct is not None
                and ctx.agent_goodput_gain < -pol.max_goodput_regression_pct
            ):
                ctx.any_regression = True
                ctx.reasons.append(
                    f"agent_trace: strict-SLO goodput regressed {ctx.agent_goodput_gain:+.2f}% "
                    f"(limit -{pol.max_goodput_regression_pct:.1f}%)"
                )
            lost_kv_delta_pp = (
                cand_at.lost_kv_reuse_ratio - inc_at.lost_kv_reuse_ratio
            ) * 100.0
            if lost_kv_delta_pp > pol.max_lost_kv_reuse_regression_pct:
                ctx.any_regression = True
                ctx.reasons.append(
                    f"agent_trace: lost_kv_reuse_ratio increased +{lost_kv_delta_pp:.2f}pp "
                    f"({inc_at.lost_kv_reuse_ratio * 100:.1f}% -> {cand_at.lost_kv_reuse_ratio * 100:.1f}%, "
                    f"limit +{pol.max_lost_kv_reuse_regression_pct:.1f}pp)"
                )


# ---------------------------------------------------------------------------
# Stage 6: Deterministic final admission decision
# ---------------------------------------------------------------------------


def _stage_admission_decision(ctx: _VerdictContext) -> ComparisonVerdict:
    """Produce deterministic final ACCEPTED / REJECTED / INCONCLUSIVE verdict."""
    pol = ctx.policy
    candidate = ctx.candidate
    primary_gain = (
        ctx.weighted_tps_gain if ctx.weighted_tps_gain is not None else ctx.agent_goodput_gain
    )
    diag_or_ineligible = (
        candidate.receipt_kind == "diagnostic"
        or not candidate.certification_eligible
        or bool(candidate.fingerprint.extra_flags.get("diagnostic_only"))
    )

    if (pol.require_gates_pass and not ctx.gates_effectively_passed) or ctx.any_regression:
        status = VerdictStatus.REJECTED
    elif diag_or_ineligible:
        status = VerdictStatus.INCONCLUSIVE
        block_detail = (
            "; ".join(candidate.certification_block_reasons)
            if candidate.certification_block_reasons
            else f"receipt_kind={candidate.receipt_kind}"
        )
        ctx.reasons.append(f"Receipt is not eligible for certification ({block_detail}).")
    elif ctx.incumbent is None:
        if candidate.receipt_kind == "measurement":
            status = VerdictStatus.INCONCLUSIVE
            ctx.reasons.append(
                "Measurement receipt requires a matched incumbent baseline for certification."
            )
        else:
            status = VerdictStatus.ACCEPTED if ctx.gates_effectively_passed else VerdictStatus.REJECTED
            if not ctx.reasons:
                ctx.reasons.append(
                    "Gates passed; no incumbent provided for relative regression check."
                )
    elif primary_gain is None:
        status = VerdictStatus.INCONCLUSIVE
        ctx.reasons.append(
            "No overlapping scenarios or agent-trace metrics between candidate and incumbent."
        )
    elif primary_gain >= pol.min_weighted_tps_gain_pct:
        status = VerdictStatus.ACCEPTED
        metric_name = "Weighted TPS" if ctx.weighted_tps_gain is not None else "Agent-Trace goodput"
        ctx.reasons.append(
            f"{metric_name} gain {primary_gain:+.2f}% >= {pol.min_weighted_tps_gain_pct:.1f}% "
            "with zero regressions and 100% gate pass."
        )
    else:
        status = VerdictStatus.REJECTED
        metric_name = "Weighted TPS" if ctx.weighted_tps_gain is not None else "Agent-Trace goodput"
        ctx.reasons.append(
            f"{metric_name} gain {primary_gain:+.2f}% < {pol.min_weighted_tps_gain_pct:.1f}%."
        )

    return ComparisonVerdict(
        status=status,
        weighted_tps_gain_pct=ctx.weighted_tps_gain,
        weighted_goodput_gain_pct=ctx.weighted_goodput_gain,
        agent_trace_goodput_gain_pct=ctx.agent_goodput_gain,
        gates_passed=ctx.gates_effectively_passed,
        render_fingerprint_mismatch=ctx.rf_mismatch,
        reasons=ctx.reasons,
        warnings=ctx.warnings,
        cold_jit_warnings=list(candidate.cold_jit_findings),
        telemetry_anomalies=ctx.all_anomalies,
        deltas=ctx.deltas,
    )


def evaluate_verdict(
    candidate: ReceiptV1,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
    policy: RegressionPolicy | None = None,
    scenario_weights: dict[str, float] | None = None,
    trusted_suite: SuiteSpec | None = None,
    effective_slo_override: SloSpec | None = None,
) -> ComparisonVerdict:
    """Compare candidate against incumbent & optional competitor via a 6-stage verdict pipeline.

    Stages execute strictly in order so evidence validity and trusted contracts are proved
    BEFORE any gain or admission decision is computed:
      1. ``_stage_receipt_validation``: duplicate scenarios, finite metrics, structural counts
      2. ``_stage_evidence_consistency``: recompute TPS, Goodput QPS, completion/error rate (both sides)
      3. ``_stage_trusted_contract_validation``: suite identity, trusted effective SLO, completeness, weights, samples
      4. ``_stage_correctness_gates``: fail-stop gates, telemetry anomalies, rf1 parity
      5. ``_stage_performance_comparison``: deltas, gains, regressions, concurrency overlap (verified metrics)
      6. ``_stage_admission_decision``: deterministic ACCEPTED / REJECTED / INCONCLUSIVE verdict
    """
    ctx = _VerdictContext(
        candidate=candidate,
        incumbent=incumbent,
        competitor=competitor,
        policy=policy or RegressionPolicy(),
        weights=dict(scenario_weights or {}),
        trusted_suite=trusted_suite,
        effective_slo_override=effective_slo_override,
        inc_map=incumbent.scenario_map() if incumbent is not None else {},
        comp_map=competitor.scenario_map() if competitor is not None else {},
        trusted_map=(
            {s.scenario_id: s for s in trusted_suite.scenarios}
            if trusted_suite is not None
            else {}
        ),
    )
    _stage_receipt_validation(ctx)
    _stage_evidence_consistency(ctx)
    _stage_trusted_contract_validation(ctx)
    _stage_correctness_gates(ctx)
    _stage_performance_comparison(ctx)
    return _stage_admission_decision(ctx)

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
        f"- **Gates**: {'PASS' if verdict.gates_passed else 'FAIL'} "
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
