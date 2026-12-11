"""Second-order ledger distillation: regression radar, TP scaling audit, regime map, failure clusters."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evalith.compare import detect_telemetry_anomalies
from evalith.privacy import sanitize_text
from evalith.schema import ReceiptV1, TelemetryAnomaly


class LongitudinalRegression(BaseModel):
    """Detected regression between consecutive versions on the same hardware/TP/scenario."""

    engine: str
    hardware: str
    tp_size: int
    scenario_id: str
    prev_version: str
    curr_version: str
    prev_tps: float
    curr_tps: float
    tps_change_pct: float
    prev_ttft_ms: float
    curr_ttft_ms: float
    ttft_change_pct: float
    severity: Literal["WARNING", "CRITICAL"]


class ScalingAnomaly(BaseModel):
    """Cross-TP scaling anomaly where higher TP fails to scale or runs slower than lower TP."""

    engine: str
    version: str
    hardware: str
    scenario_id: str
    low_tp: int
    high_tp: int
    low_tps: float
    high_tps: float
    low_ttft_ms: float
    high_ttft_ms: float
    tps_speedup: float
    ttft_speedup: float
    scaling_efficiency: float
    reason: str


class RegimeEntry(BaseModel):
    """Latest target-engine vs competitor comparison for one (hardware, tp, scenario) regime."""

    hardware: str
    tp_size: int
    scenario_id: str
    title: str
    target_version: str
    target_tps: float
    target_ttft_ms: float
    target_itl_p99_ms: float = 0.0
    competitor_version: str
    competitor_tps: float
    competitor_ttft_ms: float
    competitor_itl_p99_ms: float = 0.0
    tps_gap_pct: float
    ttft_gap_pct: float | None = None
    telemetry_anomalous: bool = False
    status: Literal["DOMINANT", "WINNING", "CONTESTED", "LAGGING"]
    roi_priority_score: float


class DecodeStallAlert(BaseModel):
    """High-tail ITL p99 decode stall surfaced from streaming latency distributions."""

    engine: str
    version: str
    hardware: str
    tp_size: int
    scenario_id: str
    tpot_mean_ms: float
    itl_p99_ms: float
    stall_ratio: float
    severity: Literal["WARNING", "CRITICAL"]


class FailureCluster(BaseModel):
    """Clustered historical gate or JIT failure mode for ratchet prioritization."""

    signature: str
    occurrences: int
    affected_versions: list[str] = Field(default_factory=list)
    recommended_ratchet: str


class AnalysisReportV1(BaseModel):
    """Second-order analytical distillation across an entire Receipt v1 ledger."""

    schema_version: Literal["evalith.analysis.v1"] = "evalith.analysis.v1"
    total_receipts: int
    engines_seen: list[str] = Field(default_factory=list)
    longitudinal_regressions: list[LongitudinalRegression] = Field(default_factory=list)
    scaling_anomalies: list[ScalingAnomaly] = Field(default_factory=list)
    regime_map: list[RegimeEntry] = Field(default_factory=list)
    top_roi_targets: list[RegimeEntry] = Field(default_factory=list)
    decode_stall_alerts: list[DecodeStallAlert] = Field(default_factory=list)
    telemetry_anomalies: list[TelemetryAnomaly] = Field(default_factory=list)
    failure_clusters: list[FailureCluster] = Field(default_factory=list)


def load_ledger(path: Path) -> list[ReceiptV1]:
    """Load ReceiptV1 records from a JSONL ledger file or a directory of JSON receipts."""
    receipts: list[ReceiptV1] = []
    if path.is_dir():
        for file_p in sorted(path.glob("*.json")):
            receipts.append(ReceiptV1.model_validate_json(file_p.read_text(encoding="utf-8")))
        return receipts
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        import json

        for item in json.loads(raw):
            receipts.append(ReceiptV1.model_validate(item))
        return receipts
    for line in raw.splitlines():
        s = line.strip()
        if s:
            receipts.append(ReceiptV1.model_validate_json(s))
    return receipts


def analyze_ledger(
    receipts: list[ReceiptV1],
    *,
    target_engine: str = "zstep",
    competitor_engine: str = "vllm",
    tps_regression_threshold_pct: float = 5.0,
    ttft_regression_threshold_pct: float = 15.0,
    min_scaling_efficiency: float = 0.55,
) -> AnalysisReportV1:
    """Distill longitudinal regressions, TP scaling anomalies, regime ROI map, and failure clusters."""
    ordered = sorted(receipts, key=lambda r: (r.created_at_utc, r.run_id))
    engines = sorted({r.fingerprint.engine for r in ordered})

    regressions = _detect_longitudinal_regressions(
        ordered,
        tps_threshold=tps_regression_threshold_pct,
        ttft_threshold=ttft_regression_threshold_pct,
    )
    anomalies = _detect_scaling_anomalies(ordered, min_efficiency=min_scaling_efficiency)
    regime_map = _build_regime_map(
        ordered, target_engine=target_engine, competitor_engine=competitor_engine
    )
    top_roi = sorted(regime_map, key=lambda e: e.roi_priority_score, reverse=True)[:5]
    stall_alerts = _detect_decode_stalls(ordered)
    telem_anoms = _collect_telemetry_anomalies(ordered)
    clusters = _cluster_failures(ordered)

    return AnalysisReportV1(
        total_receipts=len(ordered),
        engines_seen=engines,
        longitudinal_regressions=regressions,
        scaling_anomalies=anomalies,
        regime_map=regime_map,
        top_roi_targets=top_roi,
        decode_stall_alerts=stall_alerts,
        telemetry_anomalies=telem_anoms,
        failure_clusters=clusters,
    )


def _detect_longitudinal_regressions(
    ordered: list[ReceiptV1],
    *,
    tps_threshold: float,
    ttft_threshold: float,
) -> list[LongitudinalRegression]:
    by_track: dict[tuple[str, str, int, str], list[tuple[str, float, float]]] = defaultdict(list)
    for rec in ordered:
        if not rec.gates.passed:
            continue
        fp = rec.fingerprint
        for sc in rec.scenarios:
            key = (fp.engine, fp.hardware, fp.tp_size, sc.scenario_id)
            by_track[key].append((fp.version, sc.output_tps, sc.ttft_mean_ms))

    out: list[LongitudinalRegression] = []
    for (eng, hw, tp, sid), points in sorted(by_track.items()):
        for idx in range(1, len(points)):
            pv, ptps, pttft = points[idx - 1]
            cv, ctps, cttft = points[idx]
            if pv == cv or ptps <= 0.0 or pttft <= 0.0:
                continue
            tps_pct = round(((ctps - ptps) / ptps) * 100.0, 2)
            ttft_pct = round(((cttft - pttft) / pttft) * 100.0, 2)
            if tps_pct <= -tps_threshold or ttft_pct >= ttft_threshold:
                sev: Literal["WARNING", "CRITICAL"] = (
                    "CRITICAL" if (tps_pct <= -15.0 or ttft_pct >= 30.0) else "WARNING"
                )
                out.append(
                    LongitudinalRegression(
                        engine=eng,
                        hardware=hw,
                        tp_size=tp,
                        scenario_id=sid,
                        prev_version=pv,
                        curr_version=cv,
                        prev_tps=ptps,
                        curr_tps=ctps,
                        tps_change_pct=tps_pct,
                        prev_ttft_ms=pttft,
                        curr_ttft_ms=cttft,
                        ttft_change_pct=ttft_pct,
                        severity=sev,
                    )
                )
    return out


def _detect_scaling_anomalies(
    ordered: list[ReceiptV1],
    *,
    min_efficiency: float,
) -> list[ScalingAnomaly]:
    # Keep latest passing receipt per (engine, version, hardware, tp_size)
    latest: dict[tuple[str, str, str, int], ReceiptV1] = {}
    for rec in ordered:
        if not rec.gates.passed:
            continue
        fp = rec.fingerprint
        latest[(fp.engine, fp.version, fp.hardware, fp.tp_size)] = rec

    by_ver: dict[tuple[str, str, str], list[tuple[int, ReceiptV1]]] = defaultdict(list)
    for (eng, ver, hw, tp), rec in latest.items():
        by_ver[(eng, ver, hw)].append((tp, rec))

    anomalies: list[ScalingAnomaly] = []
    for (eng, ver, hw), tp_recs in sorted(by_ver.items()):
        tp_recs.sort(key=lambda pair: pair[0])
        for i in range(len(tp_recs) - 1):
            low_tp, low_rec = tp_recs[i]
            high_tp, high_rec = tp_recs[i + 1]
            if high_tp <= low_tp:
                continue
            tp_ratio = high_tp / low_tp
            low_map = low_rec.scenario_map()
            for sid, hi_sc in sorted(high_rec.scenario_map().items()):
                lo_sc = low_map.get(sid)
                if lo_sc is None or lo_sc.output_tps <= 0.0 or hi_sc.ttft_mean_ms <= 0.0:
                    continue
                tps_sp = hi_sc.output_tps / lo_sc.output_tps
                ttft_sp = lo_sc.ttft_mean_ms / hi_sc.ttft_mean_ms
                eff = tps_sp / tp_ratio
                reasons: list[str] = []
                if ttft_sp < 1.0:
                    reasons.append(
                        f"TTFT regressed at TP={high_tp} ({hi_sc.ttft_mean_ms:.1f}ms vs TP={low_tp} {lo_sc.ttft_mean_ms:.1f}ms)"
                    )
                if tps_sp < 1.0:
                    reasons.append(
                        f"TPS regressed at TP={high_tp} ({hi_sc.output_tps:.1f} vs TP={low_tp} {lo_sc.output_tps:.1f})"
                    )
                elif eff < min_efficiency:
                    reasons.append(
                        f"TPS scaling efficiency {eff:.2f} < {min_efficiency:.2f} for {low_tp}->{high_tp} GPUs"
                    )
                if reasons:
                    anomalies.append(
                        ScalingAnomaly(
                            engine=eng,
                            version=ver,
                            hardware=hw,
                            scenario_id=sid,
                            low_tp=low_tp,
                            high_tp=high_tp,
                            low_tps=lo_sc.output_tps,
                            high_tps=hi_sc.output_tps,
                            low_ttft_ms=lo_sc.ttft_mean_ms,
                            high_ttft_ms=hi_sc.ttft_mean_ms,
                            tps_speedup=round(tps_sp, 2),
                            ttft_speedup=round(ttft_sp, 2),
                            scaling_efficiency=round(eff, 2),
                            reason="; ".join(reasons),
                        )
                    )
    return anomalies


def _build_regime_map(
    ordered: list[ReceiptV1],
    *,
    target_engine: str,
    competitor_engine: str,
) -> list[RegimeEntry]:
    latest_target: dict[tuple[str, int], ReceiptV1] = {}
    latest_comp: dict[tuple[str, int], ReceiptV1] = {}
    for rec in ordered:
        if not rec.gates.passed:
            continue
        fp = rec.fingerprint
        key = (fp.hardware, fp.tp_size)
        if fp.engine.lower() == target_engine.lower():
            latest_target[key] = rec
        elif fp.engine.lower() == competitor_engine.lower():
            latest_comp[key] = rec

    entries: list[RegimeEntry] = []
    for (hw, tp), t_rec in sorted(latest_target.items()):
        c_rec = latest_comp.get((hw, tp))
        if c_rec is None:
            continue
        c_map = c_rec.scenario_map()
        t_bad_sids = {a.scenario_id for a in detect_telemetry_anomalies(t_rec.scenarios, source="candidate")}
        c_bad_sids = {a.scenario_id for a in detect_telemetry_anomalies(c_rec.scenarios, source="competitor")}
        for t_sc in t_rec.scenarios:
            c_sc = c_map.get(t_sc.scenario_id)
            if c_sc is None or c_sc.output_tps <= 0.0 or c_sc.ttft_mean_ms <= 0.0:
                continue
            anom = (t_sc.scenario_id in t_bad_sids) or (t_sc.scenario_id in c_bad_sids)
            tps_gap = round(((t_sc.output_tps - c_sc.output_tps) / c_sc.output_tps) * 100.0, 2)
            ttft_gap: float | None = (
                None
                if anom
                else round(((t_sc.ttft_mean_ms - c_sc.ttft_mean_ms) / c_sc.ttft_mean_ms) * 100.0, 2)
            )
            if tps_gap >= 15.0:
                status: Literal["DOMINANT", "WINNING", "CONTESTED", "LAGGING"] = "DOMINANT"
            elif tps_gap >= 3.0:
                status = "WINNING"
            elif tps_gap >= -3.0:
                status = "CONTESTED"
            else:
                status = "LAGGING"
            # Higher ROI score = bigger deficit (or smaller lead) on TPS & valid TTFT.
            ttft_term = max(0.0, (ttft_gap or 0.0) * 0.5)
            roi_score = round(max(0.0, 20.0 - tps_gap) + ttft_term, 2)
            entries.append(
                RegimeEntry(
                    hardware=hw,
                    tp_size=tp,
                    scenario_id=t_sc.scenario_id,
                    title=t_sc.title,
                    target_version=t_rec.fingerprint.version,
                    target_tps=t_sc.output_tps,
                    target_ttft_ms=t_sc.ttft_mean_ms,
                    target_itl_p99_ms=t_sc.itl_p99_ms,
                    competitor_version=c_rec.fingerprint.version,
                    competitor_tps=c_sc.output_tps,
                    competitor_ttft_ms=c_sc.ttft_mean_ms,
                    competitor_itl_p99_ms=c_sc.itl_p99_ms,
                    tps_gap_pct=tps_gap,
                    ttft_gap_pct=ttft_gap,
                    telemetry_anomalous=anom,
                    status=status,
                    roi_priority_score=roi_score,
                )
            )
    return entries


def _detect_decode_stalls(
    ordered: list[ReceiptV1],
    *,
    warning_itl_ms: float = 250.0,
    critical_itl_ms: float = 750.0,
) -> list[DecodeStallAlert]:
    latest: dict[tuple[str, str, int], ReceiptV1] = {}
    for rec in ordered:
        if not rec.scenarios:
            continue
        fp = rec.fingerprint
        latest[(fp.engine, fp.hardware, fp.tp_size)] = rec

    alerts: list[DecodeStallAlert] = []
    for rec in latest.values():
        bad_sids = {a.scenario_id for a in detect_telemetry_anomalies(rec.scenarios)}
        fp = rec.fingerprint
        for sc in rec.scenarios:
            if sc.scenario_id in bad_sids or sc.itl_p99_ms < warning_itl_ms:
                continue
            ratio = round(sc.itl_p99_ms / max(sc.tpot_mean_ms, 0.1), 1)
            sev: Literal["WARNING", "CRITICAL"] = (
                "CRITICAL" if sc.itl_p99_ms >= critical_itl_ms else "WARNING"
            )
            alerts.append(
                DecodeStallAlert(
                    engine=fp.engine,
                    version=fp.version,
                    hardware=fp.hardware,
                    tp_size=fp.tp_size,
                    scenario_id=sc.scenario_id,
                    tpot_mean_ms=sc.tpot_mean_ms,
                    itl_p99_ms=sc.itl_p99_ms,
                    stall_ratio=ratio,
                    severity=sev,
                )
            )
    alerts.sort(key=lambda a: a.itl_p99_ms, reverse=True)
    return alerts


def _collect_telemetry_anomalies(ordered: list[ReceiptV1]) -> list[TelemetryAnomaly]:
    found: list[TelemetryAnomaly] = []
    for rec in ordered:
        found.extend(detect_telemetry_anomalies(rec.scenarios, source="candidate"))
    return found


def _cluster_failures(ordered: list[ReceiptV1]) -> list[FailureCluster]:
    counts: Counter[str] = Counter()
    versions_by_sig: dict[str, set[str]] = defaultdict(set)

    for rec in ordered:
        ver = f"{rec.fingerprint.engine}:{rec.fingerprint.version}"
        for fid in rec.gates.failed_case_ids:
            sig = f"gate:{fid}"
            counts[sig] += 1
            versions_by_sig[sig].add(ver)
        if rec.logprob_drift is not None and not rec.logprob_drift.passed:
            sig = "probe:logprob_drift"
            counts[sig] += 1
            versions_by_sig[sig].add(ver)
        for jit in rec.cold_jit_findings:
            sig = f"cold_jit:{jit.scenario_id}"
            counts[sig] += 1
            versions_by_sig[sig].add(ver)
        for anom in detect_telemetry_anomalies(rec.scenarios):
            sig = f"telemetry:{anom.code}"
            counts[sig] += 1
            versions_by_sig[sig].add(ver)

    recommendations = {
        "gate:needle_4k_repeated_cold": "Audit numerical stability on correlated keys (forbid Neumann powers / check FP32 accumulation).",
        "gate:misaligned_concurrent_apc": "Verify arbitrary non-64-aligned APC checkpoint save/restore kernels and avoid scalar fallbacks.",
        "probe:logprob_drift": "Check quantization scale calibration or fused kernel rounding drift vs BF16 reference.",
        "telemetry:TPOT_NEAR_ZERO": "Verify SSE streaming parser covers engine delta keys (e.g., reasoning/reasoning_content) and disable response buffering.",
        "telemetry:TTFT_DOMINATES_WALL": "Verify streaming first-token timestamps are not delayed until completion.",
    }
    clusters: list[FailureCluster] = []
    for sig, cnt in counts.most_common():
        rec_hint = recommendations.get(
            sig,
            (
                "Add startup warmup coverage for this shape/batch size to eliminate cold JIT spikes."
                if sig.startswith("cold_jit:")
                else "Promote failing case into permanent pre-merge regression gate."
            ),
        )
        clusters.append(
            FailureCluster(
                signature=sig,
                occurrences=cnt,
                affected_versions=sorted(versions_by_sig[sig]),
                recommended_ratchet=rec_hint,
            )
        )
    return clusters


def render_analysis_markdown(report: AnalysisReportV1) -> str:
    """Render sanitized second-order Markdown summary of ledger distillations."""
    lines: list[str] = [
        "### Evalith Second-Order Ledger Analysis",
        "",
        f"- **Receipts Analyzed**: `{report.total_receipts}` | **Engines**: `{', '.join(report.engines_seen) or 'none'}`",
        f"- **Longitudinal Regressions**: `{len(report.longitudinal_regressions)}` | "
        f"**TP Scaling Anomalies**: `{len(report.scaling_anomalies)}` | "
        f"**Decode Stall Alerts**: `{len(report.decode_stall_alerts)}` | "
        f"**Telemetry Anomalies**: `{len(report.telemetry_anomalies)}` | "
        f"**Failure Clusters**: `{len(report.failure_clusters)}`",
    ]

    if report.longitudinal_regressions:
        lines.extend(
            [
                "",
                "#### 1. Longitudinal Version Regressions",
                "| Severity | Engine / HW / TP | Scenario | Version | TPS Delta | TTFT Delta |",
                "|---|---|---|---|---|---|",
            ]
        )
        for r in report.longitudinal_regressions:
            lines.append(
                f"| **{r.severity}** | `{r.engine}` / `{r.hardware}` / `TP={r.tp_size}` | `{r.scenario_id}` | "
                f"`{r.prev_version} -> {r.curr_version}` | `{r.tps_change_pct:+.1f}%` | `{r.ttft_change_pct:+.1f}%` |"
            )

    if report.scaling_anomalies:
        lines.extend(
            [
                "",
                "#### 2. Cross-TP Scaling Anomalies",
                "| Engine / Version / HW | Scenario | TP | TPS Speedup | TTFT Speedup | Eff | Detail |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for a in report.scaling_anomalies:
            lines.append(
                f"| `{a.engine} {a.version}` / `{a.hardware}` | `{a.scenario_id}` | `{a.low_tp}->{a.high_tp}` | "
                f"`{a.tps_speedup:.2f}x` | `{a.ttft_speedup:.2f}x` | `{a.scaling_efficiency:.2f}` | {a.reason} |"
            )

    if report.top_roi_targets:
        lines.extend(
            [
                "",
                "#### 3. Top Next-Round Optimization Targets (vs Competitor)",
                "| HW / TP | Scenario | Status | Target vs Competitor TPS | TTFT Gap | ROI Score |",
                "|---|---|---|---|---|---|",
            ]
        )
        for t in report.top_roi_targets:
            ttft_cell = (
                "`N/A (anomalous)`" if t.ttft_gap_pct is None else f"`{t.ttft_gap_pct:+.1f}%`"
            )
            lines.append(
                f"| `{t.hardware}` / `TP={t.tp_size}` | {t.title} | **{t.status}** | "
                f"`{t.target_tps:.1f}` vs `{t.competitor_tps:.1f}` (`{t.tps_gap_pct:+.1f}%`) | "
                f"{ttft_cell} | `{t.roi_priority_score:.1f}` |"
            )

    if report.decode_stall_alerts:
        lines.extend(
            [
                "",
                "#### 4. High-Tail Decode Stall Alerts (`ITL p99`)",
                "| Severity | Engine / Version / HW / TP | Scenario | TPOT Mean | ITL p99 | Stall Ratio |",
                "|---|---|---|---|---|---|",
            ]
        )
        for s in report.decode_stall_alerts:
            lines.append(
                f"| **{s.severity}** | `{s.engine} {s.version}` / `{s.hardware}` / `TP={s.tp_size}` | "
                f"`{s.scenario_id}` | `{s.tpot_mean_ms:.2f} ms` | **`{s.itl_p99_ms:.1f} ms`** | `{s.stall_ratio:.1f}x` |"
            )

    if report.failure_clusters:
        lines.extend(
            [
                "",
                "#### 5. Failure Pattern Clusters & Ratchets",
                "| Signature | Count | Versions | Recommended Ratchet |",
                "|---|---|---|---|",
            ]
        )
        for c in report.failure_clusters:
            lines.append(
                f"| `{c.signature}` | `{c.occurrences}` | `{', '.join(c.affected_versions)}` | {c.recommended_ratchet} |"
            )

    return sanitize_text("\n".join(lines) + "\n")
