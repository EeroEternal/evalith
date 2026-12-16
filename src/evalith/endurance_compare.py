"""AB/BA comparison and admission adjudication for APC endurance benchmark runs.

Core rules:
- Compares candidate vs approved incumbent across repeated AB/BA paired runs under matched budgets.
- Keeps ``tool_use`` and ``synthetic_replay`` strictly separated; never merges them.
- Reports cold TTFT and warm TTFT (p50/p95/p99) completely independently and explicitly flags
  faster cold TTFT paired with worse warm tails (the zstep#310 anti-pattern).
- Rejects correctness/gate failures, resource budget violations, and warm-tail regressions.
- Marks insufficient samples, missing AB/BA ordering, or incompatible budgets INCONCLUSIVE.
- Diagnostic runs can NEVER certify ACCEPTED.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalith.endurance import (
    PHASE_ORDER,
    EnduranceReportV1,
    SeriesEnduranceResult,
    compute_report_content_sha256,
    compute_report_integrity_sha256,
)
from evalith.privacy import sanitize_text
from evalith.schema import EVALITH_VERSION, EngineFingerprint, VerdictStatus


class EnduranceComparisonPolicy(BaseModel):
    """Predeclared admission thresholds, sample minimums, and budget-matching rules."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min_ab_ba_pairs: int = Field(default=2, ge=1)
    require_ab_ba_order: bool = True
    min_warm_samples_per_run: int = Field(default=20, ge=1)
    min_cold_samples_per_run: int = Field(default=2, ge=1)

    max_warm_ttft_p50_regression_pct: float = Field(default=5.0, ge=0.0)
    max_warm_ttft_p95_regression_pct: float = Field(default=10.0, ge=0.0)
    max_warm_ttft_p99_regression_pct: float = Field(default=15.0, ge=0.0)
    max_tpot_p95_regression_pct: float = Field(default=5.0, ge=0.0)
    max_task_completion_p95_regression_pct: float = Field(default=5.0, ge=0.0)
    max_goodput_regression_pct: float = Field(default=3.0, ge=0.0)
    max_window_drift_regression_pp: float = Field(default=5.0, ge=0.0)

    max_timeout_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_failed_task_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    max_gpu_memory_mb: float | None = Field(default=None, gt=0.0)

    min_goodput_gain_pct: float = Field(default=1.0, ge=0.0)
    min_warm_ttft_improvement_pct: float = Field(default=2.0, ge=0.0)

    require_matched_budgets: bool = True
    require_matched_cache_state: bool = True
    verify_execution_order: bool = True
    require_serial_global_schedule: bool = True
    require_exercised_pressure: bool = False
    allow_diagnostic_certification: Literal[False] = False


class PairedEnduranceRun(BaseModel):
    """One paired incumbent/candidate run tagged with its AB or BA execution order."""

    order: Literal["AB", "BA"]
    candidate: EnduranceReportV1
    incumbent: EnduranceReportV1


class LatencyMetricDelta(BaseModel):
    """Independent p50/p95/p99 latency comparison between candidate and incumbent."""

    candidate_p50: float | None = None
    incumbent_p50: float | None = None
    delta_p50_pct: float | None = None
    candidate_p95: float | None = None
    incumbent_p95: float | None = None
    delta_p95_pct: float | None = None
    candidate_p99: float | None = None
    incumbent_p99: float | None = None
    delta_p99_pct: float | None = None


class PhaseComparisonDelta(BaseModel):
    """Per-phase cold vs warm comparison delta."""

    phase: str
    cold_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    warm_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    tpot_p95_delta_pct: float | None = None
    task_completion_p95_delta_pct: float | None = None
    goodput_delta_pct: float | None = None
    regressed: bool = False
    regression_reasons: list[str] = Field(default_factory=list)


class SeriesComparisonVerdict(BaseModel):
    """Comparison outcome for one isolated series (``tool_use`` or ``synthetic_replay``)."""

    series: Literal["tool_use", "synthetic_replay"]
    status: VerdictStatus
    diagnostic_blocked: bool = False
    pair_count: int = 0
    orders_observed: list[str] = Field(default_factory=list)
    cold_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    warm_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    tpot_p95_delta_pct: float | None = None
    task_completion_p95_delta_pct: float | None = None
    goodput_delta_pct: float | None = None
    cold_faster_warm_tail_worse: bool = False
    phase_deltas: list[PhaseComparisonDelta] = Field(default_factory=list)
    gate_or_resource_failures: list[str] = Field(default_factory=list)
    regression_reasons: list[str] = Field(default_factory=list)
    compatibility_issues: list[str] = Field(default_factory=list)
    insufficiency_issues: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class EnduranceComparisonVerdictV1(BaseModel):
    """Top-level AB/BA endurance verdict."""

    schema_version: Literal["evalith.endurance_verdict.v1"] = "evalith.endurance_verdict.v1"
    status: VerdictStatus
    policy: EnduranceComparisonPolicy
    series_verdicts: dict[str, SeriesComparisonVerdict] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class PairedEvidenceSummary(BaseModel):
    """Immutable provenance link for one paired AB/BA comparison run."""

    order: Literal["AB", "BA"]
    candidate_run_id: str
    candidate_content_sha256: str
    candidate_integrity_sha256: str = ""
    candidate_started_epoch_s: float = 0.0
    candidate_finished_epoch_s: float = 0.0
    incumbent_run_id: str
    incumbent_content_sha256: str
    incumbent_integrity_sha256: str = ""
    incumbent_started_epoch_s: float = 0.0
    incumbent_finished_epoch_s: float = 0.0
    workload_id: str
    schedule_sha256: str


def compute_policy_sha256(policy: EnduranceComparisonPolicy) -> str:
    """Canonical SHA-256 of an EnduranceComparisonPolicy."""
    raw = json.dumps(
        policy.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def compute_certification_sha256(cert: EnduranceCertificationReceiptV1) -> str:
    """Canonical SHA-256 of the complete certification evidence & verdict payload."""
    data = cert.model_dump(mode="json")
    data.pop("certification_sha256", None)
    data.pop("created_at_utc", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class EnduranceCertificationReceiptV1(BaseModel):
    """Auditable comparative certification receipt bound strictly to AB/BA pair evidence."""

    schema_version: Literal["evalith.endurance_certification.v1"] = (
        "evalith.endurance_certification.v1"
    )
    evalith_version: str = EVALITH_VERSION
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    receipt_kind: Literal["certification"] = "certification"
    status: VerdictStatus
    certification_eligible: bool
    policy_sha256: str
    certification_sha256: str = ""
    candidate_fingerprint: EngineFingerprint | None = None
    incumbent_fingerprint: EngineFingerprint | None = None
    ab_ba_evidence: list[PairedEvidenceSummary] = Field(default_factory=list)
    verdict: EnduranceComparisonVerdictV1

    @model_validator(mode="after")
    def _enforce_evidence_binding(self) -> EnduranceCertificationReceiptV1:
        expected_pol = compute_policy_sha256(self.verdict.policy)
        if self.policy_sha256 != expected_pol:
            raise ValueError(
                f"policy_sha256 mismatch ({self.policy_sha256} != {expected_pol})"
            )
        if self.status != self.verdict.status:
            raise ValueError(
                f"certification status ({self.status.value}) != verdict.status "
                f"({self.verdict.status.value})"
            )
        if self.certification_eligible and self.status != VerdictStatus.ACCEPTED:
            raise ValueError("certification_eligible=True requires status=ACCEPTED")
        if self.certification_sha256:
            expected_cert = compute_certification_sha256(self)
            if self.certification_sha256 != expected_cert:
                raise ValueError("certification_sha256 does not match certification payload")
        if self.status == VerdictStatus.ACCEPTED or self.certification_eligible:
            if self.candidate_fingerprint is None or self.incumbent_fingerprint is None:
                raise ValueError(
                    "ACCEPTED certification receipt requires candidate and incumbent fingerprints"
                )
            if len(self.ab_ba_evidence) < self.verdict.policy.min_ab_ba_pairs:
                raise ValueError(
                    f"ACCEPTED certification receipt requires >= "
                    f"{self.verdict.policy.min_ab_ba_pairs} paired evidence entries "
                    f"(got {len(self.ab_ba_evidence)})"
                )
            if self.verdict.policy.require_ab_ba_order:
                orders = [e.order for e in self.ab_ba_evidence]
                if orders.count("AB") == 0 or orders.count("AB") != orders.count("BA"):
                    raise ValueError(
                        f"ACCEPTED certification receipt requires balanced AB/BA evidence "
                        f"(got {orders})"
                    )
            run_ids = [
                rid
                for e in self.ab_ba_evidence
                for rid in (e.candidate_run_id, e.incumbent_run_id)
            ]
            if len(set(run_ids)) != len(run_ids):
                raise ValueError("ACCEPTED certification receipt contains duplicate run_ids")
            digests = [
                d
                for e in self.ab_ba_evidence
                for d in (e.candidate_content_sha256, e.incumbent_content_sha256)
            ]
            if len(set(digests)) != len(digests):
                raise ValueError(
                    "ACCEPTED certification receipt contains duplicate report content digests"
                )
        return self


def certify_endurance_runs(
    pairs: list[PairedEnduranceRun],
    *,
    policy: EnduranceComparisonPolicy | None = None,
) -> EnduranceCertificationReceiptV1:
    """Adjudicate AB/BA pairs and emit an evidence-bound EnduranceCertificationReceiptV1.

    Recomputes the comparison verdict internally from ``pairs`` and ``policy`` so a caller can
    never detach an ACCEPTED verdict from missing, forged, or mismatched evidence.
    """
    verdict = compare_endurance_runs(pairs, policy=policy)
    policy_sha = compute_policy_sha256(verdict.policy)
    evidence = [
        PairedEvidenceSummary(
            order=p.order,
            candidate_run_id=p.candidate.manifest.run_id,
            candidate_content_sha256=compute_report_content_sha256(p.candidate),
            candidate_integrity_sha256=compute_report_integrity_sha256(p.candidate),
            candidate_started_epoch_s=p.candidate.manifest.started_epoch_s,
            candidate_finished_epoch_s=p.candidate.manifest.finished_epoch_s,
            incumbent_run_id=p.incumbent.manifest.run_id,
            incumbent_content_sha256=compute_report_content_sha256(p.incumbent),
            incumbent_integrity_sha256=compute_report_integrity_sha256(p.incumbent),
            incumbent_started_epoch_s=p.incumbent.manifest.started_epoch_s,
            incumbent_finished_epoch_s=p.incumbent.manifest.finished_epoch_s,
            workload_id=p.candidate.manifest.workload_id,
            schedule_sha256=p.candidate.manifest.schedule_sha256,
        )
        for p in pairs
    ]
    cert = EnduranceCertificationReceiptV1(
        status=verdict.status,
        certification_eligible=(verdict.status == VerdictStatus.ACCEPTED),
        policy_sha256=policy_sha,
        candidate_fingerprint=pairs[0].candidate.manifest.fingerprint if pairs else None,
        incumbent_fingerprint=pairs[0].incumbent.manifest.fingerprint if pairs else None,
        ab_ba_evidence=evidence,
        verdict=verdict,
    )
    cert_sha = compute_certification_sha256(cert)
    cert = cert.model_copy(update={"certification_sha256": cert_sha})
    cleaned = sanitize_text(cert.model_dump_json())
    return EnduranceCertificationReceiptV1.model_validate_json(cleaned)


def verify_endurance_certification_receipt(
    cert: EnduranceCertificationReceiptV1,
    *,
    pairs: list[PairedEnduranceRun] | None = None,
    expected_incumbent_version: str | None = None,
    expected_policy_sha256: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify an EnduranceCertificationReceiptV1 and optionally recompute from archived reports."""
    errors: list[str] = []
    if compute_policy_sha256(cert.verdict.policy) != cert.policy_sha256:
        errors.append("policy_sha256 mismatch")
    if expected_policy_sha256 and cert.policy_sha256 != expected_policy_sha256:
        errors.append(
            f"policy_sha256 {cert.policy_sha256} != expected {expected_policy_sha256}"
        )
    if not cert.certification_sha256:
        errors.append("missing certification_sha256")
    elif compute_certification_sha256(cert) != cert.certification_sha256:
        errors.append("certification_sha256 mismatch")
    if expected_incumbent_version is not None:
        if (
            cert.incumbent_fingerprint is None
            or cert.incumbent_fingerprint.version != expected_incumbent_version
        ):
            got = cert.incumbent_fingerprint.version if cert.incumbent_fingerprint else None
            errors.append(
                f"unapproved incumbent version {got!r} != expected {expected_incumbent_version!r}"
            )
    if pairs is not None:
        recomputed = certify_endurance_runs(pairs, policy=cert.verdict.policy)
        if recomputed.status != cert.status:
            errors.append(
                f"recomputed status {recomputed.status.value} != archived {cert.status.value}"
            )
        if len(recomputed.ab_ba_evidence) != len(cert.ab_ba_evidence):
            errors.append("archived pair count mismatch")
        else:
            for idx, (rec_e, arch_e) in enumerate(
                zip(recomputed.ab_ba_evidence, cert.ab_ba_evidence, strict=True)
            ):
                if rec_e.order != arch_e.order:
                    errors.append(f"pair[{idx}] order mismatch ({rec_e.order} != {arch_e.order})")
                if rec_e.candidate_run_id != arch_e.candidate_run_id:
                    errors.append(
                        f"pair[{idx}] candidate_run_id mismatch "
                        f"({rec_e.candidate_run_id} != {arch_e.candidate_run_id})"
                    )
                if rec_e.incumbent_run_id != arch_e.incumbent_run_id:
                    errors.append(
                        f"pair[{idx}] incumbent_run_id mismatch "
                        f"({rec_e.incumbent_run_id} != {arch_e.incumbent_run_id})"
                    )
                if rec_e.candidate_content_sha256 != arch_e.candidate_content_sha256:
                    errors.append(f"pair[{idx}] archived candidate_content_sha256 mismatch")
                if rec_e.incumbent_content_sha256 != arch_e.incumbent_content_sha256:
                    errors.append(f"pair[{idx}] archived incumbent_content_sha256 mismatch")
                if (
                    arch_e.candidate_integrity_sha256
                    and rec_e.candidate_integrity_sha256 != arch_e.candidate_integrity_sha256
                ):
                    errors.append(f"pair[{idx}] archived candidate_integrity_sha256 mismatch")
                if (
                    arch_e.incumbent_integrity_sha256
                    and rec_e.incumbent_integrity_sha256 != arch_e.incumbent_integrity_sha256
                ):
                    errors.append(f"pair[{idx}] archived incumbent_integrity_sha256 mismatch")
                if (
                    rec_e.candidate_started_epoch_s != arch_e.candidate_started_epoch_s
                    or rec_e.candidate_finished_epoch_s != arch_e.candidate_finished_epoch_s
                    or rec_e.incumbent_started_epoch_s != arch_e.incumbent_started_epoch_s
                    or rec_e.incumbent_finished_epoch_s != arch_e.incumbent_finished_epoch_s
                ):
                    errors.append(f"pair[{idx}] archived execution timestamps mismatch")
        if recomputed.certification_sha256 != cert.certification_sha256:
            errors.append(
                "archived certification_sha256 mismatch "
                f"({recomputed.certification_sha256} != {cert.certification_sha256})"
            )
    return len(errors) == 0, errors


class CacheStateComparisonResult(BaseModel):
    """Comparison between a clean-start run and a preloaded run with matched schedule & seed."""

    compatible: bool
    series: Literal["tool_use", "synthetic_replay"]
    compatibility_issues: list[str] = Field(default_factory=list)
    cold_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    warm_ttft: LatencyMetricDelta = Field(default_factory=LatencyMetricDelta)
    goodput_delta_pct: float | None = None
    clean_pressure_observed: bool = False
    preloaded_pressure_observed: bool = False


def _median_or_none(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return round(statistics.median(present), 3)


def _pct_delta(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old <= 0.0:
        return None
    return round(((new - old) / old) * 100.0, 2)


def _make_latency_delta(
    cand_p50s: list[float | None],
    inc_p50s: list[float | None],
    cand_p95s: list[float | None],
    inc_p95s: list[float | None],
    cand_p99s: list[float | None],
    inc_p99s: list[float | None],
) -> LatencyMetricDelta:
    c50, i50 = _median_or_none(cand_p50s), _median_or_none(inc_p50s)
    c95, i95 = _median_or_none(cand_p95s), _median_or_none(inc_p95s)
    c99, i99 = _median_or_none(cand_p99s), _median_or_none(inc_p99s)
    return LatencyMetricDelta(
        candidate_p50=c50,
        incumbent_p50=i50,
        delta_p50_pct=_pct_delta(c50, i50),
        candidate_p95=c95,
        incumbent_p95=i95,
        delta_p95_pct=_pct_delta(c95, i95),
        candidate_p99=c99,
        incumbent_p99=i99,
        delta_p99_pct=_pct_delta(c99, i99),
    )


def _check_pair_compatibility(
    pair: PairedEnduranceRun,
    policy: EnduranceComparisonPolicy,
) -> list[str]:
    issues: list[str] = []
    cm = pair.candidate.manifest
    im = pair.incumbent.manifest
    if cm.fingerprint.model != im.fingerprint.model:
        issues.append(f"model mismatch ({cm.fingerprint.model} vs {im.fingerprint.model})")
    if cm.fingerprint.hardware != im.fingerprint.hardware:
        issues.append(f"hardware mismatch ({cm.fingerprint.hardware} vs {im.fingerprint.hardware})")
    if cm.fingerprint.tp_size != im.fingerprint.tp_size:
        issues.append(f"tp_size mismatch ({cm.fingerprint.tp_size} vs {im.fingerprint.tp_size})")
    if policy.require_matched_cache_state and cm.cache_state != im.cache_state:
        issues.append(f"cache_state mismatch ({cm.cache_state} vs {im.cache_state})")
    if policy.require_matched_budgets:
        if pair.candidate.plan.budgets != pair.incumbent.plan.budgets:
            issues.append("endurance budgets mismatch between candidate and incumbent")
        if cm.workload_id and im.workload_id and cm.workload_id != im.workload_id:
            issues.append(f"workload_id mismatch ({cm.workload_id} vs {im.workload_id})")
        if cm.schedule_sha256 != im.schedule_sha256:
            # Allow cache_state-only difference only when require_matched_cache_state is False.
            c_plan_norm = pair.candidate.plan.model_copy(update={"cache_state": "clean_start"})
            i_plan_norm = pair.incumbent.plan.model_copy(update={"cache_state": "clean_start"})
            if (
                policy.require_matched_cache_state
                or c_plan_norm.schedule_sha256() != i_plan_norm.schedule_sha256()
            ):
                issues.append(
                    f"schedule/seed mismatch ({cm.schedule_sha256} vs {im.schedule_sha256})"
                )
    if policy.verify_execution_order:
        c_start, c_end = cm.started_epoch_s, cm.finished_epoch_s
        i_start, i_end = im.started_epoch_s, im.finished_epoch_s
        c_valid = 0.0 < c_start < c_end
        i_valid = 0.0 < i_start < i_end
        if not (c_valid and i_valid):
            issues.append(
                "invalid_or_missing_execution_timestamps: require 0 < started_epoch_s < "
                "finished_epoch_s on both candidate and incumbent reports"
            )
        elif pair.order == "AB" and i_end > c_start:
            issues.append(
                "ab_temporal_order_or_overlap_violation: pair labeled AB requires "
                f"incumbent.finished_epoch_s ({i_end}) <= candidate.started_epoch_s ({c_start})"
            )
        elif pair.order == "BA" and c_end > i_start:
            issues.append(
                "ba_temporal_order_or_overlap_violation: pair labeled BA requires "
                f"candidate.finished_epoch_s ({c_end}) <= incumbent.started_epoch_s ({i_start})"
            )
    return issues


def _gpu_memory_coverage(series: SeriesEnduranceResult) -> tuple[float | None, int, int]:
    """Return (peak_mb_or_none, phases_with_gpu_mem, total_phases)."""
    total = len(series.phases)
    vals = [
        p.telemetry.peak_gpu_memory_used_mb
        for p in series.phases.values()
        if p.telemetry is not None and p.telemetry.peak_gpu_memory_used_mb is not None
    ]
    return (max(vals) if vals else None, len(vals), total)


def _compare_single_series(
    series_name: Literal["tool_use", "synthetic_replay"],
    pairs: list[PairedEnduranceRun],
    policy: EnduranceComparisonPolicy,
) -> SeriesComparisonVerdict:
    gate_failures: list[str] = []
    reg_reasons: list[str] = []
    compat_issues: list[str] = []
    insuff_issues: list[str] = []

    diagnostic_blocked = False
    orders_observed = [p.order for p in pairs]

    cand_series_list: list[SeriesEnduranceResult] = []
    inc_series_list: list[SeriesEnduranceResult] = []

    seen_run_ids: dict[str, str] = {}
    seen_content_digests: dict[str, str] = {}
    cand_identities: set[tuple[str, str]] = set()
    inc_identities: set[tuple[str, str]] = set()
    all_intervals: list[tuple[float, float, str]] = []

    for idx, pair in enumerate(pairs):
        if (
            pair.candidate.manifest.diagnostic_only
            or pair.incumbent.manifest.diagnostic_only
            or pair.candidate.receipt_kind == "diagnostic"
            or pair.incumbent.receipt_kind == "diagnostic"
        ):
            diagnostic_blocked = True

        # P0-2: Enforce unique run_id, unique recomputed content digest, integrity digest,
        # and consistent version identity across all paired runs.
        for role, rep in (("candidate", pair.candidate), ("incumbent", pair.incumbent)):
            label = f"pair[{idx}].{role}"
            rid = rep.manifest.run_id
            if rid in seen_run_ids:
                compat_issues.append(
                    f"duplicate_run_id: {label} reuses run_id={rid!r} already seen in "
                    f"{seen_run_ids[rid]}"
                )
            else:
                seen_run_ids[rid] = label

            digest = compute_report_content_sha256(rep)
            if rep.manifest.content_sha256 and rep.manifest.content_sha256 != digest:
                compat_issues.append(
                    f"tampered_content_digest: {label} manifest content_sha256 does not match "
                    "recomputed report digest"
                )
            if rep.manifest.integrity_sha256:
                integ = compute_report_integrity_sha256(rep)
                if rep.manifest.integrity_sha256 != integ:
                    compat_issues.append(
                        f"tampered_integrity_digest: {label} manifest integrity_sha256 does not "
                        "match recomputed report integrity digest"
                    )
            if digest in seen_content_digests:
                compat_issues.append(
                    f"duplicate_report_content: {label} matches content digest of "
                    f"{seen_content_digests[digest]} (cloned or non-independent replicate)"
                )
            else:
                seen_content_digests[digest] = label

            st, en = rep.manifest.started_epoch_s, rep.manifest.finished_epoch_s
            if 0.0 < st < en:
                all_intervals.append((st, en, label))

        cand_identities.add(
            (
                pair.candidate.manifest.fingerprint.engine,
                pair.candidate.manifest.fingerprint.version,
            )
        )
        inc_identities.add(
            (
                pair.incumbent.manifest.fingerprint.engine,
                pair.incumbent.manifest.fingerprint.version,
            )
        )

        compat_issues.extend(
            f"pair[{idx}]: {msg}" for msg in _check_pair_compatibility(pair, policy)
        )

        # Gate failures on candidate ALWAYS reject performance admission, except APC-01
        # (missing warm/cold cached_tokens telemetry alone -> INCONCLUSIVE).
        if not pair.candidate.canonical_gates.passed:
            gate_failures.append(
                f"pair[{idx}]: candidate canonical gates failed "
                f"({', '.join(pair.candidate.canonical_gates.failed_case_ids)})"
            )
        if not pair.candidate.endurance_gates.passed:
            failed_ids = list(pair.candidate.endurance_gates.failed_case_ids)
            if set(failed_ids) == {"apc_cache_telemetry"}:
                insuff_issues.append(
                    f"pair[{idx}]: APC-01 required mode missing warm/cold cached_tokens telemetry"
                )
            else:
                gate_failures.append(
                    f"pair[{idx}]: candidate endurance gates failed ({', '.join(failed_ids)})"
                )
        if not pair.incumbent.canonical_gates.passed or not pair.incumbent.endurance_gates.passed:
            compat_issues.append(f"pair[{idx}]: incumbent failed required correctness gates")

        # P1-2: Symmetrical certification_eligible check across BOTH candidate and incumbent.
        for role, rep in (("candidate", pair.candidate), ("incumbent", pair.incumbent)):
            if not rep.certification_eligible and not rep.manifest.diagnostic_only:
                # Only treat as insufficiency (INCONCLUSIVE) when not already blocked by a hard
                # gate failure (which takes priority as REJECTED for candidate).
                if role == "incumbent":
                    compat_issues.append(
                        f"pair[{idx}]: incumbent is not certification-eligible "
                        f"({'; '.join(rep.certification_block_reasons) or 'ineligible'})"
                    )
                elif rep.canonical_gates.passed and rep.endurance_gates.passed:
                    insuff_issues.append(
                        f"pair[{idx}]: candidate is not certification-eligible "
                        f"({'; '.join(rep.certification_block_reasons) or 'ineligible'})"
                    )

        c_ser = pair.candidate.series.get(series_name)
        i_ser = pair.incumbent.series.get(series_name)
        if c_ser is None or i_ser is None:
            compat_issues.append(f"pair[{idx}]: missing series {series_name!r}")
            continue
        cand_series_list.append(c_ser)
        inc_series_list.append(i_ser)

        if (
            policy.require_matched_budgets
            and c_ser.canonical_trace_sha256
            and i_ser.canonical_trace_sha256
            and c_ser.canonical_trace_sha256 != i_ser.canonical_trace_sha256
        ):
            compat_issues.append(
                f"pair[{idx}]: canonical logical trace digest mismatch "
                f"({c_ser.canonical_trace_sha256} vs {i_ser.canonical_trace_sha256})"
            )

        only_missing_apc_telem = (
            set(pair.candidate.endurance_gates.failed_case_ids) == {"apc_cache_telemetry"}
            and not c_ser.partial_run
            and len(c_ser.failure_reasons) == 0
        )
        if not c_ser.passed and not only_missing_apc_telem:
            gate_failures.append(
                f"pair[{idx}]: candidate series {series_name} failed "
                f"({'; '.join(c_ser.failure_reasons[:3]) or 'partial_or_failed'})"
            )
        if c_ser.partial_run:
            gate_failures.append(f"pair[{idx}]: candidate suffered partial run")

        # Timeout & failed-task rate budgets
        total_req = max(1, c_ser.sample_counts.total_requests)
        timeout_rate = c_ser.sample_counts.timeouts / float(total_req)
        if timeout_rate > policy.max_timeout_rate:
            gate_failures.append(
                f"pair[{idx}]: timeout rate {timeout_rate:.3f} > {policy.max_timeout_rate:.3f}"
            )
        total_tasks = max(
            1, c_ser.sample_counts.completed_tasks + c_ser.sample_counts.failed_tasks
        )
        fail_rate = c_ser.sample_counts.failed_tasks / float(total_tasks)
        if fail_rate > policy.max_failed_task_rate:
            gate_failures.append(
                f"pair[{idx}]: failed task rate {fail_rate:.3f} > {policy.max_failed_task_rate:.3f}"
            )

        # P1-1: Symmetrical GPU memory resource budget check for candidate AND incumbent.
        mem_cap = (
            policy.max_gpu_memory_mb
            or pair.candidate.plan.budgets.max_gpu_memory_mb
            or pair.incumbent.plan.budgets.max_gpu_memory_mb
        )
        if mem_cap is not None:
            c_peak, c_cov, c_tot = _gpu_memory_coverage(c_ser)
            if c_peak is not None and c_peak > mem_cap:
                gate_failures.append(
                    f"pair[{idx}]: candidate peak GPU memory {c_peak:.1f} MiB "
                    f"exceeds budget {mem_cap:.1f} MiB"
                )
            elif (
                c_peak is None
                or c_tot == 0
                or c_cov < c_tot
                or pair.candidate.resource_budget_status == "telemetry_unavailable"
            ):
                insuff_issues.append(
                    f"pair[{idx}]: candidate GPU memory budget {mem_cap:.1f} MiB configured "
                    f"but GPU memory telemetry coverage is incomplete ({c_cov}/{c_tot} phases)"
                )

            i_peak, i_cov, i_tot = _gpu_memory_coverage(i_ser)
            if (
                i_peak is None
                or i_tot == 0
                or i_cov < i_tot
                or i_peak > mem_cap
                or pair.incumbent.resource_budget_status == "telemetry_unavailable"
            ):
                insuff_issues.append(
                    f"pair[{idx}]: incumbent GPU memory budget {mem_cap:.1f} MiB configured "
                    f"but incumbent GPU memory telemetry is incomplete or non-compliant "
                    f"({i_cov}/{i_tot} phases, peak={i_peak})"
                )

        # Symmetrical sample sufficiency checks (warm + cold for BOTH candidate and incumbent)
        if c_ser.sample_counts.warm_requests < policy.min_warm_samples_per_run:
            insuff_issues.append(
                f"pair[{idx}]: candidate warm samples {c_ser.sample_counts.warm_requests} "
                f"< min {policy.min_warm_samples_per_run}"
            )
        if i_ser.sample_counts.warm_requests < policy.min_warm_samples_per_run:
            insuff_issues.append(
                f"pair[{idx}]: incumbent warm samples {i_ser.sample_counts.warm_requests} "
                f"< min {policy.min_warm_samples_per_run}"
            )
        if c_ser.sample_counts.cold_requests < policy.min_cold_samples_per_run:
            insuff_issues.append(
                f"pair[{idx}]: candidate cold samples {c_ser.sample_counts.cold_requests} "
                f"< min {policy.min_cold_samples_per_run}"
            )
        if i_ser.sample_counts.cold_requests < policy.min_cold_samples_per_run:
            insuff_issues.append(
                f"pair[{idx}]: incumbent cold samples {i_ser.sample_counts.cold_requests} "
                f"< min {policy.min_cold_samples_per_run}"
            )
        if policy.require_exercised_pressure and not c_ser.pressure_evidence.pressure_observed:
            unex = ", ".join(c_ser.pressure_evidence.unexercised_paths)
            insuff_issues.append(f"pair[{idx}]: pressure unexercised ({unex})")

    # P1-2: Global cross-pair non-overlapping execution check across all runs.
    if policy.verify_execution_order and policy.require_serial_global_schedule and all_intervals:
        ordered_intervals = sorted(all_intervals, key=lambda item: (item[0], item[1]))
        for prev, curr in zip(ordered_intervals, ordered_intervals[1:], strict=False):
            if curr[0] < prev[1]:
                compat_issues.append(
                    f"interpair_execution_overlap: {curr[2]} started at {curr[0]} "
                    f"before {prev[2]} finished at {prev[1]}"
                )

    if len(cand_identities) > 1:
        compat_issues.append(
            f"inconsistent candidate versions across pairs: {sorted(cand_identities)}"
        )
    if len(inc_identities) > 1:
        compat_issues.append(
            f"inconsistent incumbent versions across pairs: {sorted(inc_identities)}"
        )

    if len(pairs) < policy.min_ab_ba_pairs:
        insuff_issues.append(
            f"insufficient paired runs ({len(pairs)} < min_ab_ba_pairs={policy.min_ab_ba_pairs})"
        )
    if policy.require_ab_ba_order:
        ab_count = orders_observed.count("AB")
        ba_count = orders_observed.count("BA")
        if ab_count == 0 or ba_count == 0 or ab_count != ba_count:
            insuff_issues.append(
                f"unbalanced AB/BA ordering (observed={orders_observed}; "
                f"AB={ab_count}, BA={ba_count}; require equal non-zero AB and BA counts)"
            )

    # Independent cold vs warm TTFT deltas (overall)
    cold_delta = _make_latency_delta(
        [s.overall_cold_ttft_ms.p50 for s in cand_series_list],
        [s.overall_cold_ttft_ms.p50 for s in inc_series_list],
        [s.overall_cold_ttft_ms.p95 for s in cand_series_list],
        [s.overall_cold_ttft_ms.p95 for s in inc_series_list],
        [s.overall_cold_ttft_ms.p99 for s in cand_series_list],
        [s.overall_cold_ttft_ms.p99 for s in inc_series_list],
    )
    warm_delta = _make_latency_delta(
        [s.overall_warm_ttft_ms.p50 for s in cand_series_list],
        [s.overall_warm_ttft_ms.p50 for s in inc_series_list],
        [s.overall_warm_ttft_ms.p95 for s in cand_series_list],
        [s.overall_warm_ttft_ms.p95 for s in inc_series_list],
        [s.overall_warm_ttft_ms.p99 for s in cand_series_list],
        [s.overall_warm_ttft_ms.p99 for s in inc_series_list],
    )
    tpot_p95_pct = _pct_delta(
        _median_or_none([s.overall_tpot_ms.p95 for s in cand_series_list]),
        _median_or_none([s.overall_tpot_ms.p95 for s in inc_series_list]),
    )
    task_p95_pct = _pct_delta(
        _median_or_none([s.overall_task_completion_s.p95 for s in cand_series_list]),
        _median_or_none([s.overall_task_completion_s.p95 for s in inc_series_list]),
    )
    goodput_pct = _pct_delta(
        _median_or_none([s.slo_goodput_tasks_per_hour for s in cand_series_list]),
        _median_or_none([s.slo_goodput_tasks_per_hour for s in inc_series_list]),
    )

    # Check overall warm tail, TPOT, task completion, and goodput regressions.
    if (
        warm_delta.delta_p50_pct is not None
        and warm_delta.delta_p50_pct > policy.max_warm_ttft_p50_regression_pct
    ):
        reg_reasons.append(
            f"warm TTFT p50 regressed {warm_delta.delta_p50_pct:+.2f}% "
            f"(limit +{policy.max_warm_ttft_p50_regression_pct:.1f}%)"
        )
    if (
        warm_delta.delta_p95_pct is not None
        and warm_delta.delta_p95_pct > policy.max_warm_ttft_p95_regression_pct
    ):
        reg_reasons.append(
            f"warm TTFT p95 regressed {warm_delta.delta_p95_pct:+.2f}% "
            f"(limit +{policy.max_warm_ttft_p95_regression_pct:.1f}%)"
        )
    if (
        warm_delta.delta_p99_pct is not None
        and warm_delta.delta_p99_pct > policy.max_warm_ttft_p99_regression_pct
    ):
        reg_reasons.append(
            f"warm TTFT p99 regressed {warm_delta.delta_p99_pct:+.2f}% "
            f"(limit +{policy.max_warm_ttft_p99_regression_pct:.1f}%)"
        )
    if tpot_p95_pct is not None and tpot_p95_pct > policy.max_tpot_p95_regression_pct:
        reg_reasons.append(
            f"TPOT p95 regressed {tpot_p95_pct:+.2f}% "
            f"(limit +{policy.max_tpot_p95_regression_pct:.1f}%)"
        )
    if (
        task_p95_pct is not None
        and task_p95_pct > policy.max_task_completion_p95_regression_pct
    ):
        reg_reasons.append(
            f"task completion p95 regressed {task_p95_pct:+.2f}% "
            f"(limit +{policy.max_task_completion_p95_regression_pct:.1f}%)"
        )
    if goodput_pct is not None and goodput_pct < -policy.max_goodput_regression_pct:
        reg_reasons.append(
            f"SLO goodput regressed {goodput_pct:+.2f}% "
            f"(limit -{policy.max_goodput_regression_pct:.1f}%)"
        )

    # First-to-last window drift regression check
    cand_drift_p95 = _median_or_none(
        [s.window_drift.warm_ttft_p95_drift_pct for s in cand_series_list]
    )
    inc_drift_p95 = _median_or_none(
        [s.window_drift.warm_ttft_p95_drift_pct for s in inc_series_list]
    )
    if (
        cand_drift_p95 is not None
        and inc_drift_p95 is not None
        and (cand_drift_p95 - inc_drift_p95) > policy.max_window_drift_regression_pp
    ):
        reg_reasons.append(
            f"first-to-last window warm TTFT p95 drift worsened "
            f"({inc_drift_p95:+.2f}% -> {cand_drift_p95:+.2f}%)"
        )

    # Per-phase deltas (kept separate for cold vs warm)
    phase_deltas: list[PhaseComparisonDelta] = []
    any_phase_warm_tail_regressed = False
    for pname in PHASE_ORDER:
        c_pms = [s.phases[pname] for s in cand_series_list if pname in s.phases]
        i_pms = [s.phases[pname] for s in inc_series_list if pname in s.phases]
        if not c_pms or not i_pms:
            continue
        p_cold = _make_latency_delta(
            [p.cold_ttft_ms.p50 for p in c_pms],
            [p.cold_ttft_ms.p50 for p in i_pms],
            [p.cold_ttft_ms.p95 for p in c_pms],
            [p.cold_ttft_ms.p95 for p in i_pms],
            [p.cold_ttft_ms.p99 for p in c_pms],
            [p.cold_ttft_ms.p99 for p in i_pms],
        )
        p_warm = _make_latency_delta(
            [p.warm_ttft_ms.p50 for p in c_pms],
            [p.warm_ttft_ms.p50 for p in i_pms],
            [p.warm_ttft_ms.p95 for p in c_pms],
            [p.warm_ttft_ms.p95 for p in i_pms],
            [p.warm_ttft_ms.p99 for p in c_pms],
            [p.warm_ttft_ms.p99 for p in i_pms],
        )
        p_tpot = _pct_delta(
            _median_or_none([p.tpot_ms.p95 for p in c_pms]),
            _median_or_none([p.tpot_ms.p95 for p in i_pms]),
        )
        p_task = _pct_delta(
            _median_or_none([p.task_completion_s.p95 for p in c_pms]),
            _median_or_none([p.task_completion_s.p95 for p in i_pms]),
        )
        p_good = _pct_delta(
            _median_or_none([p.slo_goodput_tasks_per_hour for p in c_pms]),
            _median_or_none([p.slo_goodput_tasks_per_hour for p in i_pms]),
        )
        p_regs: list[str] = []
        if (
            p_warm.delta_p95_pct is not None
            and p_warm.delta_p95_pct > policy.max_warm_ttft_p95_regression_pct
        ):
            any_phase_warm_tail_regressed = True
            p_regs.append(f"warm TTFT p95 {p_warm.delta_p95_pct:+.2f}%")
        if (
            p_warm.delta_p99_pct is not None
            and p_warm.delta_p99_pct > policy.max_warm_ttft_p99_regression_pct
        ):
            any_phase_warm_tail_regressed = True
            p_regs.append(f"warm TTFT p99 {p_warm.delta_p99_pct:+.2f}%")
        if p_regs:
            reg_reasons.append(f"{pname}: {'; '.join(p_regs)}")
        phase_deltas.append(
            PhaseComparisonDelta(
                phase=pname,
                cold_ttft=p_cold,
                warm_ttft=p_warm,
                tpot_p95_delta_pct=p_tpot,
                task_completion_p95_delta_pct=p_task,
                goodput_delta_pct=p_good,
                regressed=bool(p_regs),
                regression_reasons=p_regs,
            )
        )

    # Detect faster cold TTFT paired with worse warm tails (zstep#310 anti-pattern).
    cold_faster = (
        (cold_delta.delta_p50_pct is not None and cold_delta.delta_p50_pct < 0.0)
        or (cold_delta.delta_p95_pct is not None and cold_delta.delta_p95_pct < 0.0)
    )
    warm_tail_worse = (
        (
            warm_delta.delta_p95_pct is not None
            and warm_delta.delta_p95_pct > policy.max_warm_ttft_p95_regression_pct
        )
        or (
            warm_delta.delta_p99_pct is not None
            and warm_delta.delta_p99_pct > policy.max_warm_ttft_p99_regression_pct
        )
        or any_phase_warm_tail_regressed
    )
    cold_faster_warm_tail_worse = cold_faster and warm_tail_worse
    if cold_faster_warm_tail_worse:
        cold_p50_str = (
            f"{cold_delta.delta_p50_pct:+.2f}%"
            if cold_delta.delta_p50_pct is not None
            else "n/a"
        )
        warm_p95_str = (
            f"{warm_delta.delta_p95_pct:+.2f}%"
            if warm_delta.delta_p95_pct is not None
            else "n/a"
        )
        warm_p99_str = (
            f"{warm_delta.delta_p99_pct:+.2f}%"
            if warm_delta.delta_p99_pct is not None
            else "n/a"
        )
        reg_reasons.append(
            f"Faster cold TTFT (p50={cold_p50_str}) paired with regressed "
            f"warm tail TTFT (p95={warm_p95_str}, p99={warm_p99_str}); "
            "cold gains cannot offset warm-tail degradation."
        )

    # Final verdict decision tree (strict priority order)
    reasons: list[str] = []
    if gate_failures:
        status = VerdictStatus.REJECTED
        reasons.extend(gate_failures)
    elif compat_issues:
        status = VerdictStatus.INCONCLUSIVE
        reasons.extend(compat_issues)
    elif reg_reasons:
        status = VerdictStatus.REJECTED
        reasons.extend(reg_reasons)
    elif diagnostic_blocked:
        status = VerdictStatus.INCONCLUSIVE
        reasons.append("Diagnostic runs cannot certify a winner.")
        reasons.extend(insuff_issues)
    elif insuff_issues:
        status = VerdictStatus.INCONCLUSIVE
        reasons.extend(insuff_issues)
    else:
        warm_improved = (
            warm_delta.delta_p50_pct is not None
            and (-warm_delta.delta_p50_pct) >= policy.min_warm_ttft_improvement_pct
        )
        goodput_improved = (
            goodput_pct is not None and goodput_pct >= policy.min_goodput_gain_pct
        )
        if warm_improved or goodput_improved:
            status = VerdictStatus.ACCEPTED
            reasons.append(
                f"AB/BA endurance verification passed across {len(pairs)} matched pair(s) "
                f"(warm TTFT p50={warm_delta.delta_p50_pct}%, goodput={goodput_pct}%) "
                "with zero gate/resource failures or warm-tail regressions."
            )
        else:
            status = VerdictStatus.REJECTED
            reasons.append(
                f"No sufficient improvement over incumbent "
                f"(warm TTFT p50={warm_delta.delta_p50_pct}% vs "
                f"need <=-{policy.min_warm_ttft_improvement_pct:.1f}%, "
                f"goodput={goodput_pct}% vs need >={policy.min_goodput_gain_pct:.1f}%)."
            )

    return SeriesComparisonVerdict(
        series=series_name,
        status=status,
        diagnostic_blocked=diagnostic_blocked,
        pair_count=len(pairs),
        orders_observed=orders_observed,
        cold_ttft=cold_delta,
        warm_ttft=warm_delta,
        tpot_p95_delta_pct=tpot_p95_pct,
        task_completion_p95_delta_pct=task_p95_pct,
        goodput_delta_pct=goodput_pct,
        cold_faster_warm_tail_worse=cold_faster_warm_tail_worse,
        phase_deltas=phase_deltas,
        gate_or_resource_failures=gate_failures,
        regression_reasons=reg_reasons,
        compatibility_issues=compat_issues,
        insufficiency_issues=insuff_issues,
        reasons=reasons,
    )


def compare_endurance_runs(
    pairs: list[PairedEnduranceRun],
    *,
    policy: EnduranceComparisonPolicy | None = None,
) -> EnduranceComparisonVerdictV1:
    """Evaluate repeated AB/BA endurance pairs per isolated series under predeclared rules."""
    pol = policy or EnduranceComparisonPolicy()
    if not pairs:
        return EnduranceComparisonVerdictV1(
            status=VerdictStatus.INCONCLUSIVE,
            policy=pol,
            reasons=["No paired endurance runs supplied."],
        )

    series_candidates: tuple[Literal["tool_use", "synthetic_replay"], ...] = (
        "tool_use",
        "synthetic_replay",
    )
    present_series: list[Literal["tool_use", "synthetic_replay"]] = [
        name
        for name in series_candidates
        if any(name in p.candidate.series or name in p.incumbent.series for p in pairs)
    ]

    if not present_series:
        return EnduranceComparisonVerdictV1(
            status=VerdictStatus.INCONCLUSIVE,
            policy=pol,
            reasons=["No endurance series present in supplied reports."],
        )

    verdicts: dict[str, SeriesComparisonVerdict] = {}
    for sname in present_series:
        verdicts[sname] = _compare_single_series(sname, pairs, pol)

    statuses = [v.status for v in verdicts.values()]
    if VerdictStatus.REJECTED in statuses:
        overall = VerdictStatus.REJECTED
    elif VerdictStatus.INCONCLUSIVE in statuses:
        overall = VerdictStatus.INCONCLUSIVE
    else:
        overall = VerdictStatus.ACCEPTED

    summary_reasons = [
        f"[{sname}] {r}" for sname, v in verdicts.items() for r in v.reasons
    ]
    return EnduranceComparisonVerdictV1(
        status=overall,
        policy=pol,
        series_verdicts=verdicts,
        reasons=summary_reasons,
    )


def compare_clean_start_vs_preloaded(
    clean_run: EnduranceReportV1,
    preloaded_run: EnduranceReportV1,
    *,
    series: Literal["tool_use", "synthetic_replay"] = "tool_use",
) -> CacheStateComparisonResult:
    """Compare a clean-start run against a preloaded run with matched seed & schedule."""
    issues: list[str] = []
    if clean_run.manifest.cache_state != "clean_start":
        issues.append(
            f"first report cache_state is {clean_run.manifest.cache_state!r}, "
            "expected 'clean_start'"
        )
    if preloaded_run.manifest.cache_state != "preloaded":
        issues.append(
            f"second report cache_state is {preloaded_run.manifest.cache_state!r}, "
            "expected 'preloaded'"
        )
    if clean_run.manifest.seed != preloaded_run.manifest.seed:
        issues.append(f"seed mismatch ({clean_run.manifest.seed} vs {preloaded_run.manifest.seed})")
    if clean_run.manifest.fingerprint.model != preloaded_run.manifest.fingerprint.model:
        issues.append("model mismatch")
    c_norm = clean_run.plan.model_copy(update={"cache_state": "clean_start"})
    p_norm = preloaded_run.plan.model_copy(update={"cache_state": "clean_start"})
    if c_norm.schedule_sha256() != p_norm.schedule_sha256():
        issues.append("request schedule mismatch between clean-start and preloaded runs")

    c_ser = clean_run.series.get(series)
    p_ser = preloaded_run.series.get(series)
    if c_ser is None or p_ser is None:
        issues.append(f"series {series!r} missing from one or both reports")
        return CacheStateComparisonResult(
            compatible=False, series=series, compatibility_issues=issues
        )

    cold = _make_latency_delta(
        [p_ser.overall_cold_ttft_ms.p50],
        [c_ser.overall_cold_ttft_ms.p50],
        [p_ser.overall_cold_ttft_ms.p95],
        [c_ser.overall_cold_ttft_ms.p95],
        [p_ser.overall_cold_ttft_ms.p99],
        [c_ser.overall_cold_ttft_ms.p99],
    )
    warm = _make_latency_delta(
        [p_ser.overall_warm_ttft_ms.p50],
        [c_ser.overall_warm_ttft_ms.p50],
        [p_ser.overall_warm_ttft_ms.p95],
        [c_ser.overall_warm_ttft_ms.p95],
        [p_ser.overall_warm_ttft_ms.p99],
        [c_ser.overall_warm_ttft_ms.p99],
    )
    return CacheStateComparisonResult(
        compatible=len(issues) == 0,
        series=series,
        compatibility_issues=issues,
        cold_ttft=cold,
        warm_ttft=warm,
        goodput_delta_pct=_pct_delta(
            p_ser.slo_goodput_tasks_per_hour, c_ser.slo_goodput_tasks_per_hour
        ),
        clean_pressure_observed=c_ser.pressure_evidence.pressure_observed,
        preloaded_pressure_observed=p_ser.pressure_evidence.pressure_observed,
    )


def _fmt_pct(val: float | None) -> str:
    return f"`{val:+.2f}%`" if val is not None else "—"


def _fmt_ms(val: float | None) -> str:
    return f"`{val:.1f}`" if val is not None else "—"


def render_endurance_comparison_markdown(verdict: EnduranceComparisonVerdictV1) -> str:
    """Render a sanitized Markdown summary reporting cold and warm TTFT independently."""
    lines: list[str] = [
        f"### Evalith APC Endurance Verdict: **{verdict.status.value}**",
        "",
    ]
    for sname, sv in verdict.series_verdicts.items():
        orders_str = ",".join(sv.orders_observed)
        lines.append(
            f"#### Series: `{sname}` (`{sv.status.value}`, "
            f"pairs={sv.pair_count}, orders={orders_str})"
        )
        if sv.cold_faster_warm_tail_worse:
            lines.append(
                "- **WARNING (`cold_faster_warm_tail_worse`)**: Candidate improved cold TTFT "
                "while regressing warm tail TTFT."
            )
        lines.append("")
        lines.append(
            "| Latency Series | Incumbent p50/p95/p99 (ms) "
            "| Candidate p50/p95/p99 (ms) | Delta p50 / p95 / p99 |"
        )
        lines.append("|---|---|---|---|")
        cold_inc = (
            f"{_fmt_ms(sv.cold_ttft.incumbent_p50)} / "
            f"{_fmt_ms(sv.cold_ttft.incumbent_p95)} / "
            f"{_fmt_ms(sv.cold_ttft.incumbent_p99)}"
        )
        cold_cand = (
            f"{_fmt_ms(sv.cold_ttft.candidate_p50)} / "
            f"{_fmt_ms(sv.cold_ttft.candidate_p95)} / "
            f"{_fmt_ms(sv.cold_ttft.candidate_p99)}"
        )
        cold_d = (
            f"{_fmt_pct(sv.cold_ttft.delta_p50_pct)} / "
            f"{_fmt_pct(sv.cold_ttft.delta_p95_pct)} / "
            f"{_fmt_pct(sv.cold_ttft.delta_p99_pct)}"
        )
        warm_inc = (
            f"{_fmt_ms(sv.warm_ttft.incumbent_p50)} / "
            f"{_fmt_ms(sv.warm_ttft.incumbent_p95)} / "
            f"{_fmt_ms(sv.warm_ttft.incumbent_p99)}"
        )
        warm_cand = (
            f"{_fmt_ms(sv.warm_ttft.candidate_p50)} / "
            f"{_fmt_ms(sv.warm_ttft.candidate_p95)} / "
            f"{_fmt_ms(sv.warm_ttft.candidate_p99)}"
        )
        warm_d = (
            f"{_fmt_pct(sv.warm_ttft.delta_p50_pct)} / "
            f"{_fmt_pct(sv.warm_ttft.delta_p95_pct)} / "
            f"{_fmt_pct(sv.warm_ttft.delta_p99_pct)}"
        )
        lines.append(f"| **Cold TTFT** | {cold_inc} | {cold_cand} | {cold_d} |")
        lines.append(f"| **Warm TTFT** | {warm_inc} | {warm_cand} | {warm_d} |")
        lines.append("")
        lines.append(
            f"- **TPOT p95 Delta**: {_fmt_pct(sv.tpot_p95_delta_pct)} | "
            f"**Task Completion p95 Delta**: {_fmt_pct(sv.task_completion_p95_delta_pct)} | "
            f"**SLO Goodput Delta**: {_fmt_pct(sv.goodput_delta_pct)}"
        )
        for r in sv.reasons:
            lines.append(f"- **Reason**: {r}")
        if sv.phase_deltas:
            lines.append("")
            lines.append(
                "| Phase | Cold TTFT p50 Delta | Warm TTFT p50 / p95 / p99 Delta "
                "| Goodput Delta | Status |"
            )
            lines.append("|---|---|---|---|---|")
            for pd in sv.phase_deltas:
                st = "REGRESSED" if pd.regressed else "OK"
                pw = (
                    f"{_fmt_pct(pd.warm_ttft.delta_p50_pct)} / "
                    f"{_fmt_pct(pd.warm_ttft.delta_p95_pct)} / "
                    f"{_fmt_pct(pd.warm_ttft.delta_p99_pct)}"
                )
                lines.append(
                    f"| `{pd.phase}` | {_fmt_pct(pd.cold_ttft.delta_p50_pct)} "
                    f"| {pw} | {_fmt_pct(pd.goodput_delta_pct)} | `{st}` |"
                )
        lines.append("")

    return sanitize_text("\n".join(lines).rstrip() + "\n")
