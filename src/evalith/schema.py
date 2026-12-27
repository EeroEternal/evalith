"""Frozen Receipt v1 contracts, workload suite specs, and admission verdict models."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

EVALITH_VERSION = "0.4.0"


class VerdictStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class EngineFingerprint(BaseModel):
    """Sanitized metadata identifying the evaluated engine and configuration."""

    engine: str = Field(min_length=1, description="Engine name, e.g. zstep, xengine, vllm.")
    version: str = Field(default="unknown", description="Engine version or git SHA.")
    model: str = Field(min_length=1, description="Served model ID.")
    hardware: str = Field(default="unknown", description="Accelerator family, e.g. ppu-zw810e.")
    tp_size: int = Field(default=1, ge=1)
    render_fingerprint: str | None = Field(
        default=None,
        description="Engine render_fingerprint (e.g. rf1:...); None when unavailable.",
    )
    extra_flags: dict[str, str | int | float | bool] = Field(default_factory=dict)


class GateCaseSpec(BaseModel):
    """Single correctness / recall / APC gate case definition."""

    case_id: str = Field(min_length=1)
    kind: Literal[
        "greedy_exact",
        "needle_repeated_cold",
        "needle_repeated_warm_apc",
        "needle_long_cold",
        "needle_long_warm_apc",
        "misaligned_concurrent_apc",
    ]
    target_tokens: int = Field(default=0, ge=0)
    max_tokens: int = Field(default=256, ge=16)
    min_cached_tokens: int = Field(default=0, ge=0)
    expected_substring: str = Field(default="")
    prompt: str = Field(default="")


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


class GateCaseResult(BaseModel):
    """Execution outcome for one gate case."""

    case_id: str
    kind: str
    passed: bool
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    reason: str = ""
    sample_excerpt: str = ""
    apc_telemetry_status: Literal["reported", "inferred_speedup", "unverified", "n/a"] = "n/a"


class GateSuiteResult(BaseModel):
    """Aggregated fail-stop correctness gate outcome."""

    passed: bool
    cases: list[GateCaseResult] = Field(default_factory=list)
    failed_case_ids: list[str] = Field(default_factory=list)


class SloSpec(BaseModel):
    """Optional request-level joint SLO thresholds for Goodput evaluation.

    Metric semantics (aligned with Nebula service-side Goodput):
    - ``ttft_ms``: Time To First Token (ms), request send to first non-empty SSE frame.
    - ``tpot_ms``: Time Per Output Token (ms), decode span / max(output_tokens - 1, 1).
    - ``e2el_ms``: End-to-End Request Latency (ms), total request wall_s * 1000.
    - ``sse_gap_p99_ms``: Per-request P99 inter-frame SSE chunk gap (ms).
    - ``sse_gap_max_ms``: Per-request max inter-frame SSE chunk gap (ms; aligns with
      Nebula ``max_sse_chunk_gap`` / ``NEBULA_GOODPUT_SSE_GAP_SLO_MS``).
    """

    ttft_ms: float | None = Field(default=None, gt=0.0)
    tpot_ms: float | None = Field(default=None, gt=0.0)
    e2el_ms: float | None = Field(default=None, gt=0.0)
    sse_gap_p99_ms: float | None = Field(default=None, gt=0.0)
    sse_gap_max_ms: float | None = Field(default=None, gt=0.0)

    def is_configured(self) -> bool:
        return any(
            v is not None
            for v in (
                self.ttft_ms,
                self.tpot_ms,
                self.e2el_ms,
                self.sse_gap_p99_ms,
                self.sse_gap_max_ms,
            )
        )


def validate_goodput_summary(gp: GoodputSummary) -> list[str]:
    """Validate internal arithmetic consistency of a GoodputSummary.

    Returns a list of violation descriptions; an empty list means consistent.
    Called both on Pydantic construction and defensively inside compare.py
    (guarding against model_construct or mutated objects).
    """
    issues: list[str] = []
    if gp.total_requests < 0:
        issues.append(f"total_requests={gp.total_requests} < 0")
    if gp.slo_passing_requests < 0:
        issues.append(f"slo_passing_requests={gp.slo_passing_requests} < 0")
    if gp.slo_passing_requests > gp.total_requests:
        issues.append(
            f"slo_passing_requests={gp.slo_passing_requests} > total_requests={gp.total_requests}"
        )
    if not math.isfinite(gp.goodput_qps) or gp.goodput_qps < 0.0:
        issues.append(f"goodput_qps={gp.goodput_qps!r} must be finite and >= 0")
    if not math.isfinite(gp.slo_pass_rate) or not (0.0 <= gp.slo_pass_rate <= 1.0):
        issues.append(f"slo_pass_rate={gp.slo_pass_rate!r} must be finite and in [0, 1]")

    if gp.insufficient_evidence_requests < 0:
        issues.append(f"insufficient_evidence_requests={gp.insufficient_evidence_requests} < 0")
    if gp.not_applicable_checks < 0:
        issues.append(f"not_applicable_checks={gp.not_applicable_checks} < 0")
    if gp.total_requests >= 0 and gp.insufficient_evidence_requests > gp.total_requests:
        issues.append(
            f"insufficient_evidence_requests={gp.insufficient_evidence_requests} "
            f"> total_requests={gp.total_requests}"
        )
    if gp.total_requests >= 0 and gp.slo_passing_requests >= 0 and gp.insufficient_evidence_requests >= 0:
        if gp.slo_passing_requests + gp.insufficient_evidence_requests > gp.total_requests:
            issues.append(
                f"slo_passing_requests ({gp.slo_passing_requests}) + "
                f"insufficient_evidence_requests ({gp.insufficient_evidence_requests}) "
                f"> total_requests ({gp.total_requests})"
            )

    viol_fields = (
        ("ttft_violations", gp.ttft_violations),
        ("tpot_violations", gp.tpot_violations),
        ("e2el_violations", gp.e2el_violations),
        ("sse_gap_violations", gp.sse_gap_violations),
    )
    max_viol = 0
    for name, count in viol_fields:
        if count < 0:
            issues.append(f"{name}={count} < 0")
        elif count > gp.total_requests:
            issues.append(f"{name}={count} > total_requests={gp.total_requests}")
        if count > max_viol:
            max_viol = count

    if gp.total_requests >= 0 and gp.slo_passing_requests >= 0:
        if gp.slo_passing_requests + max_viol > gp.total_requests:
            issues.append(
                f"slo_passing_requests ({gp.slo_passing_requests}) + max_violation ({max_viol}) "
                f"> total_requests ({gp.total_requests})"
            )
        if (
            gp.insufficient_evidence_requests >= 0
            and gp.slo_passing_requests + max_viol + gp.insufficient_evidence_requests
            > gp.total_requests
        ):
            issues.append(
                f"slo_passing_requests ({gp.slo_passing_requests}) + max_violation ({max_viol}) + "
                f"insufficient_evidence_requests ({gp.insufficient_evidence_requests}) "
                f"> total_requests ({gp.total_requests})"
            )

    if gp.total_requests == 0:
        if gp.slo_pass_rate != 0.0:
            issues.append(f"slo_pass_rate={gp.slo_pass_rate} must be 0.0 when total_requests=0")
        if gp.goodput_qps != 0.0:
            issues.append(f"goodput_qps={gp.goodput_qps} must be 0.0 when total_requests=0")
    elif gp.total_requests > 0 and math.isfinite(gp.slo_pass_rate):
        expected_rate = gp.slo_passing_requests / float(gp.total_requests)
        if abs(gp.slo_pass_rate - expected_rate) > 1e-3:
            issues.append(
                f"slo_pass_rate={gp.slo_pass_rate:.4f} inconsistent with "
                f"slo_passing_requests/total_requests={expected_rate:.4f} "
                f"({gp.slo_passing_requests}/{gp.total_requests})"
            )
    return issues


class GoodputSummary(BaseModel):
    """Request-level joint SLO Goodput summary (requests satisfying all SLOs / wall_s)."""

    goodput_qps: float = Field(ge=0.0)
    slo_pass_rate: float = Field(ge=0.0, le=1.0)
    total_requests: int = Field(ge=0)
    slo_passing_requests: int = Field(ge=0)
    ttft_violations: int = Field(default=0, ge=0)
    tpot_violations: int = Field(default=0, ge=0)
    e2el_violations: int = Field(default=0, ge=0)
    sse_gap_violations: int = Field(default=0, ge=0)
    insufficient_evidence_requests: int = Field(default=0, ge=0)
    not_applicable_checks: int = Field(default=0, ge=0)
    slo_spec: SloSpec | None = None

    @model_validator(mode="after")
    def _validate_counts(self) -> GoodputSummary:
        issues = validate_goodput_summary(self)
        if issues:
            raise ValueError(f"CONTRADICTORY_GOODPUT_COUNTS: {'; '.join(issues)}")
        return self


class GateConfig(BaseModel):
    """Runtime / operational gate toggles wired into formal suite execution."""

    require_zero_recompilations: bool = False
    require_recompilation_telemetry: bool = True
    health_generate_probe: bool = False
    allow_unsupported_health_generate: bool = False
    health_generate_path: str = "/health_generate"
    kv_checksum_ref: str | None = None
    kv_checksum_restored: str | None = None
    kv_checksum_endpoint_path: str = "/v1/kv_checksums"
    metrics_url: str | None = None


class ScenarioSpec(BaseModel):
    """Declarative serving benchmark scenario (concurrency sweep or RPS sweep)."""

    scenario_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    input_tokens: int = Field(ge=16)
    output_tokens: int = Field(ge=1)
    prefix_hit_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    concurrency: int = Field(default=1, ge=1)
    num_requests: int | None = Field(default=None, ge=1)
    arrival_rate_rps: float | None = Field(default=None, gt=0.0)
    weight: float = Field(default=1.0, gt=0.0)
    cold_jit_check: bool = Field(
        default=False,
        description="Run a second warm pass if true to detect cold Triton/graph JIT jitter.",
    )
    ignore_eos: bool = True
    slo: SloSpec | None = None

    @model_validator(mode="after")
    def _resolve_num_requests(self) -> ScenarioSpec:
        if self.num_requests is None:
            self.num_requests = self.concurrency
        if self.arrival_rate_rps is not None and self.num_requests < 2:
            raise ValueError("num_requests must be >= 2 when arrival_rate_rps is set")
        return self


class AgentTraceSloSpec(BaseModel):
    """Multi-turn coding-agent trace specification with strict TTFT/TPOT SLO budgets."""

    ttft_slo_ms: float = Field(default=5000.0, gt=0.0)
    tpot_slo_ms: float = Field(default=40.0, gt=0.0)
    min_median_user_tps: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional per-turn minimum decode speed (tok/s) for strict SLO compliance.",
    )
    num_sessions: int = Field(default=8, ge=1)
    turns_per_session: int = Field(default=8, ge=2)
    system_prompt_tokens: int = Field(default=2048, ge=64)
    turn_delta_tokens: int = Field(default=1024, ge=32)
    output_tokens: int = Field(default=128, ge=1)
    compaction_turn: int | None = Field(
        default=5,
        ge=2,
        description="1-based turn index where context compaction rewrites history prefix.",
    )
    fork_turn: int | None = Field(
        default=3,
        ge=2,
        description="1-based turn index where a parallel sub-agent branch forks off.",
    )
    tool_pause_s: float = Field(default=0.0, ge=0.0)
    max_concurrency: int = Field(default=8, ge=1)


class AgentTraceGoodputMetrics(BaseModel):
    """Measured strict-SLO goodput and KV reuse telemetry over a multi-turn agent trace."""

    suite_id: str
    ttft_slo_ms: float
    tpot_slo_ms: float
    min_median_user_tps: float = 0.0
    num_sessions: int
    total_turns: int
    completed_turns: int
    slo_compliant_turns: int
    strict_slo_goodput_ratio: float
    goodput_output_tps: float
    goodput_tps_per_gpu: float
    total_prompt_tokens: int
    reusable_prompt_tokens: int
    actual_cached_tokens: int
    lost_kv_reuse_ratio: float
    prefix_cache_hit_rate: float
    l1_hit_rate: float | None = None
    l2_hit_rate: float | None = None
    swa_l2_bytes_saved_pct: float | None = None
    compaction_events: int = 0
    fork_events: int = 0
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    median_user_tps: float
    wall_s: float


class SuiteSpec(BaseModel):
    """Full declarative evaluation suite combining fail-stop gates and serving scenarios."""

    suite_id: str = Field(min_length=1)
    description: str = ""
    protocol_version: str | None = None
    gates: list[GateCaseSpec] = Field(default_factory=list)
    gate_config: GateConfig | None = None
    scenarios: list[ScenarioSpec] = Field(default_factory=list)
    slo: SloSpec | None = None
    agent_trace: AgentTraceSloSpec | None = None
    cold_jit_ratio_threshold: float = Field(default=1.25, gt=1.0)

    def effective_gates(self) -> list[GateCaseSpec]:
        return self.gates or default_gate_specs()

    def required_gate_kinds(self) -> dict[str, str]:
        required: dict[str, str] = {}
        for gate in self.effective_gates():
            if gate.case_id in required:
                raise ValueError(f"Duplicate gate ID: {gate.case_id}")
            required[gate.case_id] = gate.kind
        if self.gate_config is not None:
            runtime_checks = (
                (self.gate_config.health_generate_probe, "health_generate_probe"),
                (self.gate_config.require_zero_recompilations, "zero_runtime_recompilations"),
                (self.gate_config.kv_checksum_ref is not None, "kv_checksum_parity"),
            )
            for enabled, gate_id in runtime_checks:
                if enabled:
                    if gate_id in required:
                        raise ValueError(f"Conflicting runtime gate ID: {gate_id}")
                    required[gate_id] = gate_id
        return required

    def required_gate_ids(self) -> list[str]:
        return list(self.required_gate_kinds())

    def compute_digest(self) -> str:
        """Deterministic SHA-256 digest of the declarative suite measurement contract."""
        payload = {
            "suite_id": self.suite_id,
            "protocol_version": self.protocol_version,
            "gates": [g.model_dump(exclude_none=True) for g in self.effective_gates()],
            "gate_config": (
                self.gate_config.model_dump(exclude_none=True)
                if self.gate_config is not None
                else None
            ),
            "slo": self.slo.model_dump(exclude_none=True) if self.slo is not None else None,
            "scenarios": [
                {
                    "scenario_id": s.scenario_id,
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "prefix_hit_ratio": s.prefix_hit_ratio,
                    "concurrency": s.concurrency,
                    "num_requests": s.num_requests,
                    "arrival_rate_rps": s.arrival_rate_rps,
                    "weight": s.weight,
                    "ignore_eos": s.ignore_eos,
                    "slo": s.slo.model_dump(exclude_none=True) if s.slo is not None else None,
                }
                for s in self.scenarios
            ],
            "agent_trace": (
                self.agent_trace.model_dump(exclude_none=True)
                if self.agent_trace is not None
                else None
            ),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"sha256:{hashlib.sha256(raw).hexdigest()}"


class ScenarioMetrics(BaseModel):
    """Measured latency, throughput, cache-hit, Goodput, and concurrency metrics for one scenario.

    SSE gap / ITL / TPOT / E2EL semantics (aligned with Nebula):
    - ``ttft_*_ms``: Time To First Token (ms).
    - ``tpot_*_ms``: Time Per Output Token (ms), decode span / max(output_tokens - 1, 1).
    - ``itl_p99_ms``: P99 normalized per-token Inter-Token Latency (ms).
    - ``e2el_*_ms``: End-to-End Request Latency (ms), request wall_s * 1000.
    - ``sse_gap_p50_ms`` / ``sse_gap_p99_ms``: P50 / P99 raw inter-frame SSE chunk gap (ms;
      aligns with Nebula ``p99_sse_chunk_gap``).
    - ``sse_gap_max_ms``: Max raw inter-frame SSE chunk gap (ms; aligns with Nebula
      ``max_sse_chunk_gap``).
    - ``effective_concurrency_active_mean`` (and legacy alias ``effective_concurrency_mean``):
      Time-weighted active stream concurrency divided by active union span.
    - ``effective_concurrency_wall_mean``: Time-weighted active stream concurrency divided by
      wall span ``max(last_token_ts) - min(first_token_ts)``.
    - ``stream_active_ratio``: ``active_union_span / wall_span`` in ``[0.0, 1.0]``.
    """

    scenario_id: str
    title: str
    num_requests: int
    completed_requests: int
    avg_input_tokens: float
    avg_cached_tokens: float
    total_output_tokens: int
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    itl_p99_ms: float
    output_tps: float
    wall_s: float
    completion_rate: float
    failed_requests: int | None = None
    error_rate: float | None = None
    timing_violations: int = Field(default=0, ge=0)
    output_cap_violations: int | None = Field(default=None, ge=0)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    concurrency: int | None = None
    prefix_hit_ratio: float | None = None
    scenario_name: str | None = None
    weight: float | None = Field(default=None, gt=0.0)
    effective_slo: SloSpec | None = None
    slo_override_applied: bool | None = None
    e2el_mean_ms: float | None = None
    e2el_p99_ms: float | None = None
    sse_gap_p50_ms: float | None = None
    sse_gap_p99_ms: float | None = None
    sse_gap_max_ms: float | None = None
    goodput: GoodputSummary | None = None
    effective_concurrency_mean: float | None = None
    effective_concurrency_active_mean: float | None = None
    effective_concurrency_wall_mean: float | None = None
    stream_active_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    effective_concurrency_max: int | None = None

    @property
    def measured_output_tps(self) -> float | None:
        """Recompute from the recorded counters at the runner's output precision."""
        if not math.isfinite(self.wall_s) or self.wall_s <= 0 or self.total_output_tokens < 0:
            return None
        return round(self.total_output_tokens / self.wall_s, 2)

    @model_validator(mode="after")
    def _sync_effective_concurrency_mean(self) -> ScenarioMetrics:
        legacy = self.effective_concurrency_mean
        active = self.effective_concurrency_active_mean
        if legacy is not None and active is not None:
            if not math.isclose(legacy, active, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Conflicting effective_concurrency_mean ({legacy}) vs "
                    f"effective_concurrency_active_mean ({active})"
                )
        elif active is not None:
            self.effective_concurrency_mean = active
        elif legacy is not None:
            self.effective_concurrency_active_mean = legacy
        return self


class ColdJitFinding(BaseModel):
    """Warning emitted when cold pass TTFT substantially exceeds warm steady-state TTFT."""

    scenario_id: str
    cold_ttft_ms: float
    warm_ttft_ms: float
    ratio: float
    message: str


class TelemetryAnomaly(BaseModel):
    """Detected streaming telemetry defect or comparability violation."""

    scenario_id: str
    code: Literal[
        "TPOT_NEAR_ZERO",
        "TTFT_DOMINATES_WALL",
        "ZERO_OUTPUT_TOKENS",
        "CONCURRENCY_OVERLAP_MISMATCH",
        "SLO_CONTRACT_MISMATCH",
        "MISSING_SCENARIO",
        "DUPLICATE_SCENARIO",
        "UNDECLARED_SCENARIO",
        "SCENARIO_SAMPLE_COUNT_MISMATCH",
        "SCENARIO_WEIGHT_MISMATCH",
        "SUITE_IDENTITY_MISMATCH",
        "INSUFFICIENT_SUITE_EVIDENCE",
        "GOODPUT_WALL_TIME_MISMATCH",
        "GOODPUT_SCENARIO_COUNT_MISMATCH",
        "GOODPUT_RECEIPT_AGGREGATE_MISMATCH",
        "NON_FINITE_METRIC",
        "OUTPUT_TPS_WALL_TIME_MISMATCH",
        "OUTPUT_TOKENS_EXCEED_SCENARIO_CAP",
        "COMPLETION_RATE_MISMATCH",
        "TRUSTED_SLO_CONTRACT_VIOLATION",
        "MISSING_SUITE_IDENTITY_EVIDENCE",
        "MISSING_REQUIRED_GATE",
        "DUPLICATE_GATE_RESULT",
        "CONTRADICTORY_GATE_SUMMARY",
        "EMPTY_GATE_EVIDENCE",
        "GATE_KIND_MISMATCH",
        "REQUEST_TIMING_MISMATCH",
    ]
    message: str
    source: Literal["candidate", "incumbent", "competitor", "comparison"] = "candidate"


class NoiseCalibrationV1(BaseModel):
    """Self-calibrated hardware/quantization noise floor from c=1 vs c=N on the incumbent."""

    calibration_concurrency: int = Field(default=6, ge=2)
    baseline_mean_prob_diff: float = Field(default=0.0, ge=0.0)
    baseline_p95_prob_diff: float = Field(default=0.0, ge=0.0)
    baseline_weighted_kl: float = Field(default=0.0, ge=0.0)
    baseline_mean_js: float = Field(default=0.0, ge=0.0)
    baseline_max_token_kl: float = Field(default=0.0, ge=0.0)
    tol_mean_prob_diff: float = Field(default=0.025, gt=0.0)
    tol_p95_prob_diff: float = Field(default=0.095, gt=0.0)
    tol_weighted_kl: float = Field(default=0.025, gt=0.0)
    tol_mean_js: float = Field(default=0.02, gt=0.0)
    tol_max_token_kl: float = Field(default=0.25, gt=0.0)


class BaselineDriftAssessment(BaseModel):
    """Detection verdict for systematic thermal/allocator drift below an outlier baseline."""

    drift_suspected: bool = False
    sample_count: int = 0
    accepted_value: float = 0.0
    recent_mean_value: float = 0.0
    rel_deltas_pct: list[float] = Field(default_factory=list)
    cluster_spread_pct: float = 0.0
    direction: Literal["max", "min"] = "max"
    recommended_action: Literal["none", "recalibrate_incumbent"] = "none"
    reason: str = ""


class LogprobDriftResult(BaseModel):
    """High-sensitivity token distribution drift check (for lossless/quantized verification)."""

    passed: bool
    mode: Literal["free_running", "teacher_forced"] = "free_running"
    num_prompts: int = 0
    num_tokens_compared: int = 0
    exact_top1_match_rate: float = 1.0
    mean_js_divergence: float = 0.0
    max_token_kl: float = 0.0
    mean_abs_logprob_diff: float = 0.0
    mean_prob_diff: float = 0.0
    p95_prob_diff: float = 0.0
    mean_weighted_kl: float = 0.0
    prefix_aligned_tokens: int = 0
    prefix_mean_js_divergence: float = 0.0
    prefix_max_token_kl: float = 0.0
    cascading_drift_detected: bool = False
    require_bit_exact: bool = False
    bit_exact_matched: bool = False
    calibration: NoiseCalibrationV1 | None = None
    reason: str = ""


class BootstrapInterval(BaseModel):
    """Non-parametric bootstrap confidence interval for repeated-run gain estimation."""

    metric: str
    mean_pct: float
    ci95_low_pct: float
    ci95_high_pct: float
    statistically_significant: bool


class ReceiptV1(BaseModel):
    """Immutable, sanitized Receipt v1 contract shared between evalith and evolith."""

    schema_version: Literal["evalith.receipt.v1"] = "evalith.receipt.v1"
    evalith_version: str = EVALITH_VERSION
    run_id: str
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    suite_id: str
    suite_digest: str | None = None
    protocol_version: str | None = None
    slo_override: SloSpec | None = None
    receipt_kind: Literal["certification", "measurement", "diagnostic"] = "certification"
    certification_eligible: bool = True
    certification_block_reasons: list[str] = Field(default_factory=list)
    fingerprint: EngineFingerprint
    render_fingerprint: str | None = None
    gates: GateSuiteResult
    scenarios: list[ScenarioMetrics] = Field(default_factory=list)
    goodput: GoodputSummary | None = None
    cold_jit_findings: list[ColdJitFinding] = Field(default_factory=list)
    telemetry_anomalies: list[TelemetryAnomaly] = Field(default_factory=list)
    logprob_drift: LogprobDriftResult | None = None
    agent_trace: AgentTraceGoodputMetrics | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _sync_render_fingerprint(self) -> ReceiptV1:
        fp_rf = (self.fingerprint.render_fingerprint or "").strip() or None
        rec_rf = (self.render_fingerprint or "").strip() or None
        if fp_rf is not None and rec_rf is not None and fp_rf != rec_rf:
            raise ValueError(
                f"Conflicting render_fingerprint values: receipt={rec_rf!r} vs fingerprint={fp_rf!r}"
            )
        resolved = rec_rf if rec_rf is not None else fp_rf
        self.render_fingerprint = resolved
        self.fingerprint.render_fingerprint = resolved
        return self

    def scenario_map(self) -> dict[str, ScenarioMetrics]:
        return {s.scenario_id: s for s in self.scenarios}


class RegressionPolicy(BaseModel):
    """Deterministic admission thresholds for candidate vs incumbent evaluation."""

    max_tps_regression_pct: float = Field(
        default=3.0,
        ge=0.0,
        description="Maximum allowed per-scenario output TPS drop (%) before REJECTED.",
    )
    max_ttft_regression_pct: float = Field(
        default=5.0,
        ge=0.0,
        description="Maximum allowed per-scenario TTFT increase (%) before REJECTED.",
    )
    max_tpot_regression_pct: float = Field(
        default=5.0,
        ge=0.0,
        description="Maximum allowed per-scenario TPOT increase (%) before REJECTED.",
    )
    max_itl_p99_regression_pct: float = Field(
        default=25.0,
        ge=0.0,
        description="Maximum allowed per-scenario ITL p99 increase (%) when >= min_itl_p99_gate_ms.",
    )
    min_itl_p99_gate_ms: float = Field(
        default=50.0,
        ge=0.0,
        description="Ignore relative ITL p99 regression below this absolute ms noise floor.",
    )
    max_itl_p99_absolute_ms: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional hard cap on per-scenario ITL p99 (ms) to catch decode stalls.",
    )
    min_weighted_tps_gain_pct: float = Field(
        default=1.0,
        ge=0.0,
        description="Minimum weighted TPS gain (%) to earn ACCEPTED over incumbent.",
    )
    max_goodput_regression_pct: float | None = Field(
        default=3.0,
        ge=0.0,
        description="Maximum allowed Agent-Trace or request-level Goodput drop (%) before REJECTED.",
    )
    min_slo_pass_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum request-level joint SLO pass rate (0..1).",
    )
    strict_evidence: bool = Field(
        default=False,
        description=(
            "Require complete Goodput, suite identity (suite_digest + protocol_version), and "
            "render_fingerprint evidence on both candidate and incumbent; reject missing, "
            "zero-sample, or incomplete evidence."
        ),
    )
    require_trusted_suite: bool = Field(
        default=False,
        description=(
            "Require trusted_suite to be provided to evaluate_verdict; reject comparisons "
            "lacking an authoritative suite contract."
        ),
    )
    max_lost_kv_reuse_regression_pct: float = Field(
        default=5.0,
        ge=0.0,
        description="Maximum allowed percentage-point increase in lost_kv_reuse_ratio before REJECTED.",
    )
    min_completion_rate: float = Field(default=0.99, gt=0.0, le=1.0)
    require_gates_pass: bool = True
    reject_telemetry_anomalies: bool = True
    max_concurrency_overlap_ratio: float = Field(
        default=1.5,
        gt=1.0,
        description="Flag CONCURRENCY_OVERLAP_MISMATCH when max/min effective_concurrency_mean >= ratio.",
    )
    reject_concurrency_overlap_mismatch: bool = Field(
        default=False,
        description="If true, reject comparisons when effective stream concurrency diverges beyond ratio.",
    )
    fail_on_render_fingerprint_mismatch: bool = Field(
        default=True,
        description=(
            "Fail-stop (REJECTED) when candidate and incumbent have differing render_fingerprint "
            "values or one-sided missing render_fingerprint (unless allow_legacy_missing_rf1=True)."
        ),
    )
    allow_legacy_missing_rf1: bool = Field(
        default=False,
        description=(
            "Explicit opt-out allowing one-sided missing render_fingerprint when "
            "fail_on_render_fingerprint_mismatch=True."
        ),
    )
    require_render_fingerprint: bool = Field(
        default=False,
        description=(
            "Require non-null render_fingerprint on both candidate and incumbent "
            "(blocks even when both sides are None)."
        ),
    )


class ScenarioDelta(BaseModel):
    """Per-scenario comparison between candidate, incumbent, and optional competitor."""

    scenario_id: str
    title: str
    candidate_ttft_ms: float
    candidate_tpot_ms: float
    candidate_itl_p99_ms: float = 0.0
    candidate_sse_gap_p99_ms: float | None = None
    candidate_sse_gap_max_ms: float | None = None
    candidate_tps: float
    candidate_goodput_qps: float | None = None
    candidate_slo_pass_rate: float | None = None
    candidate_effective_concurrency_mean: float | None = None
    candidate_effective_concurrency_active_mean: float | None = None
    candidate_effective_concurrency_wall_mean: float | None = None
    candidate_stream_active_ratio: float | None = None
    incumbent_ttft_ms: float | None = None
    incumbent_tpot_ms: float | None = None
    incumbent_itl_p99_ms: float | None = None
    incumbent_sse_gap_p99_ms: float | None = None
    incumbent_sse_gap_max_ms: float | None = None
    incumbent_tps: float | None = None
    incumbent_goodput_qps: float | None = None
    incumbent_slo_pass_rate: float | None = None
    incumbent_effective_concurrency_mean: float | None = None
    incumbent_effective_concurrency_active_mean: float | None = None
    incumbent_effective_concurrency_wall_mean: float | None = None
    incumbent_stream_active_ratio: float | None = None
    vs_incumbent_ttft_pct: float | None = None
    vs_incumbent_tpot_pct: float | None = None
    vs_incumbent_itl_p99_pct: float | None = None
    vs_incumbent_tps_pct: float | None = None
    vs_incumbent_goodput_qps_pct: float | None = None
    competitor_ttft_ms: float | None = None
    competitor_tpot_ms: float | None = None
    competitor_itl_p99_ms: float | None = None
    competitor_tps: float | None = None
    vs_competitor_ttft_pct: float | None = None
    vs_competitor_tpot_pct: float | None = None
    vs_competitor_itl_p99_pct: float | None = None
    vs_competitor_tps_pct: float | None = None
    concurrency_overlap_mismatch: bool = False
    telemetry_anomalous: bool = False
    regressed: bool = False
    regression_reasons: list[str] = Field(default_factory=list)


class ComparisonVerdict(BaseModel):
    """Structured admission verdict comparing candidate against incumbent and competitor."""

    schema_version: Literal["evalith.verdict.v1"] = "evalith.verdict.v1"
    status: VerdictStatus
    weighted_tps_gain_pct: float | None = None
    weighted_goodput_gain_pct: float | None = None
    agent_trace_goodput_gain_pct: float | None = None
    gates_passed: bool
    render_fingerprint_mismatch: bool = False
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    cold_jit_warnings: list[ColdJitFinding] = Field(default_factory=list)
    telemetry_anomalies: list[TelemetryAnomaly] = Field(default_factory=list)
    deltas: list[ScenarioDelta] = Field(default_factory=list)


class DeployProfileSpec(BaseModel):
    """Declarative remote Docker overlay deployment profile (kept free of secrets/IPs)."""

    profile_id: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    hardware: str = Field(min_length=1)
    model: str = Field(min_length=1)
    tp_size: int = Field(ge=1)
    total_host_gpus: int = Field(default=8, ge=1)
    allowed_gpu_ids: list[int] | None = Field(
        default=None,
        description="Optional allowlist of GPU indices that may be allocated if free.",
    )
    docker_image: str = Field(min_length=1)
    docker_gpus: bool = Field(
        default=False,
        description="Pass `--gpus device=<ids>` to `docker run` (required on NVIDIA hosts whose default Docker runtime is `runc`).",
    )
    model_host_dir: str = Field(min_length=1)
    model_container_dir: str = "/model"
    container_repo_root: str = "/opt/zstep"
    serve_port: int = Field(default=18192, ge=1024, le=65535)
    ready_timeout_s: int = Field(default=900, ge=30)
    shm_size: str = "128g"
    env: dict[str, str] = Field(default_factory=dict)
    extra_mounts: list[str] = Field(
        default_factory=list,
        description=(
            "Optional extra Docker bind mounts (`host:container[:ro]`), e.g. Ascend driver/npu-smi."
        ),
    )
    serve_args: list[str] = Field(default_factory=list)
    cache_env_keys: tuple[str, ...] = (
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
        "HF_HOME",
    )
