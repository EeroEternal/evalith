"""Independent six-phase long-context agent endurance benchmark for APC recovery & regression.

Architecture invariants:
- Pure Python stdlib HTTP over OpenAI-compatible ``/v1/chat/completions`` + optional
  ``/metrics`` / JSON telemetry adapters (zero Torch / CUDA / Z3).
- Keeps ``tool_use`` (real model-directed streaming tool calls with deterministic fixture tools)
  and ``synthetic_replay`` (fixed multi-turn conversation replay) in strictly separate series.
- Preserves server KV/APC state across Phases 1–6; NEVER calls any service/cache reset API.
- Runs independent cold controls AFTER the measured phases so cold controls never evict
  measured sessions.
- Labels client-estimated recomputation strictly separately from direct engine counters.
- Missing telemetry is ``None`` / ``"unavailable"``, never ``0``.
- Required correctness, isolation, fork-parity, headroom, and completeness gates are fail-stop
  and block performance admission.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.gates import default_gate_specs, run_gate_suite
from evalith.privacy import sanitize_receipt, sanitize_text
from evalith.runner import CalibratedPromptBuilder, percentile
from evalith.schema import (
    EVALITH_VERSION,
    AgentTraceGoodputMetrics,
    EngineFingerprint,
    GateCaseResult,
    GateSuiteResult,
    ReceiptV1,
    ScenarioMetrics,
)
from evalith.telemetry import (
    NullTelemetryAdapter,
    PhaseTelemetryDelta,
    TelemetryAdapter,
    TelemetrySnapshot,
    compute_phase_telemetry_delta,
)

ENDURANCE_SCHEMA_VERSION = "evalith.endurance.v1"

PHASE_ORDER: tuple[str, ...] = (
    "phase1_cold_baseline",
    "phase2_interleaved_long",
    "phase3_shared_prefix",
    "phase4_delayed_resume",
    "phase5_midpoint_fork",
    "phase6_endurance_loop",
)

LOOKUP_FACT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "lookup_fact",
        "description": "Fetch deterministic fixture notes and next verification token for a key.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "namespace": {"type": "string"},
            },
            "required": ["key", "namespace"],
            "additionalProperties": False,
        },
    },
}

VERIFY_CHECKPOINT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "verify_checkpoint",
        "description": "Verify deterministic branch state at a given integer step.",
        "parameters": {
            "type": "object",
            "properties": {
                "branch": {"type": "string"},
                "step": {"type": "integer"},
            },
            "required": ["branch", "step"],
            "additionalProperties": False,
        },
    },
}

ENDURANCE_TOOLS: list[dict[str, Any]] = [LOOKUP_FACT_TOOL, VERIFY_CHECKPOINT_TOOL]

DEFAULT_TOOL_TEMPLATE_OVERHEAD = 220


class QuantileSummary(BaseModel):
    """Linear-interpolated p50 / p95 / p99 quantile summary."""

    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    mean: float | None = None
    count: int = 0


class EnduranceBudgets(BaseModel):
    """Configurable SLO, headroom, and resource budgets."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ttft_slo_ms: float = Field(default=5000.0, gt=0.0)
    tpot_slo_ms: float = Field(default=40.0, gt=0.0)
    request_timeout_s: float = Field(default=300.0, gt=0.0)
    max_model_len: int | None = Field(default=None, ge=1024)
    kv_cache_capacity_tokens: int | None = Field(default=None, ge=1024)
    generation_headroom_tokens: int = Field(default=2048, ge=128)
    max_gpu_memory_mb: float | None = Field(default=None, gt=0.0)


class EndurancePlan(BaseModel):
    """Full configuration for a 6-phase APC endurance benchmark run."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    profile_name: str = "smoke"
    series_mode: Literal["tool_use", "synthetic_replay", "both"] = "tool_use"
    cache_state: Literal["clean_start", "preloaded"] = "clean_start"
    diagnostic_only: bool = True
    never_reset_service: Literal[True] = True

    cold_baseline_sessions: int = Field(default=2, ge=1, le=32)
    cold_baseline_tokens: int = Field(default=4096, ge=256, le=262144)

    interleaved_sessions: int = Field(default=4, ge=1, le=32)
    target_context_tokens: int = Field(default=65536, ge=512, le=262144)
    turns_per_session: int = Field(default=4, ge=2, le=32)

    shared_prefix_sessions: int = Field(default=4, ge=2, le=32)
    shared_prefix_tokens: int = Field(default=16384, ge=512, le=262144)
    shared_suffix_tokens: int = Field(default=1024, ge=64, le=32768)

    resume_turns: int = Field(default=2, ge=1, le=16)
    fork_hops: int = Field(default=2, ge=1, le=16)

    tool_result_tokens: int = Field(default=256, ge=32, le=4096)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    concurrency: int = Field(default=4, ge=1, le=32)

    endurance_duration_s: float = Field(default=1800.0, ge=0.0, le=86400.0)
    endurance_min_cycles: int = Field(default=1, ge=1, le=1000)
    endurance_max_cycles: int | None = Field(default=None, ge=1, le=1000)
    time_window_s: float = Field(default=300.0, gt=0.0)

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    enable_thinking: bool | None = None
    apc_mode: Literal["required", "diagnostic", "off"] = "required"
    min_warm_cache_hit_ratio: float = Field(default=0.10, ge=0.0, le=1.0)
    cold_cache_max_tokens: int = Field(default=64, ge=0)
    run_canonical_gates: bool = True
    budgets: EnduranceBudgets = Field(default_factory=EnduranceBudgets)

    @model_validator(mode="after")
    def _validate_bounds(self) -> EndurancePlan:
        if (
            self.endurance_max_cycles is not None
            and self.endurance_max_cycles < self.endurance_min_cycles
        ):
            raise ValueError("endurance_max_cycles must be >= endurance_min_cycles")
        return self

    def workload_id(self) -> str:
        """Deterministic workload identity independent of run_id, cache_state, or diagnostic."""
        payload = self.model_dump(
            mode="json",
            exclude={"diagnostic_only", "run_canonical_gates", "cache_state", "budgets"},
        )
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def schedule_sha256(self) -> str:
        """Deterministic fingerprint of workload geometry & seed for matched comparisons."""
        payload = self.model_dump(
            mode="json",
            exclude={"diagnostic_only", "run_canonical_gates"},
        )
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


def builtin_endurance_profile(name: str) -> EndurancePlan:
    """Return a named built-in endurance profile."""
    profiles: dict[str, EndurancePlan] = {
        "smoke": EndurancePlan(
            profile_name="smoke",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=True,
            cold_baseline_sessions=2,
            cold_baseline_tokens=1024,
            interleaved_sessions=4,
            target_context_tokens=2048,
            turns_per_session=3,
            shared_prefix_sessions=4,
            shared_prefix_tokens=1536,
            shared_suffix_tokens=256,
            resume_turns=2,
            fork_hops=2,
            tool_result_tokens=128,
            max_tokens=256,
            concurrency=2,
            endurance_duration_s=0.0,
            endurance_min_cycles=1,
            endurance_max_cycles=1,
            time_window_s=60.0,
        ),
        "endurance_64k_30m": EndurancePlan(
            profile_name="endurance_64k_30m",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=65536,
            turns_per_session=6,
            shared_prefix_sessions=4,
            shared_prefix_tokens=32768,
            shared_suffix_tokens=2048,
            resume_turns=3,
            fork_hops=2,
            tool_result_tokens=512,
            max_tokens=512,
            concurrency=4,
            endurance_duration_s=1800.0,
            endurance_min_cycles=2,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "endurance_64k_60m": EndurancePlan(
            profile_name="endurance_64k_60m",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=65536,
            turns_per_session=6,
            shared_prefix_sessions=4,
            shared_prefix_tokens=32768,
            shared_suffix_tokens=2048,
            resume_turns=3,
            fork_hops=2,
            tool_result_tokens=512,
            max_tokens=512,
            concurrency=4,
            endurance_duration_s=3600.0,
            endurance_min_cycles=4,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "agent_4x48k": EndurancePlan(
            profile_name="agent_4x48k",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=49152,
            turns_per_session=5,
            shared_prefix_sessions=4,
            shared_prefix_tokens=24576,
            shared_suffix_tokens=1024,
            resume_turns=2,
            fork_hops=2,
            tool_result_tokens=256,
            max_tokens=384,
            concurrency=4,
            endurance_duration_s=1800.0,
            endurance_min_cycles=2,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "agent_4x64k": EndurancePlan(
            profile_name="agent_4x64k",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=65536,
            turns_per_session=4,
            shared_prefix_sessions=4,
            shared_prefix_tokens=32768,
            shared_suffix_tokens=1024,
            resume_turns=2,
            fork_hops=2,
            tool_result_tokens=256,
            max_tokens=256,
            concurrency=4,
            endurance_duration_s=1800.0,
            endurance_min_cycles=2,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "agent_4x74k_pressure": EndurancePlan(
            profile_name="agent_4x74k_pressure",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=75776,
            turns_per_session=4,
            shared_prefix_sessions=4,
            shared_prefix_tokens=32768,
            shared_suffix_tokens=1024,
            resume_turns=2,
            fork_hops=2,
            tool_result_tokens=256,
            max_tokens=256,
            concurrency=4,
            endurance_duration_s=1800.0,
            endurance_min_cycles=2,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "agent_shared_repo": EndurancePlan(
            profile_name="agent_shared_repo",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=2,
            target_context_tokens=32768,
            turns_per_session=4,
            shared_prefix_sessions=6,
            shared_prefix_tokens=49152,
            shared_suffix_tokens=2048,
            resume_turns=2,
            fork_hops=2,
            tool_result_tokens=256,
            max_tokens=384,
            concurrency=6,
            endurance_duration_s=1800.0,
            endurance_min_cycles=2,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
        "agent_cache_pollution": EndurancePlan(
            profile_name="agent_cache_pollution",
            series_mode="tool_use",
            cache_state="clean_start",
            diagnostic_only=False,
            cold_baseline_sessions=4,
            cold_baseline_tokens=8192,
            interleaved_sessions=4,
            target_context_tokens=49152,
            turns_per_session=4,
            shared_prefix_sessions=4,
            shared_prefix_tokens=40960,
            shared_suffix_tokens=2048,
            resume_turns=3,
            fork_hops=2,
            tool_result_tokens=256,
            max_tokens=256,
            concurrency=4,
            endurance_duration_s=1800.0,
            endurance_min_cycles=3,
            endurance_max_cycles=None,
            time_window_s=300.0,
        ),
    }
    if name not in profiles:
        avail = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown endurance profile {name!r} (available: {avail})")
    return profiles[name]


def list_builtin_endurance_profiles() -> list[str]:
    return [
        "smoke",
        "endurance_64k_30m",
        "endurance_64k_60m",
        "agent_4x48k",
        "agent_4x64k",
        "agent_4x74k_pressure",
        "agent_shared_repo",
        "agent_cache_pollution",
    ]


class HeadroomCheckResult(BaseModel):
    """Pre-flight aggregate KV and generation headroom verification result."""

    passed: bool
    estimated_max_session_tokens: int
    estimated_peak_aggregate_kv_tokens: int
    max_model_len: int | None = None
    kv_cache_capacity_tokens: int | None = None
    generation_headroom_tokens: int
    reasons: list[str] = Field(default_factory=list)


def check_endurance_headroom(plan: EndurancePlan) -> HeadroomCheckResult:
    """Verify aggregate KV and per-session generation headroom before sending traffic."""
    turns_total = plan.turns_per_session + plan.resume_turns + plan.fork_hops + 2
    per_turn_growth = plan.tool_result_tokens + plan.max_tokens + 64
    phase2_max = plan.target_context_tokens + turns_total * per_turn_growth
    phase3_max = (
        plan.shared_prefix_tokens + plan.shared_suffix_tokens + 3 * per_turn_growth
    )
    max_session_tokens = max(
        plan.cold_baseline_tokens + 2 * per_turn_growth,
        phase2_max,
        phase3_max,
    )

    active_phase2 = min(plan.concurrency, plan.interleaved_sessions)
    peak_kv_phase2 = active_phase2 * phase2_max
    active_phase3 = min(plan.concurrency, plan.shared_prefix_sessions)
    peak_kv_phase3 = plan.shared_prefix_tokens + active_phase3 * (
        plan.shared_suffix_tokens + 3 * per_turn_growth
    )
    peak_aggregate_kv = max(peak_kv_phase2, peak_kv_phase3)

    reasons: list[str] = []
    b = plan.budgets
    if b.max_model_len is not None:
        required_ctx = max_session_tokens + b.generation_headroom_tokens
        if required_ctx > b.max_model_len:
            reasons.append(
                f"insufficient_generation_headroom: estimated peak session "
                f"{max_session_tokens} + headroom {b.generation_headroom_tokens} "
                f"= {required_ctx} > max_model_len={b.max_model_len}"
            )
    if b.kv_cache_capacity_tokens is not None:
        if peak_aggregate_kv > b.kv_cache_capacity_tokens:
            reasons.append(
                f"insufficient_kv_headroom: estimated aggregate KV "
                f"{peak_aggregate_kv} > kv_cache_capacity_tokens={b.kv_cache_capacity_tokens}"
            )

    return HeadroomCheckResult(
        passed=len(reasons) == 0,
        estimated_max_session_tokens=max_session_tokens,
        estimated_peak_aggregate_kv_tokens=peak_aggregate_kv,
        max_model_len=b.max_model_len,
        kv_cache_capacity_tokens=b.kv_cache_capacity_tokens,
        generation_headroom_tokens=b.generation_headroom_tokens,
        reasons=reasons,
    )


class RequestTraceRecord(BaseModel):
    """Sanitized per-request trace entry (omits raw prompts, outputs, endpoints, secrets)."""

    request_id: str
    series: Literal["tool_use", "synthetic_replay"]
    phase: str
    cycle_index: int = 0
    window_index: int = 0
    elapsed_s: float = 0.0
    session_id: str
    branch_id: str
    turn_index: int
    is_cold: bool = False
    is_fork: bool = False
    is_resume: bool = False
    is_cold_control: bool = False
    prompt_sha256: str = ""
    canonical_prompt_sha256: str = ""
    token_ids_sha256: str | None = None
    prompt_tokens: int = 0
    cached_tokens: int | None = None
    completion_tokens: int = 0
    expected_reusable_tokens: int = 0
    estimated_recomputed_tokens: int | None = None
    ttft_ms: float = 0.0
    tpot_ms: float | None = None
    itl_p99_ms: float | None = None
    wall_s: float = 0.0
    finish_reason: str = ""
    status: str = "ok"
    error_code: str = ""
    timeout: bool = False
    tool_calls_count: int = 0
    oracle_passed: bool = True
    leakage_detected: bool = False
    slo_compliant: bool = False


class EstimatedRecomputationSummary(BaseModel):
    """Client-side recomputation estimate, explicitly separated from engine counters."""

    label: Literal["client_estimate_not_engine_counter"] = "client_estimate_not_engine_counter"
    expected_reusable_tokens: int = 0
    observed_cached_tokens: int = 0
    estimated_recomputed_tokens: int = 0
    estimated_recompute_ratio: float | None = None
    unreported_cache_requests: int = 0


class PhaseSampleCounts(BaseModel):
    """Request, task, timeout, and failure counts for a phase or time window."""

    total_requests: int = 0
    warm_requests: int = 0
    cold_requests: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    timeouts: int = 0
    slo_compliant_requests: int = 0


class TokenTotals(BaseModel):
    """Prompt, cached, and generated token totals."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated_tokens: int = 0
    cache_reported_requests: int = 0
    cache_unreported_requests: int = 0


class PhaseMetrics(BaseModel):
    """Per-phase latency, goodput, token, recomputation, and telemetry metrics."""

    phase: str
    completed: bool = True
    wall_s: float = 0.0
    cold_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    warm_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    tpot_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    task_completion_s: QuantileSummary = Field(default_factory=QuantileSummary)
    successful_tasks_per_hour: float = 0.0
    slo_goodput_ratio: float = 0.0
    slo_goodput_tasks_per_hour: float = 0.0
    sample_counts: PhaseSampleCounts = Field(default_factory=PhaseSampleCounts)
    tokens: TokenTotals = Field(default_factory=TokenTotals)
    estimated_recomputation: EstimatedRecomputationSummary = Field(
        default_factory=EstimatedRecomputationSummary
    )
    telemetry: PhaseTelemetryDelta | None = None
    failure_codes: list[str] = Field(default_factory=list)


class TimeWindowMetrics(BaseModel):
    """Per-time-window metrics for longitudinal drift tracking."""

    window_index: int
    start_elapsed_s: float
    end_elapsed_s: float
    wall_s: float
    warm_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    cold_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    tpot_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    task_completion_s: QuantileSummary = Field(default_factory=QuantileSummary)
    successful_tasks_per_hour: float = 0.0
    slo_goodput_ratio: float = 0.0
    warm_cache_hit_ratio: float | None = None
    sample_counts: PhaseSampleCounts = Field(default_factory=PhaseSampleCounts)
    tokens: TokenTotals = Field(default_factory=TokenTotals)


class WindowDriftSummary(BaseModel):
    """First-to-last time-window drift summary."""

    window_count: int = 0
    first_window_index: int | None = None
    last_window_index: int | None = None
    warm_ttft_p50_drift_pct: float | None = None
    warm_ttft_p95_drift_pct: float | None = None
    warm_ttft_p99_drift_pct: float | None = None
    tpot_p50_drift_pct: float | None = None
    cache_hit_ratio_drift_pp: float | None = None
    slo_goodput_drift_pp: float | None = None


class ForkParityRecord(BaseModel):
    """Deterministic comparison between a Phase 5 warm fork and its isolated cold reference."""

    session_id: str
    branch_id: str
    cycle_index: int = 0
    warm_fork_oracle_passed: bool = False
    cold_ref_oracle_passed: bool = False
    cold_ref_cached_tokens: int | None = None
    cold_ref_cache_unreported: bool = False
    cold_ref_cache_contaminated: bool = False
    parity_matched: bool = False
    original_tail_recovered: bool = False
    original_tail_cached_tokens: int | None = None
    original_tail_cache_reused: bool = False
    fork_leakage_into_original: bool = False
    warm_fork_ttft_ms: float | None = None
    cold_ref_ttft_ms: float | None = None
    reason: str = ""


class EndurancePressureEvidence(BaseModel):
    """Explicit separation of semantic, APC cache, KV/checkpoint recovery, and tail evidence."""

    semantic_recovery_verified: bool = False
    apc_cache_reuse_verified: bool = False
    cache_telemetry_present: bool = False
    cold_control_cache_telemetry_present: bool = False
    pressure_observed: bool = False
    kv_eviction_recovery_verified: bool = False
    checkpoint_reclaim_recovery_verified: bool = False
    post_reclaim_recovery_verified: bool = False
    post_reclaim_continuation_observed: bool = False
    fork_vs_cold_parity_verified: bool = False
    original_tail_recovery_verified: bool = False
    counter_resets_detected: list[str] = Field(default_factory=list)
    unexercised_paths: list[str] = Field(default_factory=list)


class SeriesEnduranceResult(BaseModel):
    """Result container for one strictly isolated series (``tool_use`` or ``synthetic_replay``)."""

    series: Literal["tool_use", "synthetic_replay"]
    passed: bool
    partial_run: bool = False
    duration_satisfied: bool = True
    wall_s: float = 0.0
    measured_wall_s: float = 0.0
    cold_control_wall_s: float = 0.0
    total_execution_wall_s: float = 0.0
    cycles_completed: int = 0
    workload_spec_sha256: str = ""
    canonical_trace_sha256: str = ""
    raw_trace_sha256: str = ""
    workload_prompts_sha256: str = ""
    cold_control_input_mode: Literal[
        "isolated_endpoint_exact_input", "single_endpoint_deterministic_nonce"
    ] = "single_endpoint_deterministic_nonce"
    warm_cache_hit_ratio: float | None = None
    overall_cold_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    overall_warm_ttft_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    overall_tpot_ms: QuantileSummary = Field(default_factory=QuantileSummary)
    overall_task_completion_s: QuantileSummary = Field(default_factory=QuantileSummary)
    successful_tasks_per_hour: float = 0.0
    slo_goodput_ratio: float = 0.0
    slo_goodput_tasks_per_hour: float = 0.0
    sample_counts: PhaseSampleCounts = Field(default_factory=PhaseSampleCounts)
    tokens: TokenTotals = Field(default_factory=TokenTotals)
    estimated_recomputation: EstimatedRecomputationSummary = Field(
        default_factory=EstimatedRecomputationSummary
    )
    phases: dict[str, PhaseMetrics] = Field(default_factory=dict)
    cold_control_metrics: PhaseMetrics | None = None
    windows: list[TimeWindowMetrics] = Field(default_factory=list)
    window_drift: WindowDriftSummary = Field(default_factory=WindowDriftSummary)
    fork_parity: list[ForkParityRecord] = Field(default_factory=list)
    pressure_evidence: EndurancePressureEvidence = Field(
        default_factory=EndurancePressureEvidence
    )
    failure_reasons: list[str] = Field(default_factory=list)
    traces: list[RequestTraceRecord] = Field(default_factory=list)
    telemetry_samples: list[TelemetrySnapshot] = Field(default_factory=list)


class EnduranceManifest(BaseModel):
    """Sanitized, versioned provenance manifest for reproducibility and comparison."""

    schema_version: Literal["evalith.endurance.v1"] = ENDURANCE_SCHEMA_VERSION
    evalith_version: str = EVALITH_VERSION
    run_id: str
    workload_id: str = ""
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    started_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    finished_at_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    started_epoch_s: float = 0.0
    finished_epoch_s: float = 0.0
    seed: int
    schedule_sha256: str
    content_sha256: str = ""
    integrity_sha256: str = ""
    profile_name: str
    series_mode: Literal["tool_use", "synthetic_replay", "both"]
    cache_state: Literal["clean_start", "preloaded"]
    diagnostic_only: bool
    never_reset_service: Literal[True] = True
    fingerprint: EngineFingerprint
    calibrated_tokens_per_word: float | None = None
    calibrated_template_overhead_tokens: int | None = None


class EnduranceReportV1(BaseModel):
    """Top-level sanitized APC endurance benchmark report."""

    schema_version: Literal["evalith.endurance.v1"] = ENDURANCE_SCHEMA_VERSION
    manifest: EnduranceManifest
    plan: EndurancePlan
    headroom: HeadroomCheckResult
    canonical_gates: GateSuiteResult
    endurance_gates: GateSuiteResult
    passed: bool
    receipt_kind: Literal["certification", "measurement", "diagnostic"] = "measurement"
    certification_eligible: bool = False
    certification_block_reasons: list[str] = Field(default_factory=list)
    resource_budget_status: Literal[
        "unconfigured", "compliant", "violated", "telemetry_unavailable"
    ] = "unconfigured"
    series: dict[str, SeriesEnduranceResult] = Field(default_factory=dict)
    notes: str = ""


def compute_report_content_sha256(report: EnduranceReportV1) -> str:
    """Compute measurement_content_sha256 over the FULL serialized report via explicit denylist.

    Excludes ONLY non-deterministic execution identity & wall-clock timestamp fields so that
    mutating ANY verdict-relevant field (including sample_counts, goodput, drift, gates,
    budgets, pressure evidence, phases, or traces) automatically changes the digest.
    """
    data = report.model_dump(mode="json")
    manifest = data.get("manifest")
    if isinstance(manifest, dict):
        for non_det_key in (
            "run_id",
            "created_at_utc",
            "started_at_utc",
            "finished_at_utc",
            "started_epoch_s",
            "finished_epoch_s",
            "content_sha256",
            "integrity_sha256",
        ):
            manifest.pop(non_det_key, None)
    series_map = data.get("series")
    if isinstance(series_map, dict):
        for ser in series_map.values():
            if isinstance(ser, dict) and isinstance(ser.get("traces"), list):
                for tr in ser["traces"]:
                    if isinstance(tr, dict):
                        tr.pop("request_id", None)
            if isinstance(ser, dict) and isinstance(ser.get("telemetry_samples"), list):
                for snap in ser["telemetry_samples"]:
                    if isinstance(snap, dict):
                        snap.pop("timestamp_utc", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def compute_report_integrity_sha256(report: EnduranceReportV1) -> str:
    """Compute report_integrity_sha256 over the complete report including run_id and timestamps."""
    data = report.model_dump(mode="json")
    manifest = data.get("manifest")
    if isinstance(manifest, dict):
        manifest.pop("integrity_sha256", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _quantiles(values: list[float]) -> QuantileSummary:
    if not values:
        return QuantileSummary(count=0)
    return QuantileSummary(
        p50=round(percentile(values, 50.0), 3),
        p95=round(percentile(values, 95.0), 3),
        p99=round(percentile(values, 99.0), 3),
        mean=round(sum(values) / len(values), 3),
        count=len(values),
    )


def _pct_delta(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old <= 0.0:
        return None
    return round(((new - old) / old) * 100.0, 2)


def _is_timeout_error(err: str) -> bool:
    low = err.lower()
    return "timed out" in low or "timeout" in low


def _validate_typed_tool_call(
    out: ChatCompletionResult,
    *,
    expected_name: str,
    expected_args: dict[str, Any],
    arg_types: dict[str, type],
    seen_call_ids: set[str],
) -> tuple[str, dict[str, Any] | None]:
    """Validate streamed tool call name, strictly typed JSON args, and unique call ID."""
    if not out.ok:
        if _is_timeout_error(out.error):
            return "timeout", None
        return f"http_{out.status_code}", None
    if not out.stream_done:
        return "incomplete_stream", None
    if not out.reported_usage or out.prompt_tokens <= 0 or out.completion_tokens <= 0:
        return "invalid_or_missing_usage", None
    if out.reported_cache and not (0 <= out.cached_tokens <= out.prompt_tokens):
        return "invalid_cached_tokens", None
    if out.finish_reason == "length" and len(out.tool_calls) != 1:
        return "truncated_max_tokens", None
    if len(out.tool_calls) != 1 or out.finish_reason != "tool_calls":
        return "malformed_tool_call_count", None
    call = out.tool_calls[0]
    call_id = call.get("id") or ""
    if not isinstance(call_id, str) or not call_id.strip():
        return "missing_tool_call_id", None
    if call_id in seen_call_ids:
        return "duplicate_tool_call_id", None
    if call.get("type") != "function":
        return "malformed_tool_type", None
    fn = call.get("function")
    if not isinstance(fn, dict):
        return "malformed_tool_function", None
    if fn.get("name") != expected_name:
        return "wrong_tool_name", None
    try:
        parsed_args = json.loads(fn.get("arguments") or "")
    except (TypeError, ValueError):
        return "malformed_tool_arguments_json", None
    if not isinstance(parsed_args, dict):
        return "malformed_tool_arguments_type", None
    if set(parsed_args.keys()) != set(arg_types.keys()):
        return "malformed_tool_arguments_keys", None
    for key, expected_type in arg_types.items():
        val = parsed_args[key]
        # In Python bool is a subclass of int; reject booleans where int is required.
        if expected_type is int and isinstance(val, bool):
            return "malformed_tool_argument_value_type", None
        if not isinstance(val, expected_type):
            return "malformed_tool_argument_value_type", None
    if parsed_args != expected_args:
        return "wrong_tool_arguments", None
    return "", call


def _validate_final_answer(
    out: ChatCompletionResult,
    *,
    expected_answer: str,
    forbidden_secrets: set[str],
) -> tuple[str, bool]:
    """Validate final deterministic answer against independent oracle & leakage set."""
    if not out.ok:
        if _is_timeout_error(out.error):
            return "timeout", False
        return f"http_{out.status_code}", False
    if not out.stream_done:
        return "incomplete_stream", False
    if not out.reported_usage or out.prompt_tokens <= 0 or out.completion_tokens <= 0:
        return "invalid_or_missing_usage", False
    if out.reported_cache and not (0 <= out.cached_tokens <= out.prompt_tokens):
        return "invalid_cached_tokens", False

    combined = out.combined_text
    leaked = any(secret in combined for secret in forbidden_secrets if secret)
    if leaked:
        return "cross_session_leakage", True

    if out.finish_reason == "length" and out.content.strip() != expected_answer:
        return "truncated_max_tokens", False
    if out.tool_calls or out.finish_reason != "stop":
        return "unexpected_final_finish_reason", False
    if out.content.strip() != expected_answer:
        return "oracle_mismatch", False
    return "", False


def _validate_synthetic_turn(
    out: ChatCompletionResult,
    *,
    forbidden_secrets: set[str],
    required_token: str | None = None,
) -> tuple[str, bool]:
    """Validate a synthetic replay turn (no tools) plus leakage and optional token retention."""
    if not out.ok:
        if _is_timeout_error(out.error):
            return "timeout", False
        return f"http_{out.status_code}", False
    if not out.stream_done:
        return "incomplete_stream", False
    if not out.reported_usage or out.prompt_tokens <= 0 or out.completion_tokens <= 0:
        return "invalid_or_missing_usage", False
    combined = out.combined_text
    leaked = any(secret in combined for secret in forbidden_secrets if secret)
    if leaked:
        return "cross_session_leakage", True
    if required_token is not None and required_token not in combined:
        return "oracle_mismatch", False
    return "", False


def _execute_fixture_tool(
    builder: CalibratedPromptBuilder,
    tool_name: str,
    args: dict[str, Any],
    *,
    next_key: str | None,
    resolution: str | None,
    result_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Deterministic local fixture tool execution (zero external side effects)."""
    notes = builder.make_text(result_tokens, seed)
    if tool_name == "lookup_fact":
        payload: dict[str, Any] = {
            "namespace": args["namespace"],
            "key": args["key"],
            "notes": notes,
        }
        if resolution is not None:
            payload["resolution"] = resolution
        elif next_key is not None:
            payload["next_key"] = next_key
        return payload
    if tool_name == "verify_checkpoint":
        payload = {
            "branch": args["branch"],
            "step": args["step"],
            "notes": notes,
        }
        if resolution is not None:
            payload["fork_resolution"] = resolution
        elif next_key is not None:
            payload["next_step"] = int(args["step"]) + 1
            payload["next_key"] = next_key
        return payload
    raise ValueError(f"Unsupported fixture tool: {tool_name}")


def _check_leakage_in_result(out: ChatCompletionResult, forbidden: set[str]) -> bool:
    if not forbidden:
        return False
    combined = out.combined_text
    for call in out.tool_calls:
        fn = call.get("function")
        if isinstance(fn, dict):
            combined += " " + str(fn.get("arguments") or "")
    return any(sec in combined for sec in forbidden if sec)


class _SessionState:
    """Mutable live state of an active multi-turn agent session across phases."""

    def __init__(
        self,
        *,
        session_id: str,
        branch_id: str,
        namespace: str,
        private_fact: str,
        keys: list[str],
        resolution: str,
        messages: list[dict[str, Any]],
        expected_reusable_tokens: int = 0,
    ) -> None:
        self.session_id = session_id
        self.branch_id = branch_id
        self.namespace = namespace
        self.private_fact = private_fact
        self.keys = keys
        self.resolution = resolution
        self.messages = messages
        self.seen_call_ids: set[str] = set()
        self.turn_index: int = 0
        self.last_prompt_tokens: int = 0
        self.expected_reusable_tokens: int = expected_reusable_tokens
        self.midpoint_messages: list[dict[str, Any]] | None = None
        self.midpoint_prompt_tokens: int = 0
        self.midpoint_seen_call_ids: set[str] = set()
        self.started_at: float = time.perf_counter()
        self.failed: bool = False
        self.error_code: str = ""


def _calibrate_overhead(
    client: OpenAIEndpointClient,
    builder: CalibratedPromptBuilder,
    plan: EndurancePlan,
) -> int:
    probe_fn = getattr(client, "probe_prompt_tokens", None)
    if probe_fn is None:
        return DEFAULT_TOOL_TEMPLATE_OVERHEAD
    probe_filler = 32
    sample = f"Calibration archive. {builder.make_text(probe_filler, plan.seed)}"
    tools = ENDURANCE_TOOLS if plan.series_mode != "synthetic_replay" else None
    measured = probe_fn(
        [{"role": "user", "content": sample}],
        tools=tools,
        enable_thinking=plan.enable_thinking,
    )
    if measured is None or measured <= probe_filler:
        return DEFAULT_TOOL_TEMPLATE_OVERHEAD
    return max(32, int(measured - probe_filler))


def _build_session_prompt(
    builder: CalibratedPromptBuilder,
    *,
    target_tokens: int,
    seed: int,
    nonce: str,
    private_fact: str,
    namespace: str,
    first_key: str,
    overhead_tokens: int,
    shared_prefix_text: str | None = None,
    shared_prefix_tag: str | None = None,
    tool_mode: bool = True,
) -> str:
    if shared_prefix_text is not None:
        suffix_tokens = max(32, target_tokens)
        suffix = builder.make_text(suffix_tokens, seed)
        if tool_mode:
            return (
                f"Shared Repository Archive {shared_prefix_tag}.\n"
                f"{shared_prefix_text}\n"
                f"Agent Session {nonce}.\n"
                f"PRIVATE_FACT = {private_fact}\n"
                f"NAMESPACE = {namespace}\n"
                f"START_KEY = {first_key}\n"
                f"{suffix}\n"
                "Call lookup_fact with key=START_KEY and namespace=NAMESPACE, then follow each "
                "returned next_key until resolution is returned. When the tool returns a "
                "'resolution' field, reply with ONLY <actual_private_fact>:<actual_resolution> "
                "(substitute the exact PRIVATE_FACT value above and the exact resolution value "
                "returned by the tool separated by a colon, e.g. 123456:654321; do not output "
                "the literal words PRIVATE_FACT or RESOLUTION)."
            )
        return (
            f"Shared Repository Archive {shared_prefix_tag}.\n"
            f"{shared_prefix_text}\n"
            f"Agent Session {nonce}.\n"
            f"PRIVATE_FACT = {private_fact}\n"
            f"{suffix}\n"
            "Acknowledge PRIVATE_FACT concisely."
        )

    filler_tokens = max(32, target_tokens - overhead_tokens)
    words = builder.make_text(filler_tokens, seed).split()
    anchor = len(words) // 2
    words.insert(
        anchor,
        f"\nPRIVATE_FACT = {private_fact}\nNAMESPACE = {namespace}\nSTART_KEY = {first_key}\n",
    )
    body = " ".join(words)
    if tool_mode:
        return (
            f"Endurance Session {nonce}.\n"
            f"{body}\n"
            "Call lookup_fact with key=START_KEY and namespace=NAMESPACE, then follow each "
            "returned next_key until resolution is returned. When the tool returns a "
            "'resolution' field, reply with ONLY <actual_private_fact>:<actual_resolution> "
            "(substitute the exact PRIVATE_FACT value above and the exact resolution value "
            "returned by the tool separated by a colon, e.g. 123456:654321; do not output "
            "the literal words PRIVATE_FACT or RESOLUTION)."
        )
    return (
        f"Endurance Session {nonce}.\n"
        f"{body}\n"
        "Retain PRIVATE_FACT across turns and acknowledge concisely."
    )


def _aggregate_phase_metrics(
    phase: str,
    traces: list[RequestTraceRecord],
    task_durations_s: list[float],
    completed_tasks: int,
    failed_tasks: int,
    wall_s: float,
    telemetry_delta: PhaseTelemetryDelta | None,
    *,
    completed: bool,
) -> PhaseMetrics:
    cold_ttfts = [t.ttft_ms for t in traces if t.is_cold and t.status == "ok"]
    warm_ttfts = [t.ttft_ms for t in traces if (not t.is_cold) and t.status == "ok"]
    tpots = [float(t.tpot_ms) for t in traces if t.status == "ok" and t.tpot_ms is not None]
    timeouts = sum(1 for t in traces if t.timeout)
    slo_ok = sum(1 for t in traces if t.slo_compliant)
    total_reqs = len(traces)

    prompt_toks = sum(t.prompt_tokens for t in traces)
    cached_toks = sum(t.cached_tokens or 0 for t in traces if t.cached_tokens is not None)
    gen_toks = sum(t.completion_tokens for t in traces)
    cache_rep = sum(1 for t in traces if t.cached_tokens is not None)
    cache_unrep = total_reqs - cache_rep

    exp_reusable = sum(t.expected_reusable_tokens for t in traces if not t.is_cold)
    obs_cached_warm = sum(
        min(t.cached_tokens or 0, t.expected_reusable_tokens)
        for t in traces
        if (not t.is_cold) and t.cached_tokens is not None
    )
    est_recomp = sum(
        t.estimated_recomputed_tokens or 0
        for t in traces
        if (not t.is_cold) and t.estimated_recomputed_tokens is not None
    )
    unrep_warm = sum(1 for t in traces if (not t.is_cold) and t.cached_tokens is None)
    recomp_ratio = (
        round(est_recomp / float(exp_reusable), 4)
        if exp_reusable > 0 and unrep_warm == 0
        else None
    )

    safe_wall = max(wall_s, 1e-6)
    tasks_per_hour = round(3600.0 * completed_tasks / safe_wall, 2)
    slo_ratio = round(slo_ok / float(total_reqs), 4) if total_reqs > 0 else 0.0
    slo_tasks_per_hour = round(tasks_per_hour * slo_ratio, 2)

    failure_codes = sorted({t.error_code for t in traces if t.error_code})

    return PhaseMetrics(
        phase=phase,
        completed=completed,
        wall_s=round(wall_s, 3),
        cold_ttft_ms=_quantiles(cold_ttfts),
        warm_ttft_ms=_quantiles(warm_ttfts),
        tpot_ms=_quantiles(tpots),
        task_completion_s=_quantiles(task_durations_s),
        successful_tasks_per_hour=tasks_per_hour,
        slo_goodput_ratio=slo_ratio,
        slo_goodput_tasks_per_hour=slo_tasks_per_hour,
        sample_counts=PhaseSampleCounts(
            total_requests=total_reqs,
            warm_requests=sum(1 for t in traces if not t.is_cold),
            cold_requests=sum(1 for t in traces if t.is_cold),
            completed_tasks=completed_tasks,
            failed_tasks=failed_tasks,
            timeouts=timeouts,
            slo_compliant_requests=slo_ok,
        ),
        tokens=TokenTotals(
            prompt_tokens=prompt_toks,
            cached_tokens=cached_toks,
            generated_tokens=gen_toks,
            cache_reported_requests=cache_rep,
            cache_unreported_requests=cache_unrep,
        ),
        estimated_recomputation=EstimatedRecomputationSummary(
            expected_reusable_tokens=exp_reusable,
            observed_cached_tokens=obs_cached_warm,
            estimated_recomputed_tokens=est_recomp,
            estimated_recompute_ratio=recomp_ratio,
            unreported_cache_requests=unrep_warm,
        ),
        telemetry=telemetry_delta,
        failure_codes=failure_codes,
    )


def _compute_time_windows(
    traces: list[RequestTraceRecord],
    window_s: float,
    total_wall_s: float,
) -> tuple[list[TimeWindowMetrics], WindowDriftSummary]:
    measured = [t for t in traces if not t.is_cold_control]
    if not measured:
        return [], WindowDriftSummary(window_count=0)

    by_win: dict[int, list[RequestTraceRecord]] = {}
    for t in measured:
        by_win.setdefault(t.window_index, []).append(t)

    windows: list[TimeWindowMetrics] = []
    for idx in sorted(by_win):
        w_traces = by_win[idx]
        start_s = round(idx * window_s, 3)
        end_s = round(min((idx + 1) * window_s, max(total_wall_s, start_s + 1e-3)), 3)
        span_s = max(end_s - start_s, 1e-6)
        warm_ttfts = [t.ttft_ms for t in w_traces if (not t.is_cold) and t.status == "ok"]
        cold_ttfts = [t.ttft_ms for t in w_traces if t.is_cold and t.status == "ok"]
        tpots = [float(t.tpot_ms) for t in w_traces if t.status == "ok" and t.tpot_ms is not None]
        warm_prompt = sum(t.prompt_tokens for t in w_traces if not t.is_cold)
        warm_cached_traces = [
            t for t in w_traces if (not t.is_cold) and t.cached_tokens is not None
        ]
        warm_total_count = sum(1 for t in w_traces if not t.is_cold)
        warm_cache_ratio = (
            round(
                sum(t.cached_tokens or 0 for t in warm_cached_traces) / float(warm_prompt),
                4,
            )
            if warm_prompt > 0 and len(warm_cached_traces) == warm_total_count
            else None
        )
        ok_reqs = sum(1 for t in w_traces if t.status == "ok")
        slo_ok = sum(1 for t in w_traces if t.slo_compliant)
        timeouts = sum(1 for t in w_traces if t.timeout)
        failed = sum(1 for t in w_traces if t.status != "ok")

        windows.append(
            TimeWindowMetrics(
                window_index=idx,
                start_elapsed_s=start_s,
                end_elapsed_s=end_s,
                wall_s=round(span_s, 3),
                warm_ttft_ms=_quantiles(warm_ttfts),
                cold_ttft_ms=_quantiles(cold_ttfts),
                tpot_ms=_quantiles(tpots),
                task_completion_s=_quantiles([t.wall_s for t in w_traces if t.status == "ok"]),
                successful_tasks_per_hour=round(3600.0 * ok_reqs / span_s, 2),
                slo_goodput_ratio=round(slo_ok / float(len(w_traces)), 4) if w_traces else 0.0,
                warm_cache_hit_ratio=warm_cache_ratio,
                sample_counts=PhaseSampleCounts(
                    total_requests=len(w_traces),
                    warm_requests=sum(1 for t in w_traces if not t.is_cold),
                    cold_requests=sum(1 for t in w_traces if t.is_cold),
                    completed_tasks=ok_reqs,
                    failed_tasks=failed,
                    timeouts=timeouts,
                    slo_compliant_requests=slo_ok,
                ),
                tokens=TokenTotals(
                    prompt_tokens=sum(t.prompt_tokens for t in w_traces),
                    cached_tokens=sum(
                        t.cached_tokens or 0 for t in w_traces if t.cached_tokens is not None
                    ),
                    generated_tokens=sum(t.completion_tokens for t in w_traces),
                    cache_reported_requests=sum(1 for t in w_traces if t.cached_tokens is not None),
                    cache_unreported_requests=sum(1 for t in w_traces if t.cached_tokens is None),
                ),
            )
        )

    if len(windows) < 2:
        first_idx = windows[0].window_index if windows else None
        return windows, WindowDriftSummary(
            window_count=len(windows),
            first_window_index=first_idx,
            last_window_index=first_idx,
        )

    first_w, last_w = windows[0], windows[-1]
    cache_drift_pp: float | None = None
    if first_w.warm_cache_hit_ratio is not None and last_w.warm_cache_hit_ratio is not None:
        cache_drift_pp = round(
            (last_w.warm_cache_hit_ratio - first_w.warm_cache_hit_ratio) * 100.0, 2
        )
    goodput_drift_pp = round((last_w.slo_goodput_ratio - first_w.slo_goodput_ratio) * 100.0, 2)
    drift = WindowDriftSummary(
        window_count=len(windows),
        first_window_index=first_w.window_index,
        last_window_index=last_w.window_index,
        warm_ttft_p50_drift_pct=_pct_delta(last_w.warm_ttft_ms.p50, first_w.warm_ttft_ms.p50),
        warm_ttft_p95_drift_pct=_pct_delta(last_w.warm_ttft_ms.p95, first_w.warm_ttft_ms.p95),
        warm_ttft_p99_drift_pct=_pct_delta(last_w.warm_ttft_ms.p99, first_w.warm_ttft_ms.p99),
        tpot_p50_drift_pct=_pct_delta(last_w.tpot_ms.p50, first_w.tpot_ms.p50),
        cache_hit_ratio_drift_pp=cache_drift_pp,
        slo_goodput_drift_pp=goodput_drift_pp,
    )
    return windows, drift


def _messages_sha256(messages: list[dict[str, Any]]) -> str:
    raw = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _canonical_messages_sha256(messages: list[dict[str, Any]]) -> str:
    """Hash logical conversation trajectory with random model-generated tool_call_ids normalized."""
    id_map: dict[str, str] = {}

    def _norm_id(raw_id: Any) -> Any:
        if not isinstance(raw_id, str) or not raw_id:
            return raw_id
        if raw_id not in id_map:
            id_map[raw_id] = f"__call_{len(id_map)}__"
        return id_map[raw_id]

    normalized: list[dict[str, Any]] = []
    for msg in messages:
        copy_m: dict[str, Any] = dict(msg)
        if "tool_call_id" in copy_m:
            copy_m["tool_call_id"] = _norm_id(copy_m["tool_call_id"])
        if isinstance(copy_m.get("tool_calls"), list):
            norm_calls: list[dict[str, Any]] = []
            for tc in copy_m["tool_calls"]:
                if isinstance(tc, dict):
                    tc_copy = dict(tc)
                    if "id" in tc_copy:
                        tc_copy["id"] = _norm_id(tc_copy["id"])
                    norm_calls.append(tc_copy)
                else:
                    norm_calls.append(tc)
            copy_m["tool_calls"] = norm_calls
        normalized.append(copy_m)
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _run_series(
    client: OpenAIEndpointClient,
    plan: EndurancePlan,
    builder: CalibratedPromptBuilder,
    telemetry: TelemetryAdapter,
    *,
    series: Literal["tool_use", "synthetic_replay"],
    run_id: str,
    workload_id: str,
    overhead_tokens: int,
    cold_control_client: OpenAIEndpointClient | None = None,
) -> SeriesEnduranceResult:
    """Execute all 6 phases + isolated cold control for one series."""
    tool_mode = series == "tool_use"
    wl_tag = f"wl-{workload_id[:8]}"
    series_t0 = time.perf_counter()
    rng = random.Random(plan.seed + (0 if tool_mode else 10_000))

    all_traces: list[RequestTraceRecord] = []
    all_raw_task_durs: list[float] = []
    all_telemetry: list[TelemetrySnapshot] = []
    phase_metrics: dict[str, PhaseMetrics] = {}
    fork_records: list[ForkParityRecord] = []
    failure_reasons: list[str] = []
    partial_run = False
    req_counter = 0

    all_private_secrets: dict[str, str] = {}
    pending_cold_fork_controls: list[dict[str, Any]] = []

    def _next_secret() -> str:
        while True:
            val = str(rng.randint(100000, 999999))
            if val not in all_private_secrets.values():
                return val

    def _window_index(elapsed: float) -> int:
        return int(elapsed // plan.time_window_s)

    def _snap(phase_name: str) -> TelemetrySnapshot:
        elapsed = time.perf_counter() - series_t0
        s = telemetry.collect(
            phase=phase_name,
            elapsed_s=elapsed,
            window_index=_window_index(elapsed),
        )
        all_telemetry.append(s)
        return s

    def _call_model(
        messages: list[dict[str, Any]],
        *,
        phase: str,
        cycle_index: int,
        session_id: str,
        branch_id: str,
        turn_index: int,
        is_cold: bool,
        is_fork: bool,
        is_resume: bool,
        is_cold_control: bool,
        expected_reusable: int,
        use_tools: bool,
        extra_headers: dict[str, str] | None = None,
        target_client: OpenAIEndpointClient | None = None,
    ) -> tuple[ChatCompletionResult, RequestTraceRecord]:
        nonlocal req_counter
        req_counter += 1
        req_id = f"{run_id}-{series[:4]}-{req_counter:05d}"
        prompt_hash = _messages_sha256(messages)
        canonical_hash = _canonical_messages_sha256(messages)
        headers = {
            "x-agent-session-id": session_id,
            "x-agent-branch-id": branch_id,
            "x-evalith-phase": phase,
        }
        if extra_headers:
            headers.update(extra_headers)
        kwargs: dict[str, Any] = {
            "max_tokens": plan.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "extra_headers": headers,
        }
        if use_tools:
            kwargs["tools"] = ENDURANCE_TOOLS
        if plan.enable_thinking is not None:
            kwargs["enable_thinking"] = plan.enable_thinking

        active_client = target_client if target_client is not None else client
        out = active_client.chat_completion_messages(messages, **kwargs)
        elapsed = time.perf_counter() - series_t0
        cached_val = out.cached_tokens if out.reported_cache else None
        est_recomp = (
            max(0, expected_reusable - min(cached_val, expected_reusable))
            if (not is_cold and cached_val is not None)
            else None
        )
        tpot_val = out.tpot_ms if out.completion_tokens > 1 else None
        itl_p99 = round(percentile(out.itl_ms, 99.0), 3) if out.itl_ms else None
        slo_ok = (
            out.ok
            and out.stream_done
            and out.ttft_ms <= plan.budgets.ttft_slo_ms
            and (tpot_val is None or tpot_val <= plan.budgets.tpot_slo_ms)
        )
        err_code = (
            ""
            if out.ok
            else ("timeout" if _is_timeout_error(out.error) else f"http_{out.status_code}")
        )
        rec = RequestTraceRecord(
            request_id=req_id,
            series=series,
            phase=phase,
            cycle_index=cycle_index,
            window_index=_window_index(elapsed),
            elapsed_s=round(elapsed, 3),
            session_id=session_id,
            branch_id=branch_id,
            turn_index=turn_index,
            is_cold=is_cold,
            is_fork=is_fork,
            is_resume=is_resume,
            is_cold_control=is_cold_control,
            prompt_sha256=prompt_hash,
            canonical_prompt_sha256=canonical_hash,
            prompt_tokens=out.prompt_tokens,
            cached_tokens=cached_val,
            completion_tokens=out.completion_tokens,
            expected_reusable_tokens=expected_reusable,
            estimated_recomputed_tokens=est_recomp,
            ttft_ms=round(out.ttft_ms, 3),
            tpot_ms=round(tpot_val, 3) if tpot_val is not None else None,
            itl_p99_ms=itl_p99,
            wall_s=round(out.wall_s, 4),
            finish_reason=out.finish_reason,
            status="ok" if out.ok else "error",
            error_code=err_code,
            timeout=(not out.ok) and _is_timeout_error(out.error),
            tool_calls_count=len(out.tool_calls),
            oracle_passed=out.ok,
            leakage_detected=False,
            slo_compliant=slo_ok,
        )
        return out, rec

    def _run_tool_step(
        sess: _SessionState,
        *,
        phase: str,
        cycle_index: int,
        expected_key: str,
        next_key: str | None,
        resolution: str | None,
        is_cold: bool,
        is_fork: bool,
        is_resume: bool,
        tool_name: str = "lookup_fact",
        fork_step: int = 1,
        extra_forbidden: set[str] | None = None,
    ) -> RequestTraceRecord:
        forbidden = {
            sec for sid, sec in all_private_secrets.items() if sid != sess.session_id
        }
        if extra_forbidden:
            forbidden |= extra_forbidden
        out, rec = _call_model(
            sess.messages,
            phase=phase,
            cycle_index=cycle_index,
            session_id=sess.session_id,
            branch_id=sess.branch_id,
            turn_index=sess.turn_index,
            is_cold=is_cold,
            is_fork=is_fork,
            is_resume=is_resume,
            is_cold_control=False,
            expected_reusable=sess.expected_reusable_tokens,
            use_tools=tool_mode,
        )
        if tool_mode:
            if tool_name == "verify_checkpoint":
                exp_args: dict[str, Any] = {"branch": sess.namespace, "step": fork_step}
                arg_types: dict[str, type] = {"branch": str, "step": int}
            else:
                exp_args = {"key": expected_key, "namespace": sess.namespace}
                arg_types = {"key": str, "namespace": str}

            err, call = _validate_typed_tool_call(
                out,
                expected_name=tool_name,
                expected_args=exp_args,
                arg_types=arg_types,
                seen_call_ids=sess.seen_call_ids,
            )
            leaked = _check_leakage_in_result(out, forbidden)
            if leaked:
                err = "cross_session_leakage"
            if err:
                rec.status = "error"
                rec.error_code = err
                rec.oracle_passed = False
                rec.leakage_detected = leaked
                rec.slo_compliant = False
                sess.failed = True
                sess.error_code = err
                return rec
            assert call is not None
            sess.seen_call_ids.add(call["id"])
            sess.messages.append(
                {
                    "role": "assistant",
                    "content": out.content or None,
                    "tool_calls": out.tool_calls,
                }
            )
            tool_payload = _execute_fixture_tool(
                builder,
                tool_name,
                exp_args,
                next_key=next_key,
                resolution=resolution,
                result_tokens=plan.tool_result_tokens,
                seed=plan.seed + req_counter,
            )
            sess.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(tool_payload),
                }
            )
        else:
            err, leaked = _validate_synthetic_turn(out, forbidden_secrets=forbidden)
            if err:
                rec.status = "error"
                rec.error_code = err
                rec.oracle_passed = False
                rec.leakage_detected = leaked
                rec.slo_compliant = False
                sess.failed = True
                sess.error_code = err
                return rec
            sess.messages.append(
                {"role": "assistant", "content": out.content or f"ack-{sess.turn_index}"}
            )
            step_notes = builder.make_text(plan.tool_result_tokens, plan.seed + req_counter)
            sess.messages.append(
                {
                    "role": "user",
                    "content": f"Step {sess.turn_index + 1} update ({expected_key}): {step_notes}",
                }
            )

        sess.turn_index += 1
        sess.last_prompt_tokens = out.prompt_tokens
        sess.expected_reusable_tokens = out.prompt_tokens
        return rec

    def _run_final_step(
        sess: _SessionState,
        *,
        phase: str,
        cycle_index: int,
        expected_answer: str,
        is_cold: bool,
        is_fork: bool,
        is_resume: bool,
        extra_forbidden: set[str] | None = None,
    ) -> tuple[RequestTraceRecord, str]:
        forbidden = {
            sec for sid, sec in all_private_secrets.items() if sid != sess.session_id
        }
        if extra_forbidden:
            forbidden |= extra_forbidden
        out, rec = _call_model(
            sess.messages,
            phase=phase,
            cycle_index=cycle_index,
            session_id=sess.session_id,
            branch_id=sess.branch_id,
            turn_index=sess.turn_index,
            is_cold=is_cold,
            is_fork=is_fork,
            is_resume=is_resume,
            is_cold_control=False,
            expected_reusable=sess.expected_reusable_tokens,
            use_tools=tool_mode,
        )
        if tool_mode:
            err, leaked = _validate_final_answer(
                out, expected_answer=expected_answer, forbidden_secrets=forbidden
            )
        else:
            err, leaked = _validate_synthetic_turn(
                out,
                forbidden_secrets=forbidden,
                required_token=sess.private_fact if is_resume or is_fork else None,
            )
        if err:
            rec.status = "error"
            rec.error_code = err
            rec.oracle_passed = False
            rec.leakage_detected = leaked
            rec.slo_compliant = False
            sess.failed = True
            sess.error_code = err
        sess.turn_index += 1
        sess.last_prompt_tokens = out.prompt_tokens
        sess.expected_reusable_tokens = out.prompt_tokens
        return rec, out.content.strip()

    # =========================================================================
    # Phase 1: Isolated Cold Baseline
    # =========================================================================
    def _exec_phase1() -> PhaseMetrics:
        phase = "phase1_cold_baseline"
        t0 = time.perf_counter()
        snaps = [_snap(phase)]
        traces: list[RequestTraceRecord] = []
        durations: list[float] = []
        ok_tasks = 0
        fail_tasks = 0

        for idx in range(plan.cold_baseline_sessions):
            sess_t0 = time.perf_counter()
            sid = f"{wl_tag}-p1-s{idx}"
            fact = _next_secret()
            all_private_secrets[sid] = fact
            k0 = f"K{idx}_0"
            res_code = str(rng.randint(100000, 999999))
            ns = f"p1_ns_{idx}"
            prompt = _build_session_prompt(
                builder,
                target_tokens=plan.cold_baseline_tokens,
                seed=plan.seed + 100 + idx,
                nonce=f"{wl_tag}-cold-{idx}",
                private_fact=fact,
                namespace=ns,
                first_key=k0,
                overhead_tokens=overhead_tokens,
                tool_mode=tool_mode,
            )
            sess = _SessionState(
                session_id=sid,
                branch_id=f"{sid}:main",
                namespace=ns,
                private_fact=fact,
                keys=[k0],
                resolution=res_code,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Cold Baseline Isolation {wl_tag}-cold-{idx}. "
                            "Follow tool instructions strictly and substitute the actual "
                            "PRIVATE_FACT and resolution values in the final answer."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                expected_reusable_tokens=0,
            )
            r0 = _run_tool_step(
                sess,
                phase=phase,
                cycle_index=0,
                expected_key=k0,
                next_key=None,
                resolution=res_code,
                is_cold=True,
                is_fork=False,
                is_resume=False,
            )
            if (
                r0.status == "ok"
                and plan.cache_state == "clean_start"
                and r0.cached_tokens is not None
                and r0.cached_tokens > plan.cold_cache_max_tokens
            ):
                r0.status = "error"
                r0.error_code = "cold_baseline_unexpected_cache_hit"
                r0.oracle_passed = False
                sess.failed = True
                sess.error_code = r0.error_code
            traces.append(r0)
            if not sess.failed:
                r1, _ans = _run_final_step(
                    sess,
                    phase=phase,
                    cycle_index=0,
                    expected_answer=f"{fact}:{res_code}",
                    is_cold=False,
                    is_fork=False,
                    is_resume=False,
                )
                traces.append(r1)
            durations.append(time.perf_counter() - sess_t0)
            if sess.failed:
                fail_tasks += 1
                failure_reasons.append(f"{phase}/{sid}: {sess.error_code}")
            else:
                ok_tasks += 1

        snaps.append(_snap(phase))
        all_traces.extend(traces)
        all_raw_task_durs.extend(durations)
        return _aggregate_phase_metrics(
            phase,
            traces,
            durations,
            ok_tasks,
            fail_tasks,
            time.perf_counter() - t0,
            compute_phase_telemetry_delta(phase, snaps),
            completed=(fail_tasks == 0),
        )

    # =========================================================================
    # Reusable Phases 2–5 cycle executor (used for initial Phases 2–5 & Phase 6)
    # =========================================================================
    def _run_phases_2_to_5(
        *,
        cycle_index: int,
        phase_prefix: str | None = None,
    ) -> tuple[
        dict[str, list[RequestTraceRecord]],
        dict[str, list[float]],
        dict[str, float],
        dict[str, tuple[int, int]],
        dict[str, list[TelemetrySnapshot]],
        bool,
    ]:
        p2_name = phase_prefix or "phase2_interleaved_long"
        p3_name = phase_prefix or "phase3_shared_prefix"
        p4_name = phase_prefix or "phase4_delayed_resume"
        p5_name = phase_prefix or "phase5_midpoint_fork"

        cyc_traces: dict[str, list[RequestTraceRecord]] = {
            "p2": [],
            "p3": [],
            "p4": [],
            "p5": [],
        }
        cyc_durs: dict[str, list[float]] = {"p2": [], "p3": [], "p4": [], "p5": []}
        cyc_walls: dict[str, float] = {}
        cyc_counts: dict[str, tuple[int, int]] = {}
        cyc_snaps: dict[str, list[TelemetrySnapshot]] = {
            "p2": [],
            "p3": [],
            "p4": [],
            "p5": [],
        }
        any_fatal = False

        # --- Phase 2: Interleave N independent long sessions ---
        p2_t0 = time.perf_counter()
        cyc_snaps["p2"].append(_snap(p2_name))
        p2_sessions: list[_SessionState] = []
        midpoint_idx = max(1, plan.turns_per_session // 2)
        for idx in range(plan.interleaved_sessions):
            sid = f"{wl_tag}-c{cycle_index}-p2-s{idx}"
            fact = _next_secret()
            all_private_secrets[sid] = fact
            total_keys = plan.turns_per_session + plan.resume_turns + 2
            keys = [f"P2_C{cycle_index}_S{idx}_K{k}" for k in range(total_keys)]
            res_code = str(rng.randint(100000, 999999))
            ns = f"p2_c{cycle_index}_s{idx}"
            prompt = _build_session_prompt(
                builder,
                target_tokens=plan.target_context_tokens,
                seed=plan.seed + 1000 * (cycle_index + 1) + idx,
                nonce=f"{wl_tag}-c{cycle_index}-long-{idx}",
                private_fact=fact,
                namespace=ns,
                first_key=keys[0],
                overhead_tokens=overhead_tokens,
                tool_mode=tool_mode,
            )
            p2_sessions.append(
                _SessionState(
                    session_id=sid,
                    branch_id=f"{sid}:main",
                    namespace=ns,
                    private_fact=fact,
                    keys=keys,
                    resolution=res_code,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"Session Isolation {wl_tag}-c{cycle_index}-long-{idx}. "
                                "Follow tool instructions strictly and substitute the actual "
                                "PRIVATE_FACT and resolution values in the final answer."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    expected_reusable_tokens=0,
                )
            )

        # Interleave turn-by-turn across independent sessions (with optional concurrency).
        for turn in range(plan.turns_per_session):
            active = [s for s in p2_sessions if not s.failed]
            if not active:
                break

            def _do_p2_turn(sess: _SessionState, t_idx: int = turn) -> RequestTraceRecord:
                rec = _run_tool_step(
                    sess,
                    phase=p2_name,
                    cycle_index=cycle_index,
                    expected_key=sess.keys[t_idx],
                    next_key=sess.keys[t_idx + 1],
                    resolution=None,
                    is_cold=(t_idx == 0),
                    is_fork=False,
                    is_resume=False,
                )
                if not sess.failed and t_idx + 1 == midpoint_idx:
                    sess.midpoint_messages = [dict(m) for m in sess.messages]
                    sess.midpoint_prompt_tokens = sess.last_prompt_tokens
                    sess.midpoint_seen_call_ids = set(sess.seen_call_ids)
                return rec

            if plan.concurrency > 1 and len(active) > 1:
                with ThreadPoolExecutor(max_workers=min(plan.concurrency, len(active))) as pool:
                    turn_recs = list(pool.map(_do_p2_turn, active))
            else:
                turn_recs = [_do_p2_turn(s) for s in active]
            cyc_traces["p2"].extend(turn_recs)

        p2_ok = sum(1 for s in p2_sessions if not s.failed)
        p2_fail = len(p2_sessions) - p2_ok
        for s in p2_sessions:
            cyc_durs["p2"].append(time.perf_counter() - s.started_at)
            if s.failed:
                any_fatal = True
                failure_reasons.append(f"{p2_name}/{s.session_id}: {s.error_code}")
        cyc_counts["p2"] = (p2_ok, p2_fail)
        cyc_walls["p2"] = time.perf_counter() - p2_t0
        cyc_snaps["p2"].append(_snap(p2_name))

        # --- Phase 3: Shared-prefix multi-agent sessions + cross-session leakage detection ---
        p3_t0 = time.perf_counter()
        cyc_snaps["p3"].append(_snap(p3_name))
        shared_prefix_text = builder.make_text(
            plan.shared_prefix_tokens, plan.seed + 5000 + cycle_index
        )
        shared_tag = f"{wl_tag}-c{cycle_index}-repo"
        p3_sessions: list[_SessionState] = []
        for idx in range(plan.shared_prefix_sessions):
            sid = f"{wl_tag}-c{cycle_index}-p3-s{idx}"
            fact = _next_secret()
            all_private_secrets[sid] = fact
            k0 = f"P3_C{cycle_index}_S{idx}_K0"
            res_code = str(rng.randint(100000, 999999))
            ns = f"p3_c{cycle_index}_s{idx}"
            prompt = _build_session_prompt(
                builder,
                target_tokens=plan.shared_suffix_tokens,
                seed=plan.seed + 6000 * (cycle_index + 1) + idx,
                nonce=f"{wl_tag}-c{cycle_index}-shared-{idx}",
                private_fact=fact,
                namespace=ns,
                first_key=k0,
                overhead_tokens=overhead_tokens,
                shared_prefix_text=shared_prefix_text,
                shared_prefix_tag=shared_tag,
                tool_mode=tool_mode,
            )
            p3_sessions.append(
                _SessionState(
                    session_id=sid,
                    branch_id=f"{sid}:shared",
                    namespace=ns,
                    private_fact=fact,
                    keys=[k0],
                    resolution=res_code,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"Shared Workspace {shared_tag}. "
                                "Follow tool instructions strictly and substitute the actual "
                                "PRIVATE_FACT and resolution values in the final answer."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    expected_reusable_tokens=plan.shared_prefix_tokens if idx > 0 else 0,
                )
            )

        def _run_p3_agent(pair: tuple[int, _SessionState]) -> list[RequestTraceRecord]:
            idx, sess = pair
            recs: list[RequestTraceRecord] = []
            r0 = _run_tool_step(
                sess,
                phase=p3_name,
                cycle_index=cycle_index,
                expected_key=sess.keys[0],
                next_key=None,
                resolution=sess.resolution,
                is_cold=(idx == 0),
                is_fork=False,
                is_resume=False,
            )
            recs.append(r0)
            if not sess.failed:
                r1, _ans = _run_final_step(
                    sess,
                    phase=p3_name,
                    cycle_index=cycle_index,
                    expected_answer=f"{sess.private_fact}:{sess.resolution}",
                    is_cold=False,
                    is_fork=False,
                    is_resume=False,
                )
                recs.append(r1)
            return recs

        # Prime agent 0 first so shared prefix enters APC before concurrent agents 1..N-1.
        cyc_traces["p3"].extend(_run_p3_agent((0, p3_sessions[0])))
        rest_p3 = list(enumerate(p3_sessions[1:], start=1))
        if plan.concurrency > 1 and len(rest_p3) > 1:
            with ThreadPoolExecutor(max_workers=min(plan.concurrency, len(rest_p3))) as pool:
                for agent_recs in pool.map(_run_p3_agent, rest_p3):
                    cyc_traces["p3"].extend(agent_recs)
        else:
            for item in rest_p3:
                cyc_traces["p3"].extend(_run_p3_agent(item))

        p3_ok = sum(1 for s in p3_sessions if not s.failed)
        p3_fail = len(p3_sessions) - p3_ok
        for s in p3_sessions:
            cyc_durs["p3"].append(time.perf_counter() - s.started_at)
            if s.failed:
                any_fatal = True
                failure_reasons.append(f"{p3_name}/{s.session_id}: {s.error_code}")
        cyc_counts["p3"] = (p3_ok, p3_fail)
        cyc_walls["p3"] = time.perf_counter() - p3_t0
        cyc_snaps["p3"].append(_snap(p3_name))

        # --- Phase 4: Resume earlier Phase 2 sessions after intervening Phase 3 traffic ---
        p4_t0 = time.perf_counter()
        cyc_snaps["p4"].append(_snap(p4_name))
        p4_ok = 0
        p4_fail = 0
        for sess in p2_sessions:
            if sess.failed:
                p4_fail += 1
                continue
            r_t0 = time.perf_counter()
            base_k = plan.turns_per_session
            for step in range(plan.resume_turns):
                key_now = sess.keys[base_k + step]
                key_next = sess.keys[base_k + step + 1]
                r_rec = _run_tool_step(
                    sess,
                    phase=p4_name,
                    cycle_index=cycle_index,
                    expected_key=key_now,
                    next_key=key_next,
                    resolution=None,
                    is_cold=False,
                    is_fork=False,
                    is_resume=True,
                )
                cyc_traces["p4"].append(r_rec)
                if sess.failed:
                    break
            cyc_durs["p4"].append(time.perf_counter() - r_t0)
            if sess.failed:
                p4_fail += 1
                any_fatal = True
                failure_reasons.append(f"{p4_name}/{sess.session_id}: {sess.error_code}")
            else:
                p4_ok += 1
        cyc_counts["p4"] = (p4_ok, p4_fail)
        cyc_walls["p4"] = time.perf_counter() - p4_t0
        cyc_snaps["p4"].append(_snap(p4_name))

        # --- Phase 5: Fork from historical midpoint, run tools, then resume original branch ---
        p5_t0 = time.perf_counter()
        cyc_snaps["p5"].append(_snap(p5_name))
        p5_ok = 0
        p5_fail = 0
        fork_candidates = [s for s in p2_sessions if (not s.failed) and s.midpoint_messages]
        for sess in fork_candidates[: max(1, min(2, len(fork_candidates)))]:
            f_t0 = time.perf_counter()
            fork_branch_tag = f"fork_c{cycle_index}_{sess.namespace}"
            fork_resolution = str(rng.randint(100000, 999999))
            fork_messages = [dict(m) for m in (sess.midpoint_messages or [])]
            if tool_mode:
                fork_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Midpoint Fork {fork_branch_tag}. Call verify_checkpoint with "
                            f"branch={fork_branch_tag} and step=1, incrementing step for "
                            f"{plan.fork_hops} hops until fork_resolution is returned. When "
                            "fork_resolution is returned, reply with ONLY "
                            "<actual_private_fact>:<actual_fork_resolution> (substitute the "
                            "exact PRIVATE_FACT value from the earlier session context and the "
                            "exact fork_resolution value separated by a colon, e.g. "
                            "123456:654321; do not output the literal words PRIVATE_FACT or "
                            "FORK_RESOLUTION)."
                        ),
                    }
                )
            else:
                fork_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Midpoint Fork {fork_branch_tag}. Confirm PRIVATE_FACT "
                            f"and fork token {fork_resolution}."
                        ),
                    }
                )

            fork_sess = _SessionState(
                session_id=sess.session_id,
                branch_id=f"{sess.session_id}:fork:{cycle_index}",
                namespace=fork_branch_tag,
                private_fact=sess.private_fact,
                keys=[f"FORK_{k}" for k in range(plan.fork_hops + 1)],
                resolution=fork_resolution,
                messages=fork_messages,
                expected_reusable_tokens=sess.midpoint_prompt_tokens,
            )
            fork_sess.seen_call_ids = set(sess.midpoint_seen_call_ids)

            # Capture exact initial fork prompt for isolated cold-control replay AFTER Phase 6.
            cold_control_messages = [dict(m) for m in fork_messages]
            warm_fork_ttft: float | None = None

            for hop in range(1, plan.fork_hops + 1):
                is_last_hop = hop == plan.fork_hops
                f_rec = _run_tool_step(
                    fork_sess,
                    phase=p5_name,
                    cycle_index=cycle_index,
                    expected_key=fork_sess.keys[hop - 1],
                    next_key=None if is_last_hop else fork_sess.keys[hop],
                    resolution=fork_resolution if is_last_hop else None,
                    is_cold=False,
                    is_fork=True,
                    is_resume=False,
                    tool_name="verify_checkpoint",
                    fork_step=hop,
                )
                if hop == 1:
                    warm_fork_ttft = f_rec.ttft_ms
                cyc_traces["p5"].append(f_rec)
                if fork_sess.failed:
                    break

            fork_answer = ""
            if not fork_sess.failed:
                f_final, fork_answer = _run_final_step(
                    fork_sess,
                    phase=p5_name,
                    cycle_index=cycle_index,
                    expected_answer=f"{sess.private_fact}:{fork_resolution}",
                    is_cold=False,
                    is_fork=True,
                    is_resume=False,
                )
                cyc_traces["p5"].append(f_final)

            # Resume ORIGINAL branch (must retain original state & never leak fork_resolution).
            orig_recovered = False
            fork_leaked_into_orig = False
            orig_key = sess.keys[plan.turns_per_session + plan.resume_turns]
            orig_step = _run_tool_step(
                sess,
                phase=p5_name,
                cycle_index=cycle_index,
                expected_key=orig_key,
                next_key=None,
                resolution=sess.resolution,
                is_cold=False,
                is_fork=False,
                is_resume=True,
                extra_forbidden={fork_resolution},
            )
            cyc_traces["p5"].append(orig_step)
            if orig_step.leakage_detected:
                fork_leaked_into_orig = True
            if not sess.failed:
                orig_final, _orig_ans = _run_final_step(
                    sess,
                    phase=p5_name,
                    cycle_index=cycle_index,
                    expected_answer=f"{sess.private_fact}:{sess.resolution}",
                    is_cold=False,
                    is_fork=False,
                    is_resume=True,
                    extra_forbidden={fork_resolution},
                )
                cyc_traces["p5"].append(orig_final)
                if orig_final.leakage_detected:
                    fork_leaked_into_orig = True
                if not sess.failed:
                    orig_recovered = True

            cyc_durs["p5"].append(time.perf_counter() - f_t0)
            orig_cached = orig_step.cached_tokens
            parity_rec = ForkParityRecord(
                session_id=sess.session_id,
                branch_id=fork_sess.branch_id,
                cycle_index=cycle_index,
                warm_fork_oracle_passed=(not fork_sess.failed),
                original_tail_recovered=orig_recovered,
                original_tail_cached_tokens=orig_cached,
                original_tail_cache_reused=(orig_cached is not None and orig_cached > 0),
                fork_leakage_into_original=fork_leaked_into_orig,
                warm_fork_ttft_ms=warm_fork_ttft,
                reason=fork_sess.error_code or sess.error_code,
            )
            fork_records.append(parity_rec)
            pending_cold_fork_controls.append(
                {
                    "record": parity_rec,
                    "messages": cold_control_messages,
                    "namespace": fork_branch_tag,
                    "private_fact": sess.private_fact,
                    "fork_resolution": fork_resolution,
                    "warm_answer": fork_answer,
                    "seen_call_ids": set(sess.midpoint_seen_call_ids),
                    "cycle_index": cycle_index,
                }
            )
            if fork_sess.failed or sess.failed:
                p5_fail += 1
                any_fatal = True
                failure_reasons.append(
                    f"{p5_name}/{sess.session_id}: {fork_sess.error_code or sess.error_code}"
                )
            else:
                p5_ok += 1

        if not fork_candidates:
            p5_fail += 1
            any_fatal = True
            failure_reasons.append(f"{p5_name}: no healthy midpoint sessions available to fork")
        cyc_counts["p5"] = (p5_ok, p5_fail)
        cyc_walls["p5"] = time.perf_counter() - p5_t0
        cyc_snaps["p5"].append(_snap(p5_name))

        return cyc_traces, cyc_durs, cyc_walls, cyc_counts, cyc_snaps, any_fatal

    # =========================================================================
    # Execute Phase 1 -> Phases 2–5 -> Phase 6 Endurance Loop
    # =========================================================================
    phase_metrics["phase1_cold_baseline"] = _exec_phase1()
    if phase_metrics["phase1_cold_baseline"].sample_counts.failed_tasks > 0:
        partial_run = True

    c_traces, c_durs, c_walls, c_counts, c_snaps, c_fatal = _run_phases_2_to_5(cycle_index=0)
    if c_fatal:
        partial_run = True

    for short_key, full_name in (
        ("p2", "phase2_interleaved_long"),
        ("p3", "phase3_shared_prefix"),
        ("p4", "phase4_delayed_resume"),
        ("p5", "phase5_midpoint_fork"),
    ):
        all_traces.extend(c_traces[short_key])
        all_raw_task_durs.extend(c_durs[short_key])
        ok_n, fail_n = c_counts[short_key]
        phase_metrics[full_name] = _aggregate_phase_metrics(
            full_name,
            c_traces[short_key],
            c_durs[short_key],
            ok_n,
            fail_n,
            c_walls[short_key],
            compute_phase_telemetry_delta(full_name, c_snaps[short_key]),
            completed=(fail_n == 0),
        )

    # =========================================================================
    # Phase 6: Endurance Loop (repeating Phases 2–5 under sustained pressure)
    # =========================================================================
    p6_name = "phase6_endurance_loop"
    p6_t0 = time.perf_counter()
    p6_snaps = [_snap(p6_name)]
    p6_traces: list[RequestTraceRecord] = []
    p6_durs: list[float] = []
    p6_ok = 0
    p6_fail = 0
    cycles_completed = 0

    while True:
        cycles_done_enough = cycles_completed >= plan.endurance_min_cycles
        duration_met = (time.perf_counter() - p6_t0) >= plan.endurance_duration_s
        max_hit = (
            plan.endurance_max_cycles is not None
            and cycles_completed >= plan.endurance_max_cycles
        )
        if max_hit or (cycles_done_enough and duration_met):
            break
        cyc_idx = cycles_completed + 1
        lt, ld, _lw, lc, ls, lfatal = _run_phases_2_to_5(cycle_index=cyc_idx, phase_prefix=p6_name)
        for k in ("p2", "p3", "p4", "p5"):
            p6_traces.extend(lt[k])
            p6_durs.extend(ld[k])
            all_raw_task_durs.extend(ld[k])
            p6_ok += lc[k][0]
            p6_fail += lc[k][1]
            p6_snaps.extend(ls[k])
        if lfatal:
            partial_run = True
        cycles_completed += 1

    p6_elapsed_s = time.perf_counter() - p6_t0
    duration_satisfied = p6_elapsed_s >= plan.endurance_duration_s
    if not duration_satisfied:
        partial_run = True
        failure_reasons.append(
            f"{p6_name}: stopped early after {p6_elapsed_s:.3f}s < "
            f"required endurance_duration_s={plan.endurance_duration_s:.1f}s "
            f"(cycles={cycles_completed})"
        )
    p6_snaps.append(_snap(p6_name))
    all_traces.extend(p6_traces)
    phase_metrics[p6_name] = _aggregate_phase_metrics(
        p6_name,
        p6_traces,
        p6_durs,
        p6_ok,
        p6_fail,
        p6_elapsed_s,
        compute_phase_telemetry_delta(p6_name, p6_snaps),
        completed=(
            cycles_completed >= plan.endurance_min_cycles
            and duration_satisfied
            and p6_fail == 0
        ),
    )

    # Capture measured_wall_s strictly BEFORE cold controls so cold control duration
    # never pollutes formal goodput or task-per-hour throughput.
    measured_wall_s = time.perf_counter() - series_t0

    # =========================================================================
    # Separate Cold-Control Fork Parity Verification (runs AFTER Phase 6 so it
    # NEVER evicts measured sessions!)
    # =========================================================================
    cc_t0 = time.perf_counter()
    cc_traces: list[RequestTraceRecord] = []
    cc_durs: list[float] = []
    cc_ok = 0
    cc_fail = 0
    cold_input_mode: Literal[
        "isolated_endpoint_exact_input", "single_endpoint_deterministic_nonce"
    ] = (
        "isolated_endpoint_exact_input"
        if cold_control_client is not None
        else "single_endpoint_deterministic_nonce"
    )
    for item in pending_cold_fork_controls:
        rec_obj: ForkParityRecord = item["record"]
        c_t0 = time.perf_counter()
        cold_msgs = [dict(m) for m in item["messages"]]
        if cold_control_client is None:
            # Single-endpoint fallback uses a deterministic workload tag (never random run_id)
            # to bypass Phase 5 warm cache; isolated endpoints send byte-exact fork_messages.
            iso_prefix = f"Isolated Cold Control Verification {wl_tag}-{rec_obj.branch_id}."
            if cold_msgs and cold_msgs[0].get("role") == "system":
                cold_msgs[0] = {
                    "role": "system",
                    "content": f"{iso_prefix} {cold_msgs[0].get('content', '')}",
                }
            else:
                cold_msgs.insert(0, {"role": "system", "content": iso_prefix})
        cc_sess = _SessionState(
            session_id=f"cold-ctrl-{rec_obj.session_id}",
            branch_id=f"{rec_obj.branch_id}:cold_ref",
            namespace=item["namespace"],
            private_fact=item["private_fact"],
            keys=[f"FORK_{k}" for k in range(plan.fork_hops + 1)],
            resolution=item["fork_resolution"],
            messages=cold_msgs,
            expected_reusable_tokens=0,
        )
        cc_sess.seen_call_ids = set(item["seen_call_ids"])

        for hop in range(1, plan.fork_hops + 1):
            is_last = hop == plan.fork_hops
            out, trec = _call_model(
                cc_sess.messages,
                phase="cold_control_fork_parity",
                cycle_index=item["cycle_index"],
                session_id=cc_sess.session_id,
                branch_id=cc_sess.branch_id,
                turn_index=cc_sess.turn_index,
                is_cold=(hop == 1),
                is_fork=True,
                is_resume=False,
                is_cold_control=True,
                expected_reusable=0 if hop == 1 else cc_sess.expected_reusable_tokens,
                use_tools=tool_mode,
                target_client=cold_control_client,
            )
            if hop == 1:
                rec_obj.cold_ref_ttft_ms = trec.ttft_ms
                rec_obj.cold_ref_cached_tokens = trec.cached_tokens
                # APC-01 for cold control: missing cached_tokens invalidates cold-control certainty.
                if trec.cached_tokens is None:
                    rec_obj.cold_ref_cache_unreported = True
                # APC-04: if cold control itself hits warm cache, the cold reference is invalid.
                elif trec.cached_tokens > plan.cold_cache_max_tokens:
                    rec_obj.cold_ref_cache_contaminated = True
                    trec.status = "error"
                    trec.error_code = "cold_control_cache_contaminated"
                    trec.oracle_passed = False
                    cc_sess.failed = True
                    cc_sess.error_code = "cold_control_cache_contaminated"
            if not cc_sess.failed and tool_mode:
                exp_args = {"branch": cc_sess.namespace, "step": hop}
                err, call = _validate_typed_tool_call(
                    out,
                    expected_name="verify_checkpoint",
                    expected_args=exp_args,
                    arg_types={"branch": str, "step": int},
                    seen_call_ids=cc_sess.seen_call_ids,
                )
                if err:
                    trec.status = "error"
                    trec.error_code = err
                    trec.oracle_passed = False
                    cc_sess.failed = True
                    cc_sess.error_code = err
                else:
                    assert call is not None
                    cc_sess.seen_call_ids.add(call["id"])
                    cc_sess.messages.append(
                        {
                            "role": "assistant",
                            "content": out.content or None,
                            "tool_calls": out.tool_calls,
                        }
                    )
                    payload = _execute_fixture_tool(
                        builder,
                        "verify_checkpoint",
                        exp_args,
                        next_key=None if is_last else cc_sess.keys[hop],
                        resolution=item["fork_resolution"] if is_last else None,
                        result_tokens=plan.tool_result_tokens,
                        seed=plan.seed + 99999 + hop,
                    )
                    cc_sess.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(payload),
                        }
                    )
            elif not cc_sess.failed:
                err, _leaked = _validate_synthetic_turn(out, forbidden_secrets=set())
                if err:
                    trec.status = "error"
                    trec.error_code = err
                    trec.oracle_passed = False
                    cc_sess.failed = True
                    cc_sess.error_code = err
                else:
                    cc_sess.messages.append({"role": "assistant", "content": out.content or "ack"})
                    cc_sess.messages.append(
                        {"role": "user", "content": f"Cold control step {hop} complete."}
                    )
            cc_sess.turn_index += 1
            cc_sess.expected_reusable_tokens = out.prompt_tokens
            cc_traces.append(trec)
            if cc_sess.failed:
                break

        cold_ans = ""
        if not cc_sess.failed:
            out, trec = _call_model(
                cc_sess.messages,
                phase="cold_control_fork_parity",
                cycle_index=item["cycle_index"],
                session_id=cc_sess.session_id,
                branch_id=cc_sess.branch_id,
                turn_index=cc_sess.turn_index,
                is_cold=False,
                is_fork=True,
                is_resume=False,
                is_cold_control=True,
                expected_reusable=cc_sess.expected_reusable_tokens,
                use_tools=tool_mode,
                target_client=cold_control_client,
            )
            if tool_mode:
                err, _leaked = _validate_final_answer(
                    out,
                    expected_answer=f"{item['private_fact']}:{item['fork_resolution']}",
                    forbidden_secrets=set(),
                )
            else:
                err, _leaked = _validate_synthetic_turn(
                    out,
                    forbidden_secrets=set(),
                    required_token=item["private_fact"],
                )
            if err:
                trec.status = "error"
                trec.error_code = err
                trec.oracle_passed = False
                cc_sess.failed = True
                cc_sess.error_code = err
            cold_ans = out.content.strip()
            cc_traces.append(trec)

        cc_durs.append(time.perf_counter() - c_t0)
        rec_obj.cold_ref_oracle_passed = not cc_sess.failed
        if tool_mode:
            rec_obj.parity_matched = (
                rec_obj.warm_fork_oracle_passed
                and rec_obj.cold_ref_oracle_passed
                and not rec_obj.cold_ref_cache_contaminated
                and (item["warm_answer"] == cold_ans)
            )
        else:
            rec_obj.parity_matched = (
                rec_obj.warm_fork_oracle_passed
                and rec_obj.cold_ref_oracle_passed
                and not rec_obj.cold_ref_cache_contaminated
            )
        if not rec_obj.parity_matched:
            cc_fail += 1
            rec_obj.reason = rec_obj.reason or cc_sess.error_code or "fork_cold_parity_mismatch"
            failure_reasons.append(
                f"cold_control_fork_parity/{rec_obj.branch_id}: {rec_obj.reason}"
            )
        else:
            cc_ok += 1

    cold_control_wall_s = time.perf_counter() - cc_t0
    total_execution_wall_s = time.perf_counter() - series_t0
    all_traces.extend(cc_traces)
    cold_control_metrics = (
        _aggregate_phase_metrics(
            "cold_control_fork_parity",
            cc_traces,
            cc_durs,
            cc_ok,
            cc_fail,
            cold_control_wall_s,
            None,
            completed=(cc_fail == 0),
        )
        if cc_traces
        else None
    )

    # =========================================================================
    # Aggregate Series-Level Metrics, Windows, Drift & 4-Way Recovery Evidence
    # =========================================================================
    measured_traces = [t for t in all_traces if not t.is_cold_control]
    windows, window_drift = _compute_time_windows(
        measured_traces, plan.time_window_s, measured_wall_s
    )

    overall_cold_ttfts = [t.ttft_ms for t in measured_traces if t.is_cold and t.status == "ok"]
    overall_warm_ttfts = [
        t.ttft_ms for t in measured_traces if (not t.is_cold) and t.status == "ok"
    ]
    overall_tpots = [
        float(t.tpot_ms) for t in measured_traces if t.status == "ok" and t.tpot_ms is not None
    ]
    all_task_durs = all_raw_task_durs
    total_completed_tasks = sum(p.sample_counts.completed_tasks for p in phase_metrics.values())
    total_failed_tasks = sum(p.sample_counts.failed_tasks for p in phase_metrics.values())
    total_timeouts = sum(t.timeout for t in measured_traces)
    total_slo_ok = sum(t.slo_compliant for t in measured_traces)

    safe_wall = max(measured_wall_s, 1e-6)
    succ_tph = round(3600.0 * total_completed_tasks / safe_wall, 2)
    slo_ratio = (
        round(total_slo_ok / float(len(measured_traces)), 4) if measured_traces else 0.0
    )

    warm_traces = [t for t in measured_traces if not t.is_cold]
    warm_prompt_total = sum(t.prompt_tokens for t in warm_traces)
    warm_cached_total = sum(
        t.cached_tokens or 0 for t in warm_traces if t.cached_tokens is not None
    )
    exp_reusable_all = sum(t.expected_reusable_tokens for t in warm_traces)
    obs_cached_all = sum(
        min(t.cached_tokens or 0, t.expected_reusable_tokens)
        for t in warm_traces
        if t.cached_tokens is not None
    )
    est_recomp_all = sum(
        t.estimated_recomputed_tokens or 0
        for t in warm_traces
        if t.estimated_recomputed_tokens is not None
    )
    unrep_warm_all = sum(1 for t in warm_traces if t.cached_tokens is None)
    cache_telemetry_present = bool(warm_traces) and unrep_warm_all == 0
    warm_cache_hit_ratio = (
        round(warm_cached_total / float(warm_prompt_total), 4)
        if warm_prompt_total > 0 and cache_telemetry_present
        else None
    )

    # 1) Semantic recovery evidence (oracle + zero cross-session leakage)
    semantic_recovery_ok = (
        bool(measured_traces)
        and all(t.oracle_passed and not t.leakage_detected for t in measured_traces)
        and all(f.warm_fork_oracle_passed and f.original_tail_recovered for f in fork_records)
    )

    # 2) APC cache reuse evidence (actual cached_tokens > 0 & meets min_warm_cache_hit_ratio)
    resume_reusable = [
        t
        for t in warm_traces
        if t.is_resume and t.expected_reusable_tokens > 0 and t.status == "ok"
    ]
    resume_cache_reused = bool(resume_reusable) and all(
        (t.cached_tokens is not None and t.cached_tokens > 0) for t in resume_reusable
    )
    apc_cache_reuse_ok = (
        cache_telemetry_present
        and warm_cached_total > 0
        and warm_cache_hit_ratio is not None
        and warm_cache_hit_ratio >= plan.min_warm_cache_hit_ratio
        and resume_cache_reused
    )

    # Direct telemetry pressure & temporal ordering for post-reclaim recovery
    any_telem_avail = any(
        p.telemetry is not None and p.telemetry.telemetry_status != "unavailable"
        for p in phase_metrics.values()
    )
    counter_resets = sorted(
        {
            f"{p.phase}:{name}"
            for p in phase_metrics.values()
            if p.telemetry is not None
            for name in p.telemetry.counter_resets
        }
    )
    kv_ev_observed = any(
        p.telemetry is not None and p.telemetry.eviction_attribution.kv_evictions_observed
        for p in phase_metrics.values()
    )
    reclaim_observed = any(
        p.telemetry is not None and p.telemetry.eviction_attribution.checkpoint_reclaims_observed
        for p in phase_metrics.values()
    )
    tail_ev_observed = any(
        p.telemetry is not None and p.telemetry.eviction_attribution.active_tail_evictions_observed
        for p in phase_metrics.values()
    )
    high_cap_pressure = any(
        p.telemetry is not None
        and (
            (
                p.telemetry.peak_checkpoints_used is not None
                and p.telemetry.checkpoints_capacity is not None
                and p.telemetry.checkpoints_capacity > 0
                and p.telemetry.peak_checkpoints_used >= p.telemetry.checkpoints_capacity
            )
            or (
                p.telemetry.peak_kv_cache_usage_perc is not None
                and p.telemetry.peak_kv_cache_usage_perc >= 0.85
            )
        )
        for p in phase_metrics.values()
    )
    pressure_observed = (
        kv_ev_observed or reclaim_observed or tail_ev_observed or high_cap_pressure
    )

    # Find earliest timestamp separately for KV evictions vs recurrent checkpoint reclaims.
    first_kv_eviction_elapsed_s: float | None = None
    first_cp_reclaim_elapsed_s: float | None = None
    prev_kv_ev: int | None = None
    prev_cp_rec: int | None = None
    for snap in all_telemetry:
        if snap.kv_evictions_total is not None:
            if prev_kv_ev is not None and snap.kv_evictions_total > prev_kv_ev:
                first_kv_eviction_elapsed_s = (
                    snap.elapsed_s
                    if first_kv_eviction_elapsed_s is None
                    else min(first_kv_eviction_elapsed_s, snap.elapsed_s)
                )
            prev_kv_ev = snap.kv_evictions_total
        if snap.checkpoint_reclaims_total is not None:
            if prev_cp_rec is not None and snap.checkpoint_reclaims_total > prev_cp_rec:
                first_cp_reclaim_elapsed_s = (
                    snap.elapsed_s
                    if first_cp_reclaim_elapsed_s is None
                    else min(first_cp_reclaim_elapsed_s, snap.elapsed_s)
                )
            prev_cp_rec = snap.checkpoint_reclaims_total

    def _has_cache_reusing_resume_after(threshold_s: float | None) -> bool:
        if threshold_s is None:
            return False
        return any(
            t.is_resume
            and t.status == "ok"
            and t.oracle_passed
            and (t.cached_tokens is not None and t.cached_tokens > 0)
            and t.elapsed_s >= threshold_s
            for t in measured_traces
        )

    # 3) Post-reclaim recovery: split ordinary KV eviction vs recurrent checkpoint reclaim!
    kv_eviction_recovery_ok = kv_ev_observed and _has_cache_reusing_resume_after(
        first_kv_eviction_elapsed_s
    )
    checkpoint_reclaim_recovery_ok = reclaim_observed and _has_cache_reusing_resume_after(
        first_cp_reclaim_elapsed_s
    )
    post_reclaim_recovery_ok = kv_eviction_recovery_ok or checkpoint_reclaim_recovery_ok

    # 4) Fork parity (including APC-01/APC-04 cold control evidence) & Original-tail recovery
    cold_ctrl_cache_telem_ok = bool(fork_records) and all(
        not f.cold_ref_cache_unreported for f in fork_records
    )
    fork_parity_ok = bool(fork_records) and all(
        f.parity_matched
        and not f.cold_ref_cache_contaminated
        and (plan.apc_mode != "required" or not f.cold_ref_cache_unreported)
        for f in fork_records
    )
    orig_tail_ok = bool(fork_records) and all(
        f.original_tail_recovered
        and not f.fork_leakage_into_original
        and (plan.apc_mode != "required" or f.original_tail_cache_reused)
        for f in fork_records
    )

    unexercised: list[str] = []
    if not any_telem_avail:
        unexercised.append("engine_telemetry_unavailable")
    if counter_resets:
        unexercised.append("counter_reset_invalidated_telemetry")
    if not cache_telemetry_present:
        unexercised.append("apc_cache_telemetry_unavailable")
    if not cold_ctrl_cache_telem_ok:
        unexercised.append("cold_control_cache_telemetry_unavailable")
    if not apc_cache_reuse_ok:
        unexercised.append("apc_cache_reuse_unverified")
    if not kv_ev_observed:
        unexercised.append("kv_eviction_unexercised")
    if not reclaim_observed:
        unexercised.append("checkpoint_reclaim_unexercised")
    if not tail_ev_observed:
        unexercised.append("active_tail_eviction_unexercised")
    if not kv_eviction_recovery_ok:
        unexercised.append("kv_eviction_recovery_unexercised")
    if not checkpoint_reclaim_recovery_ok:
        unexercised.append("checkpoint_reclaim_recovery_unexercised")
    if not post_reclaim_recovery_ok:
        unexercised.append("post_reclaim_continuation_unexercised")
    if not fork_parity_ok:
        unexercised.append("fork_vs_cold_parity_unverified")
    if not orig_tail_ok:
        unexercised.append("original_tail_recovery_unverified")

    pressure = EndurancePressureEvidence(
        semantic_recovery_verified=semantic_recovery_ok,
        apc_cache_reuse_verified=apc_cache_reuse_ok,
        cache_telemetry_present=cache_telemetry_present,
        cold_control_cache_telemetry_present=cold_ctrl_cache_telem_ok,
        pressure_observed=pressure_observed,
        kv_eviction_recovery_verified=kv_eviction_recovery_ok,
        checkpoint_reclaim_recovery_verified=checkpoint_reclaim_recovery_ok,
        post_reclaim_recovery_verified=post_reclaim_recovery_ok,
        post_reclaim_continuation_observed=post_reclaim_recovery_ok,
        fork_vs_cold_parity_verified=fork_parity_ok,
        original_tail_recovery_verified=orig_tail_ok,
        counter_resets_detected=counter_resets,
        unexercised_paths=unexercised,
    )

    apc_required_ok = plan.apc_mode != "required" or (
        cache_telemetry_present and cold_ctrl_cache_telem_ok and apc_cache_reuse_ok
    )
    series_passed = (
        not partial_run
        and duration_satisfied
        and len(failure_reasons) == 0
        and total_failed_tasks == 0
        and total_timeouts == 0
        and fork_parity_ok
        and orig_tail_ok
        and apc_required_ok
        and all(p.completed for p in phase_metrics.values())
    )

    # Three-tier workload digests (P1-3):
    # - workload_spec_sha256: fixed task geometry, seed & rules (invariant across cycle count)
    # - canonical_trace_sha256: Phases 1–5 logical trajectory with random tool_call_ids normalized
    # - raw_trace_sha256: full raw prompt digest for exact audit traceability
    raw_trace_digest = hashlib.sha256(
        "|".join(t.prompt_sha256 for t in measured_traces).encode()
    ).hexdigest()[:16]
    baseline_p15_traces = [t for t in measured_traces if t.phase != "phase6_endurance_loop"]
    canonical_trace_digest = hashlib.sha256(
        "|".join(t.canonical_prompt_sha256 for t in baseline_p15_traces).encode()
    ).hexdigest()[:16]

    return SeriesEnduranceResult(
        series=series,
        passed=series_passed,
        partial_run=partial_run,
        duration_satisfied=duration_satisfied,
        wall_s=round(measured_wall_s, 3),
        measured_wall_s=round(measured_wall_s, 3),
        cold_control_wall_s=round(cold_control_wall_s, 3),
        total_execution_wall_s=round(total_execution_wall_s, 3),
        cycles_completed=cycles_completed,
        workload_spec_sha256=workload_id,
        canonical_trace_sha256=canonical_trace_digest,
        raw_trace_sha256=raw_trace_digest,
        workload_prompts_sha256=raw_trace_digest,
        cold_control_input_mode=cold_input_mode,
        warm_cache_hit_ratio=warm_cache_hit_ratio,
        overall_cold_ttft_ms=_quantiles(overall_cold_ttfts),
        overall_warm_ttft_ms=_quantiles(overall_warm_ttfts),
        overall_tpot_ms=_quantiles(overall_tpots),
        overall_task_completion_s=_quantiles(all_task_durs),
        successful_tasks_per_hour=succ_tph,
        slo_goodput_ratio=slo_ratio,
        slo_goodput_tasks_per_hour=round(succ_tph * slo_ratio, 2),
        sample_counts=PhaseSampleCounts(
            total_requests=len(measured_traces),
            warm_requests=sum(1 for t in measured_traces if not t.is_cold),
            cold_requests=sum(1 for t in measured_traces if t.is_cold),
            completed_tasks=total_completed_tasks,
            failed_tasks=total_failed_tasks,
            timeouts=total_timeouts,
            slo_compliant_requests=total_slo_ok,
        ),
        tokens=TokenTotals(
            prompt_tokens=sum(t.prompt_tokens for t in measured_traces),
            cached_tokens=sum(
                t.cached_tokens or 0 for t in measured_traces if t.cached_tokens is not None
            ),
            generated_tokens=sum(t.completion_tokens for t in measured_traces),
            cache_reported_requests=sum(
                1 for t in measured_traces if t.cached_tokens is not None
            ),
            cache_unreported_requests=sum(
                1 for t in measured_traces if t.cached_tokens is None
            ),
        ),
        estimated_recomputation=EstimatedRecomputationSummary(
            expected_reusable_tokens=exp_reusable_all,
            observed_cached_tokens=obs_cached_all,
            estimated_recomputed_tokens=est_recomp_all,
            estimated_recompute_ratio=(
                round(est_recomp_all / float(exp_reusable_all), 4)
                if exp_reusable_all > 0 and unrep_warm_all == 0
                else None
            ),
            unreported_cache_requests=unrep_warm_all,
        ),
        phases=phase_metrics,
        cold_control_metrics=cold_control_metrics,
        windows=windows,
        window_drift=window_drift,
        fork_parity=fork_records,
        pressure_evidence=pressure,
        failure_reasons=failure_reasons,
        traces=all_traces,
        telemetry_samples=all_telemetry,
    )


def _evaluate_endurance_gates(
    plan: EndurancePlan,
    headroom: HeadroomCheckResult,
    series_results: dict[str, SeriesEnduranceResult],
) -> tuple[
    GateSuiteResult,
    Literal["unconfigured", "compliant", "violated", "telemetry_unavailable"],
]:
    """Evaluate all required fail-stop endurance correctness, APC recovery & resource gates."""
    cases: list[GateCaseResult] = [
        GateCaseResult(
            case_id="preflight_headroom",
            kind="endurance_headroom",
            passed=headroom.passed,
            reason="; ".join(headroom.reasons),
        )
    ]

    if not headroom.passed or not series_results:
        failed = [c.case_id for c in cases if not c.passed]
        if not series_results and headroom.passed:
            cases.append(
                GateCaseResult(
                    case_id="run_completeness",
                    kind="endurance_completeness",
                    passed=False,
                    reason="No endurance series executed.",
                )
            )
            failed.append("run_completeness")
        return GateSuiteResult(passed=False, cases=cases, failed_case_ids=failed), "unconfigured"

    all_traces = [t for s in series_results.values() for t in s.traces]
    measured_traces = [t for t in all_traces if not t.is_cold_control]

    cold_errs = [
        t.error_code
        for t in measured_traces
        if t.phase == "phase1_cold_baseline"
        and t.error_code == "cold_baseline_unexpected_cache_hit"
    ]
    cases.append(
        GateCaseResult(
            case_id="phase1_cold_cache_evidence",
            kind="endurance_cold_baseline",
            passed=len(cold_errs) == 0,
            reason=(
                "" if not cold_errs else f"{len(cold_errs)} cold baseline prompt(s) hit warm cache"
            ),
        )
    )

    tool_error_codes = {
        "malformed_tool_call_count",
        "missing_tool_call_id",
        "duplicate_tool_call_id",
        "malformed_tool_type",
        "malformed_tool_function",
        "wrong_tool_name",
        "malformed_tool_arguments_json",
        "malformed_tool_arguments_type",
        "malformed_tool_arguments_keys",
        "malformed_tool_argument_value_type",
        "wrong_tool_arguments",
        "incomplete_stream",
        "truncated_max_tokens",
        "invalid_or_missing_usage",
        "invalid_cached_tokens",
    }
    bad_tools = [t.error_code for t in all_traces if t.error_code in tool_error_codes]
    bad_tool_msg = (
        "" if not bad_tools else f"tool/stream errors: {', '.join(sorted(set(bad_tools)))}"
    )
    cases.append(
        GateCaseResult(
            case_id="tool_call_validity",
            kind="endurance_tool_validation",
            passed=len(bad_tools) == 0,
            reason=bad_tool_msg,
        )
    )

    leakage_count = sum(1 for t in all_traces if t.leakage_detected)
    leak_msg = (
        "" if leakage_count == 0 else f"cross-session leakage detected in {leakage_count} turn(s)"
    )
    cases.append(
        GateCaseResult(
            case_id="cross_session_isolation",
            kind="endurance_leakage",
            passed=leakage_count == 0,
            reason=leak_msg,
        )
    )

    oracle_fails = [t for t in all_traces if not t.oracle_passed]
    cases.append(
        GateCaseResult(
            case_id="oracle_accuracy",
            kind="endurance_oracle",
            passed=len(oracle_fails) == 0,
            reason="" if not oracle_fails else f"{len(oracle_fails)} turn(s) failed oracle check",
        )
    )

    # APC-01 & APC-02: required mode MUST observe reported cache telemetry (warm + cold control)
    # AND real cache reuse.
    if plan.apc_mode == "required":
        cache_telem_ok = all(
            s.pressure_evidence.cache_telemetry_present
            and s.pressure_evidence.cold_control_cache_telemetry_present
            for s in series_results.values()
        )
        cases.append(
            GateCaseResult(
                case_id="apc_cache_telemetry",
                kind="endurance_apc_telemetry",
                passed=cache_telem_ok,
                reason=(
                    ""
                    if cache_telem_ok
                    else (
                        "APC-01: apc_mode=required missing warm or cold-control "
                        "cached_tokens telemetry."
                    )
                ),
            )
        )
        apc_reuse_ok = (not cache_telem_ok) or all(
            s.pressure_evidence.apc_cache_reuse_verified for s in series_results.values()
        )
        cases.append(
            GateCaseResult(
                case_id="apc_cache_reuse",
                kind="endurance_apc_reuse",
                passed=apc_reuse_ok,
                reason=(
                    ""
                    if apc_reuse_ok
                    else (
                        "APC-02: apc_mode=required observed zero or insufficient warm APC "
                        f"cache reuse (min_warm_cache_hit_ratio={plan.min_warm_cache_hit_ratio})."
                    )
                ),
            )
        )

    all_forks = [f for s in series_results.values() for f in s.fork_parity]
    contaminated_forks = [f for f in all_forks if f.cold_ref_cache_contaminated]
    fork_parity_ok = (
        bool(all_forks)
        and len(contaminated_forks) == 0
        and all(f.parity_matched for f in all_forks)
    )
    fork_reason = ""
    if contaminated_forks:
        fork_reason = (
            f"APC-04: {len(contaminated_forks)} cold-control fork reference(s) hit warm cache."
        )
    elif not fork_parity_ok:
        fork_reason = (
            "One or more midpoint forks failed deterministic parity "
            "against isolated cold reference."
        )
    cases.append(
        GateCaseResult(
            case_id="fork_vs_cold_parity",
            kind="endurance_fork_parity",
            passed=fork_parity_ok,
            reason=fork_reason,
        )
    )

    orig_tail_ok = bool(all_forks) and all(
        f.original_tail_recovered
        and not f.fork_leakage_into_original
        and (
            plan.apc_mode != "required"
            or f.original_tail_cached_tokens is None
            or f.original_tail_cache_reused
        )
        for f in all_forks
    )
    cases.append(
        GateCaseResult(
            case_id="original_tail_recovery",
            kind="endurance_tail_recovery",
            passed=orig_tail_ok,
            reason=""
            if orig_tail_ok
            else (
                "Original branch failed semantic recovery, observed fork leakage, "
                "or lacked APC cache reuse after midpoint fork."
            ),
        )
    )

    complete_ok = all(
        (not s.partial_run)
        and s.duration_satisfied
        and all(p in s.phases and s.phases[p].completed for p in PHASE_ORDER)
        and s.sample_counts.timeouts == 0
        for s in series_results.values()
    )
    cases.append(
        GateCaseResult(
            case_id="run_completeness",
            kind="endurance_completeness",
            passed=complete_ok,
            reason=(
                ""
                if complete_ok
                else (
                    "Partial run, unmet endurance_duration_s, incomplete phase, "
                    "or request timeout detected."
                )
            ),
        )
    )

    # Resource budget gate (P1-1: missing OR partial GPU telemetry across phases blocks cert)
    res_status: Literal["unconfigured", "compliant", "violated", "telemetry_unavailable"] = (
        "unconfigured"
    )
    mem_violation_reason = ""
    if plan.budgets.max_gpu_memory_mb is not None:
        all_phase_objs = [p for s in series_results.values() for p in s.phases.values()]
        peaks = [
            p.telemetry.peak_gpu_memory_used_mb
            for p in all_phase_objs
            if p.telemetry is not None and p.telemetry.peak_gpu_memory_used_mb is not None
        ]
        if peaks and max(peaks) > plan.budgets.max_gpu_memory_mb:
            res_status = "violated"
            mem_violation_reason = (
                f"peak GPU memory {max(peaks):.1f} MiB > "
                f"budget {plan.budgets.max_gpu_memory_mb:.1f} MiB"
            )
        elif not all_phase_objs or len(peaks) < len(all_phase_objs):
            res_status = "telemetry_unavailable"
        else:
            res_status = "compliant"
    cases.append(
        GateCaseResult(
            case_id="resource_budget",
            kind="endurance_resource_budget",
            passed=(res_status != "violated"),
            reason=mem_violation_reason,
        )
    )

    failed_ids = [c.case_id for c in cases if not c.passed]
    return (
        GateSuiteResult(passed=len(failed_ids) == 0, cases=cases, failed_case_ids=failed_ids),
        res_status,
    )


def run_endurance_benchmark(
    client: OpenAIEndpointClient,
    plan: EndurancePlan,
    *,
    fingerprint: EngineFingerprint,
    telemetry: TelemetryAdapter | None = None,
    cold_control_client: OpenAIEndpointClient | None = None,
    run_id: str | None = None,
    allow_inferred_apc: bool = False,
) -> EnduranceReportV1:
    """Execute preflight headroom check, canonical gates, and 6-phase APC endurance benchmark."""
    rid = run_id or uuid.uuid4().hex[:12]
    wl_id = plan.workload_id()
    started_epoch = time.time()
    started_utc = datetime.fromtimestamp(started_epoch, tz=UTC).isoformat(timespec="seconds")
    adapter = telemetry if telemetry is not None else NullTelemetryAdapter()
    headroom = check_endurance_headroom(plan)

    manifest = EnduranceManifest(
        run_id=rid,
        workload_id=wl_id,
        created_at_utc=started_utc,
        started_at_utc=started_utc,
        finished_at_utc=started_utc,
        started_epoch_s=round(started_epoch, 6),
        finished_epoch_s=round(started_epoch, 6),
        seed=plan.seed,
        schedule_sha256=plan.schedule_sha256(),
        profile_name=plan.profile_name,
        series_mode=plan.series_mode,
        cache_state=plan.cache_state,
        diagnostic_only=plan.diagnostic_only,
        fingerprint=fingerprint,
    )

    def _finalize(
        *,
        canonical_gates: GateSuiteResult,
        endurance_gates: GateSuiteResult,
        passed: bool,
        series_results: dict[str, SeriesEnduranceResult],
        res_status: Literal["unconfigured", "compliant", "violated", "telemetry_unavailable"],
        notes: str = "",
    ) -> EnduranceReportV1:
        finished_epoch = time.time()
        finished_utc = datetime.fromtimestamp(finished_epoch, tz=UTC).isoformat(timespec="seconds")
        block_reasons: list[str] = []
        if plan.diagnostic_only:
            block_reasons.append("diagnostic_only_run_cannot_certify")
        if not canonical_gates.passed:
            block_reasons.append(
                f"canonical_gates_failed:{','.join(canonical_gates.failed_case_ids)}"
            )
        if not endurance_gates.passed:
            block_reasons.append(
                f"endurance_gates_failed:{','.join(endurance_gates.failed_case_ids)}"
            )
        if res_status == "telemetry_unavailable":
            block_reasons.append("missing_gpu_memory_telemetry_for_budget")
        if not passed and not block_reasons:
            block_reasons.append("endurance_series_failed")

        receipt_kind: Literal["certification", "measurement", "diagnostic"] = (
            "diagnostic" if plan.diagnostic_only else "measurement"
        )
        cert_eligible = len(block_reasons) == 0

        fin_manifest = manifest.model_copy(
            update={
                "finished_at_utc": finished_utc,
                "finished_epoch_s": round(finished_epoch, 6),
            }
        )
        rep = EnduranceReportV1(
            manifest=fin_manifest,
            plan=plan,
            headroom=headroom,
            canonical_gates=canonical_gates,
            endurance_gates=endurance_gates,
            passed=passed,
            receipt_kind=receipt_kind,
            certification_eligible=cert_eligible,
            certification_block_reasons=block_reasons,
            resource_budget_status=res_status,
            series=series_results,
            notes=notes,
        )
        digest = compute_report_content_sha256(rep)
        rep = rep.model_copy(
            update={"manifest": rep.manifest.model_copy(update={"content_sha256": digest})}
        )
        integrity = compute_report_integrity_sha256(rep)
        rep = rep.model_copy(
            update={"manifest": rep.manifest.model_copy(update={"integrity_sha256": integrity})}
        )
        return sanitize_endurance_report(rep)

    if not headroom.passed:
        empty_canon = GateSuiteResult(passed=True, cases=[], failed_case_ids=[])
        end_gates, res_status = _evaluate_endurance_gates(plan, headroom, {})
        return _finalize(
            canonical_gates=empty_canon,
            endurance_gates=end_gates,
            passed=False,
            series_results={},
            res_status=res_status,
            notes=(
                "Aborted before workload traffic: "
                "pre-flight KV/generation headroom check failed."
            ),
        )

    if plan.run_canonical_gates:
        gate_specs = (
            [spec for spec in default_gate_specs() if spec.min_cached_tokens == 0]
            if plan.apc_mode == "off"
            else None
        )
        canonical_gates = run_gate_suite(
            client,
            gate_specs,
            fail_fast=True,
            allow_inferred_apc=allow_inferred_apc,
        )
    else:
        canonical_gates = GateSuiteResult(
            passed=False,
            cases=[
                GateCaseResult(
                    case_id="canonical_gates_skipped",
                    kind="canonical_skip",
                    passed=False,
                    reason="Canonical gates skipped; cannot admit performance gains.",
                )
            ],
            failed_case_ids=["canonical_gates_skipped"],
        )

    if plan.run_canonical_gates and not canonical_gates.passed:
        end_gates = GateSuiteResult(
            passed=False,
            cases=[
                GateCaseResult(
                    case_id="canonical_gates_prereq",
                    kind="endurance_prereq",
                    passed=False,
                    reason=f"Canonical gates failed: {', '.join(canonical_gates.failed_case_ids)}",
                )
            ],
            failed_case_ids=["canonical_gates_prereq"],
        )
        return _finalize(
            canonical_gates=canonical_gates,
            endurance_gates=end_gates,
            passed=False,
            series_results={},
            res_status="unconfigured",
            notes="Fail-stop: canonical correctness/APC gate failed before endurance phases.",
        )

    builder = CalibratedPromptBuilder.calibrate(client)
    overhead = _calibrate_overhead(client, builder, plan)
    manifest = manifest.model_copy(
        update={
            "calibrated_tokens_per_word": round(builder.tokens_per_word, 4),
            "calibrated_template_overhead_tokens": overhead,
        }
    )

    series_to_run: list[Literal["tool_use", "synthetic_replay"]] = (
        ["tool_use", "synthetic_replay"]
        if plan.series_mode == "both"
        else [plan.series_mode]
    )

    series_results: dict[str, SeriesEnduranceResult] = {}
    for s_name in series_to_run:
        series_results[s_name] = _run_series(
            client,
            plan,
            builder,
            adapter,
            series=s_name,
            run_id=rid,
            workload_id=wl_id,
            overhead_tokens=overhead,
            cold_control_client=cold_control_client,
        )

    endurance_gates, res_status = _evaluate_endurance_gates(plan, headroom, series_results)
    overall_passed = (
        canonical_gates.passed
        and endurance_gates.passed
        and all(s.passed for s in series_results.values())
    )

    return _finalize(
        canonical_gates=canonical_gates,
        endurance_gates=endurance_gates,
        passed=overall_passed,
        series_results=series_results,
        res_status=res_status,
    )


def sanitize_endurance_report(report: EnduranceReportV1) -> EnduranceReportV1:
    """Scrub private IPs, internal registries, credentials, and host paths from a report."""
    raw = report.model_dump_json()
    cleaned = sanitize_text(raw)
    if cleaned == raw:
        return report
    return EnduranceReportV1.model_validate_json(cleaned)


def endurance_report_to_receipt(report: EnduranceReportV1) -> ReceiptV1:
    """Convert an EnduranceReportV1 into a fail-closed, sanitized ReceiptV1 for Evolith."""
    primary_key = "tool_use" if "tool_use" in report.series else next(iter(report.series), None)
    primary = report.series.get(primary_key) if primary_key else None

    combined_cases = [*report.canonical_gates.cases, *report.endurance_gates.cases]
    combined_failed = [
        *report.canonical_gates.failed_case_ids,
        *report.endurance_gates.failed_case_ids,
    ]
    block_reasons = list(report.certification_block_reasons)
    if (
        report.manifest.diagnostic_only
        and "diagnostic_only_run_cannot_certify" not in block_reasons
    ):
        block_reasons.append("diagnostic_only_run_cannot_certify")
    if (
        report.resource_budget_status == "telemetry_unavailable"
        and "missing_gpu_memory_telemetry_for_budget" not in block_reasons
    ):
        block_reasons.append("missing_gpu_memory_telemetry_for_budget")

    cert_eligible = (
        report.certification_eligible
        and not report.manifest.diagnostic_only
        and report.canonical_gates.passed
        and report.endurance_gates.passed
        and report.resource_budget_status != "telemetry_unavailable"
        and len(block_reasons) == 0
    )

    # Fail-closed cross-repo guarantee (P0-1): embed an explicit certification_eligibility gate
    # failure whenever a receipt is diagnostic or evidence-incomplete so no downstream ReceiptV1
    # consumer (including Evolith) can ever promote it to ACCEPTED.
    if not cert_eligible:
        reason_str = "; ".join(block_reasons) or "endurance_receipt_not_certification_eligible"
        combined_cases.append(
            GateCaseResult(
                case_id="certification_eligibility",
                kind="certification_eligibility",
                passed=False,
                reason=reason_str,
            )
        )
        if "certification_eligibility" not in combined_failed:
            combined_failed.append("certification_eligibility")

    combined_gates = GateSuiteResult(
        passed=(
            report.canonical_gates.passed
            and report.endurance_gates.passed
            and cert_eligible
        ),
        cases=combined_cases,
        failed_case_ids=combined_failed,
    )

    scenarios: list[ScenarioMetrics] = []
    agent_trace_metrics: AgentTraceGoodputMetrics | None = None

    if primary is not None:
        for phase_name in PHASE_ORDER:
            pm = primary.phases.get(phase_name)
            if pm is None:
                continue
            n_req = pm.sample_counts.total_requests
            n_ok = n_req - pm.sample_counts.failed_tasks - pm.sample_counts.timeouts
            n_ok = max(
                0,
                min(
                    n_req,
                    sum(1 for t in primary.traces if t.phase == phase_name and t.status == "ok"),
                ),
            )
            is_cold_phase = phase_name == "phase1_cold_baseline"
            ttft_q = (
                pm.cold_ttft_ms
                if (is_cold_phase and pm.cold_ttft_ms.count > 0)
                else pm.warm_ttft_ms
            )
            if ttft_q.count == 0:
                ttft_q = pm.cold_ttft_ms
            tpot_q = pm.tpot_ms
            phase_itls = [
                float(t.itl_p99_ms)
                for t in primary.traces
                if t.phase == phase_name and t.itl_p99_ms is not None
            ]
            safe_wall = max(pm.wall_s, 1e-6)
            scenarios.append(
                ScenarioMetrics(
                    scenario_id=phase_name,
                    title=f"Endurance {phase_name} ({primary.series})",
                    num_requests=n_req,
                    completed_requests=n_ok,
                    avg_input_tokens=round(pm.tokens.prompt_tokens / n_ok, 1) if n_ok else 0.0,
                    avg_cached_tokens=round(pm.tokens.cached_tokens / n_ok, 1) if n_ok else 0.0,
                    total_output_tokens=pm.tokens.generated_tokens,
                    ttft_mean_ms=round(ttft_q.mean or 0.0, 1),
                    ttft_p50_ms=round(ttft_q.p50 or 0.0, 1),
                    ttft_p90_ms=round(ttft_q.p95 or 0.0, 1),
                    ttft_p99_ms=round(ttft_q.p99 or 0.0, 1),
                    tpot_mean_ms=round(tpot_q.mean or 0.0, 2),
                    tpot_p90_ms=round(tpot_q.p95 or 0.0, 2),
                    tpot_p99_ms=round(tpot_q.p99 or 0.0, 2),
                    itl_p99_ms=round(percentile(phase_itls, 99.0), 2) if phase_itls else 0.0,
                    output_tps=round(pm.tokens.generated_tokens / safe_wall, 1),
                    wall_s=round(max(pm.wall_s, 0.001), 3),
                    completion_rate=round(n_ok / n_req, 4) if n_req else 0.0,
                )
            )

        safe_total_wall = max(primary.wall_s, 1e-6)
        tot_prompt = primary.tokens.prompt_tokens
        tot_cached = primary.tokens.cached_tokens
        reusable = primary.estimated_recomputation.expected_reusable_tokens
        lost_ratio = primary.estimated_recomputation.estimated_recompute_ratio or 0.0
        ok_turns = sum(1 for t in primary.traces if (not t.is_cold_control) and t.status == "ok")
        slo_gen_toks = sum(
            t.completion_tokens
            for t in primary.traces
            if (not t.is_cold_control) and t.slo_compliant
        )
        goodput_tps = slo_gen_toks / safe_total_wall
        tpot_p50 = primary.overall_tpot_ms.p50 or 0.0
        agent_trace_metrics = AgentTraceGoodputMetrics(
            suite_id=f"apc_endurance_{report.manifest.profile_name}",
            ttft_slo_ms=report.plan.budgets.ttft_slo_ms,
            tpot_slo_ms=report.plan.budgets.tpot_slo_ms,
            num_sessions=report.plan.interleaved_sessions + report.plan.shared_prefix_sessions,
            total_turns=primary.sample_counts.total_requests,
            completed_turns=ok_turns,
            slo_compliant_turns=primary.sample_counts.slo_compliant_requests,
            strict_slo_goodput_ratio=primary.slo_goodput_ratio,
            goodput_output_tps=round(goodput_tps, 2),
            goodput_tps_per_gpu=round(goodput_tps / float(report.manifest.fingerprint.tp_size), 2),
            total_prompt_tokens=tot_prompt,
            reusable_prompt_tokens=reusable,
            actual_cached_tokens=tot_cached,
            lost_kv_reuse_ratio=round(lost_ratio, 4),
            prefix_cache_hit_rate=round(min(1.0, tot_cached / float(tot_prompt)), 4)
            if tot_prompt > 0
            else 0.0,
            fork_events=len(primary.fork_parity),
            ttft_p50_ms=round(primary.overall_warm_ttft_ms.p50 or 0.0, 2),
            ttft_p95_ms=round(primary.overall_warm_ttft_ms.p95 or 0.0, 2),
            ttft_p99_ms=round(primary.overall_warm_ttft_ms.p99 or 0.0, 2),
            tpot_p50_ms=round(tpot_p50, 2),
            tpot_p95_ms=round(primary.overall_tpot_ms.p95 or 0.0, 2),
            median_user_tps=round(1000.0 / tpot_p50, 2) if tpot_p50 > 0.0 else 0.0,
            wall_s=round(primary.wall_s, 3),
        )

    extra_flags: dict[str, str | int | float | bool] = dict(
        report.manifest.fingerprint.extra_flags
    )
    extra_flags.update(
        {
            "endurance_profile": report.manifest.profile_name,
            "workload_id": report.manifest.workload_id,
            "series_mode": report.manifest.series_mode,
            "cache_state": report.manifest.cache_state,
            "seed": report.manifest.seed,
            "schedule_sha256": report.manifest.schedule_sha256,
            "diagnostic_only": report.manifest.diagnostic_only,
            "certification_eligible": cert_eligible,
            "resource_budget_status": report.resource_budget_status,
            "never_reset_service": True,
            "pressure_observed": bool(primary and primary.pressure_evidence.pressure_observed),
            "apc_cache_reuse_verified": bool(
                primary and primary.pressure_evidence.apc_cache_reuse_verified
            ),
            "post_reclaim_recovery_verified": bool(
                primary and primary.pressure_evidence.post_reclaim_recovery_verified
            ),
            "unexercised_paths_count": (
                len(primary.pressure_evidence.unexercised_paths) if primary else 0
            ),
        }
    )
    fp = report.manifest.fingerprint.model_copy(update={"extra_flags": extra_flags})

    receipt = ReceiptV1(
        evalith_version=report.manifest.evalith_version,
        run_id=report.manifest.run_id,
        created_at_utc=report.manifest.created_at_utc,
        suite_id=f"apc_endurance_{report.manifest.profile_name}",
        receipt_kind="diagnostic" if report.manifest.diagnostic_only else report.receipt_kind,
        certification_eligible=cert_eligible,
        certification_block_reasons=block_reasons,
        fingerprint=fp,
        gates=combined_gates,
        scenarios=scenarios,
        agent_trace=agent_trace_metrics,
        notes=report.notes,
    )
    return sanitize_receipt(receipt)


def save_endurance_report(report: EnduranceReportV1, path: Any) -> EnduranceReportV1:
    """Sanitize and write an append-only EnduranceReportV1 JSON artifact."""
    from pathlib import Path

    target = Path(path)
    clean = sanitize_endurance_report(report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(clean.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return clean


def load_endurance_report(path: Any) -> EnduranceReportV1:
    """Load and validate an EnduranceReportV1 JSON artifact."""
    from pathlib import Path

    return EnduranceReportV1.model_validate_json(Path(path).read_text(encoding="utf-8"))
