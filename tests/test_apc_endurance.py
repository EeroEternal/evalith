"""Deterministic fixture, comparison, telemetry, and HTTP end-to-end tests for APC endurance."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from evalith import endurance
from evalith.cli import app
from evalith.client import ChatCompletionResult
from evalith.compare import evaluate_verdict, load_receipt, save_receipt
from evalith.endurance import (
    PHASE_ORDER,
    EnduranceBudgets,
    EndurancePlan,
    EnduranceReportV1,
    builtin_endurance_profile,
    check_endurance_headroom,
    compute_report_content_sha256,
    compute_report_integrity_sha256,
    endurance_report_to_receipt,
    list_builtin_endurance_profiles,
    run_endurance_benchmark,
    save_endurance_report,
)
from evalith.endurance_compare import (
    EnduranceCertificationReceiptV1,
    EnduranceComparisonPolicy,
    PairedEnduranceRun,
    certify_endurance_runs,
    compare_clean_start_vs_preloaded,
    compare_endurance_runs,
    compute_policy_sha256,
    render_endurance_comparison_markdown,
    verify_endurance_certification_receipt,
)
from evalith.privacy import find_privacy_violations
from evalith.schema import EngineFingerprint, GateSuiteResult, VerdictStatus
from evalith.telemetry import (
    CompositeTelemetryAdapter,
    JsonTelemetryAdapter,
    NullTelemetryAdapter,
    PrometheusMetricsAdapter,
    TelemetrySnapshot,
    compute_counter_delta,
    compute_phase_telemetry_delta,
)


class ScriptedTelemetryAdapter:
    """Deterministic telemetry adapter supporting normal increments, missing data, and resets."""

    def __init__(self, *, mode: str = "pressure") -> None:
        self.mode = mode
        self.calls = 0

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot:
        self.calls += 1
        if self.mode == "missing":
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=False,
                source="prometheus",
                error="URLError",
            )
        if self.mode == "zero_pressure":
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=True,
                source="prometheus",
                kv_evictions_total=0,
                checkpoint_reclaims_total=0,
                active_tail_evictions_total=0,
                prefix_cache_queries_total=self.calls * 1000,
                prefix_cache_hits_total=self.calls * 900,
                preemptions_total=0,
                checkpoints_used=12,
                checkpoints_capacity=255,
                kv_cache_usage_perc=0.25,
                gpu_memory_used_mb=14000.0,
                gpu_memory_total_mb=32768.0,
            )
        if self.mode == "counter_reset":
            # Counter drops mid-phase!
            val = 120 if self.calls % 2 == 1 else 5
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=True,
                source="prometheus",
                kv_evictions_total=val,
                checkpoint_reclaims_total=val,
                active_tail_evictions_total=0,
                prefix_cache_queries_total=self.calls * 500,
                prefix_cache_hits_total=self.calls * 400,
                preemptions_total=0,
                checkpoints_used=100,
                checkpoints_capacity=255,
                kv_cache_usage_perc=0.60,
                gpu_memory_used_mb=20000.0,
                gpu_memory_total_mb=32768.0,
            )
        if self.mode == "oom_budget":
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=True,
                source="prometheus",
                kv_evictions_total=self.calls * 4,
                checkpoint_reclaims_total=self.calls * 2,
                active_tail_evictions_total=0,
                prefix_cache_queries_total=self.calls * 2000,
                prefix_cache_hits_total=self.calls * 1600,
                preemptions_total=0,
                checkpoints_used=255,
                checkpoints_capacity=255,
                kv_cache_usage_perc=0.92,
                gpu_memory_used_mb=31500.0,
                gpu_memory_total_mb=32768.0,
            )
        if self.mode == "kv_eviction_only":
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=True,
                source="prometheus",
                kv_evictions_total=self.calls * 10,
                checkpoint_reclaims_total=0,
                active_tail_evictions_total=0,
                prefix_cache_queries_total=self.calls * 4000,
                prefix_cache_hits_total=self.calls * 3200,
                preemptions_total=0,
                checkpoints_used=120,
                checkpoints_capacity=255,
                kv_cache_usage_perc=0.88,
                gpu_memory_used_mb=24500.0,
                gpu_memory_total_mb=32768.0,
            )
        if self.mode == "partial_gpu":
            covered = phase in ("phase1_cold_baseline", "phase2_interleaved_long")
            gpu_val = 24000.0 if covered else None
            return TelemetrySnapshot(
                elapsed_s=elapsed_s,
                phase=phase,
                window_index=window_index,
                available=True,
                source="prometheus",
                kv_evictions_total=self.calls * 10,
                checkpoint_reclaims_total=self.calls * 6,
                active_tail_evictions_total=self.calls,
                prefix_cache_queries_total=self.calls * 4000,
                prefix_cache_hits_total=self.calls * 3200,
                preemptions_total=0,
                checkpoints_used=200,
                checkpoints_capacity=255,
                kv_cache_usage_perc=0.88,
                gpu_memory_used_mb=gpu_val,
                gpu_memory_total_mb=32768.0 if gpu_val is not None else None,
            )
        # Default "pressure" mode: monotonic increments with checkpoint reclaim & eviction evidence.
        return TelemetrySnapshot(
            elapsed_s=elapsed_s,
            phase=phase,
            window_index=window_index,
            available=True,
            source="prometheus",
            kv_evictions_total=self.calls * 10,
            checkpoint_reclaims_total=self.calls * 6,
            active_tail_evictions_total=self.calls,
            prefix_cache_queries_total=self.calls * 4000,
            prefix_cache_hits_total=self.calls * 3200,
            preemptions_total=0,
            checkpoints_used=min(255, 180 + self.calls * 10),
            checkpoints_capacity=255,
            kv_cache_usage_perc=0.88,
            gpu_memory_used_mb=24500.0,
            gpu_memory_total_mb=32768.0,
        )


class EnduranceFixtureClient:
    """Deterministic OpenAI-compatible client stub supporting all 6 phases & fault injection."""

    model = "fixture-model"

    def __init__(
        self,
        *,
        fault: str = "",
        cold_ttft_ms: float = 200.0,
        warm_ttft_ms: float = 25.0,
        tpot_ms: float = 8.0,
    ) -> None:
        self.fault = fault
        self.cold_ttft_ms = cold_ttft_ms
        self.warm_ttft_ms = warm_ttft_ms
        self.tpot_ms = tpot_ms
        self.seen_phases: list[str] = []
        self.call_seq = 0
        self.seen_secrets: list[str] = []
        self.seen_shared_prefixes: set[str] = set()
        self.seen_messages: list[list[dict]] = []

    def check_health(self, *, timeout_s: float = 5.0) -> bool:
        return True

    def chat_completion(self, prompt: str, **kwargs):
        return SimpleNamespace(ok=True, prompt_tokens=1024)

    def probe_prompt_tokens(self, messages, **kwargs) -> int:
        return 260

    def chat_completion_messages(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = True,
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
        extra_headers: dict[str, str] | None = None,
        **kwargs,
    ) -> ChatCompletionResult:
        self.call_seq += 1
        self.seen_messages.append([dict(m) for m in messages])
        phase = (extra_headers or {}).get("x-evalith-phase", "")
        self.seen_phases.append(phase)
        branch_id = (extra_headers or {}).get("x-agent-branch-id", "")

        # Extract PRIVATE_FACT, NAMESPACE, START_KEY from the user archive message.
        user_texts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
        first_user = user_texts[0] if user_texts else ""
        fact_m = re.search(r"PRIVATE_FACT = (\d{6})", first_user)
        ns_m = re.search(r"NAMESPACE = ([A-Za-z0-9_]+)", first_user)
        key_m = re.search(r"START_KEY = ([A-Za-z0-9_]+)", first_user)
        fact = fact_m.group(1) if fact_m else "000000"
        ns = ns_m.group(1) if ns_m else "default_ns"
        start_key = key_m.group(1) if key_m else "K0"
        if fact != "000000" and fact not in self.seen_secrets:
            self.seen_secrets.append(fact)

        shared_m = re.search(r"Shared Repository Archive ([^\s.]+)", first_user)
        shared_tag = shared_m.group(1) if shared_m else None
        shared_warm = shared_tag is not None and shared_tag in self.seen_shared_prefixes
        if shared_tag is not None:
            self.seen_shared_prefixes.add(shared_tag)

        non_sys_msgs = [m for m in messages if m.get("role") != "system"]
        is_cold = (len(non_sys_msgs) == 1 and not shared_warm) or (
            phase == "cold_control_fork_parity"
        )
        prompt_tokens = sum(max(16, len(str(m.get("content") or "").split())) for m in messages)
        cached_tokens = 0 if is_cold else max(0, prompt_tokens - 128)
        reported_cache = True
        if self.fault == "zero_apc_cache":
            cached_tokens = 0
        elif self.fault == "missing_apc_cache_telemetry":
            cached_tokens = 0
            reported_cache = False
        elif self.fault == "missing_cold_control_cache" and phase == "cold_control_fork_parity":
            cached_tokens = 0
            reported_cache = False
        elif self.fault == "cold_control_contaminated" and phase == "cold_control_fork_parity":
            cached_tokens = prompt_tokens - 16
        elif phase == "phase1_cold_baseline" and self.fault == "cold_unexpected_cache":
            cached_tokens = prompt_tokens - 16

        base = ChatCompletionResult(
            ok=True,
            status_code=200,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=16,
            ttft_ms=self.cold_ttft_ms if is_cold else self.warm_ttft_ms,
            tpot_ms=self.tpot_ms,
            itl_ms=[self.tpot_ms, self.tpot_ms * 1.2],
            wall_s=(self.cold_ttft_ms if is_cold else self.warm_ttft_ms) / 1000.0 + 0.08,
            stream_done=True,
            reported_usage=True,
            reported_cache=reported_cache,
        )

        # Fault injections for partial runs / timeouts
        if self.fault == "partial_http_500" and phase == "phase4_delayed_resume":
            return replace(base, ok=False, status_code=500, error="HTTP 500: internal server error")
        if self.fault == "timeout" and phase == "phase4_delayed_resume":
            return replace(base, ok=False, status_code=0, error="timed out waiting for stream")

        # Synthetic replay mode (no tools)
        if tools is None:
            content = f"Confirmed PRIVATE_FACT {fact}."
            if (
                self.fault == "cross_session_leakage"
                and phase == "phase3_shared_prefix"
                and len(self.seen_secrets) >= 2
            ):
                content = f"Confirmed {fact} leaked={self.seen_secrets[0]}"
            return replace(base, finish_reason="stop", content=content)

        # Tool-use mode: determine if this is a fork branch or standard lookup chain.
        fork_prompt = next((t for t in reversed(user_texts) if "Midpoint Fork" in t), None)
        last_msg = messages[-1]

        if fork_prompt is not None:
            branch_m = re.search(r"branch=([A-Za-z0-9_]+)", fork_prompt)
            fork_branch = branch_m.group(1) if branch_m else "fork_branch"
            if last_msg.get("role") == "tool":
                payload = json.loads(last_msg["content"])
                if "fork_resolution" in payload:
                    ans = f"{fact}:{payload['fork_resolution']}"
                    if self.fault == "fork_corruption" and phase != "cold_control_fork_parity":
                        ans = f"{fact}:999999"
                    return replace(base, finish_reason="stop", content=ans)
                next_step = int(payload["next_step"])
            else:
                next_step = 1
            args: dict[str, object] = {"branch": fork_branch, "step": next_step}
            if self.fault == "malformed_tool_bool_as_int":
                args = {"branch": fork_branch, "step": True}
            fork_call_id = f"call-{self.call_seq}"
            if self.fault == "random_tool_call_ids":
                import uuid

                fork_call_id = f"call_{uuid.uuid4().hex[:10]}"
            call = {
                "id": fork_call_id,
                "type": "function",
                "function": {"name": "verify_checkpoint", "arguments": json.dumps(args)},
            }
            return replace(base, finish_reason="tool_calls", tool_calls=[call])

        # Standard lookup_fact session (Phase 1, 2, 3, 4, or Phase 5 original branch resume)
        if last_msg.get("role") == "tool":
            payload = json.loads(last_msg["content"])
            if "resolution" in payload:
                ans = f"{fact}:{payload['resolution']}"
                if (
                    self.fault == "cross_session_leakage"
                    and phase == "phase3_shared_prefix"
                    and len(self.seen_secrets) >= 2
                ):
                    other = next(s for s in self.seen_secrets if s != fact)
                    ans = f"{fact}:{payload['resolution']} leak {other}"
                if (
                    self.fault == "original_tail_corruption"
                    and phase == "phase5_midpoint_fork"
                    and ":fork:" not in branch_id
                ):
                    ans = f"{fact}:000000"
                return replace(base, finish_reason="stop", content=ans)
            next_key = payload["next_key"]
        else:
            next_key = start_key

        call_id = f"call-{self.call_seq}"
        if self.fault == "random_tool_call_ids":
            import uuid

            call_id = f"call_{uuid.uuid4().hex[:10]}"
        tool_name = "lookup_fact"
        arg_str = json.dumps({"key": next_key, "namespace": ns})

        if self.fault == "malformed_tool_json" and self.call_seq == 1:
            arg_str = '{"key": "broken'
        elif self.fault == "malformed_tool_name" and self.call_seq == 1:
            tool_name = "wrong_tool"
        elif self.fault == "malformed_tool_type" and self.call_seq == 1:
            arg_str = json.dumps({"key": 12345, "namespace": ns})
        elif self.fault == "duplicate_call_id":
            call_id = "dup-call-id"
        elif self.fault == "truncated_stream" and self.call_seq == 1:
            return replace(base, stream_done=False, finish_reason="tool_calls", tool_calls=[])

        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": arg_str},
        }
        return replace(base, finish_reason="tool_calls", tool_calls=[call])


def _smoke_plan(**overrides) -> EndurancePlan:
    base = builtin_endurance_profile("smoke")
    data = base.model_dump()
    data.update(
        {
            "cold_baseline_sessions": 2,
            "cold_baseline_tokens": 512,
            "interleaved_sessions": 4,
            "target_context_tokens": 1024,
            "turns_per_session": 2,
            "shared_prefix_sessions": 4,
            "shared_prefix_tokens": 512,
            "shared_suffix_tokens": 128,
            "resume_turns": 1,
            "fork_hops": 2,
            "tool_result_tokens": 64,
            "concurrency": 1,
            "endurance_duration_s": 0.0,
            "endurance_min_cycles": 1,
            "endurance_max_cycles": 1,
            "time_window_s": 0.05,
        }
    )
    data.update(overrides)
    return EndurancePlan.model_validate(data)


def _fp(version: str = "v1.0.0", engine: str = "zstep") -> EngineFingerprint:
    return EngineFingerprint(
        engine=engine,
        version=version,
        model="fixture-model",
        hardware="sm120-8x5090",
        tp_size=8,
    )


@pytest.fixture
def pass_canonical_gates(monkeypatch):
    monkeypatch.setattr(
        endurance,
        "run_gate_suite",
        lambda *a, **kw: GateSuiteResult(passed=True, cases=[], failed_case_ids=[]),
    )


# =============================================================================
# 1. Six-Phase Execution, Separate Series, Cold Control Ordering & Telemetry
# =============================================================================


def test_six_phases_both_series_kept_separate_and_cold_control_runs_last(pass_canonical_gates):
    client = EnduranceFixtureClient()
    plan = _smoke_plan(series_mode="both")
    report = run_endurance_benchmark(
        client,
        plan,
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    assert report.passed
    assert report.manifest.never_reset_service is True
    assert set(report.series.keys()) == {"tool_use", "synthetic_replay"}

    for sname in ("tool_use", "synthetic_replay"):
        ser = report.series[sname]
        assert ser.passed
        assert not ser.partial_run
        assert list(ser.phases.keys()) == list(PHASE_ORDER)
        assert ser.cold_control_metrics is not None
        assert ser.estimated_recomputation.label == "client_estimate_not_engine_counter"
        assert ser.pressure_evidence.pressure_observed is True
        assert ser.pressure_evidence.post_reclaim_continuation_observed is True
        assert ser.pressure_evidence.fork_vs_cold_parity_verified is True
        assert ser.pressure_evidence.original_tail_recovery_verified is True
        assert ser.pressure_evidence.unexercised_paths == []

        # Cold controls MUST run strictly after phase6_endurance_loop
        # so they never evict measured turns.
        measured_indices = [
            i for i, t in enumerate(ser.traces) if t.phase == "phase6_endurance_loop"
        ]
        cold_ctrl_indices = [
            i for i, t in enumerate(ser.traces) if t.is_cold_control
        ]
        assert measured_indices and cold_ctrl_indices
        assert min(cold_ctrl_indices) > max(measured_indices)


def test_zero_pressure_explicitly_flags_unexercised_paths(pass_canonical_gates):
    client = EnduranceFixtureClient()
    report = run_endurance_benchmark(
        client,
        _smoke_plan(),
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="zero_pressure"),
    )
    assert report.passed
    pe = report.series["tool_use"].pressure_evidence
    assert pe.pressure_observed is False
    assert pe.post_reclaim_continuation_observed is False
    assert pe.fork_vs_cold_parity_verified is True
    assert pe.original_tail_recovery_verified is True
    assert "kv_eviction_unexercised" in pe.unexercised_paths
    assert "checkpoint_reclaim_unexercised" in pe.unexercised_paths
    assert "post_reclaim_continuation_unexercised" in pe.unexercised_paths


# =============================================================================
# 2. Deterministic Failure Fixtures (AC 2): Malformed Tools, Cross-Session
#    Leakage, Fork Corruption, Missing Counters, Counter Resets, Partial Runs
# =============================================================================


@pytest.mark.parametrize(
    ("fault", "expected_failed_gate"),
    [
        ("malformed_tool_json", "tool_call_validity"),
        ("malformed_tool_name", "tool_call_validity"),
        ("malformed_tool_type", "tool_call_validity"),
        ("malformed_tool_bool_as_int", "tool_call_validity"),
        ("duplicate_call_id", "tool_call_validity"),
        ("truncated_stream", "tool_call_validity"),
        ("cross_session_leakage", "cross_session_isolation"),
        ("fork_corruption", "fork_vs_cold_parity"),
        ("original_tail_corruption", "original_tail_recovery"),
        ("partial_http_500", "run_completeness"),
        ("timeout", "run_completeness"),
        ("cold_unexpected_cache", "phase1_cold_cache_evidence"),
    ],
)
def test_deterministic_failure_fixtures_fail_required_gates(
    pass_canonical_gates,
    fault: str,
    expected_failed_gate: str,
):
    client = EnduranceFixtureClient(fault=fault)
    report = run_endurance_benchmark(
        client,
        _smoke_plan(),
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    assert not report.passed
    assert not report.endurance_gates.passed
    assert expected_failed_gate in report.endurance_gates.failed_case_ids

    # Converted Evolith ReceiptV1 MUST also fail gates and block performance admission!
    receipt = endurance_report_to_receipt(report)
    assert not receipt.gates.passed
    assert expected_failed_gate in receipt.gates.failed_case_ids


def test_missing_counters_reported_unavailable_never_zero(pass_canonical_gates):
    client = EnduranceFixtureClient()
    report = run_endurance_benchmark(
        client,
        _smoke_plan(),
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="missing"),
    )
    ser = report.series["tool_use"]
    for pm in ser.phases.values():
        assert pm.telemetry is not None
        assert pm.telemetry.telemetry_status == "unavailable"
        assert pm.telemetry.kv_evictions.status == "unavailable"
        assert pm.telemetry.kv_evictions.delta is None
        assert pm.telemetry.checkpoint_reclaims.delta is None
        assert pm.telemetry.active_tail_evictions.delta is None
        assert pm.telemetry.peak_gpu_memory_used_mb is None
        assert pm.telemetry.eviction_attribution.status == "unavailable"
    assert "engine_telemetry_unavailable" in ser.pressure_evidence.unexercised_paths
    assert ser.pressure_evidence.pressure_observed is False


def test_counter_reset_detected_and_delta_withheld(pass_canonical_gates):
    client = EnduranceFixtureClient()
    report = run_endurance_benchmark(
        client,
        _smoke_plan(),
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="counter_reset"),
    )
    ser = report.series["tool_use"]
    reset_phases = [
        pm
        for pm in ser.phases.values()
        if pm.telemetry is not None and pm.telemetry.telemetry_status == "counter_reset"
    ]
    assert reset_phases
    for pm in reset_phases:
        assert pm.telemetry is not None
        assert pm.telemetry.kv_evictions.status == "counter_reset"
        assert pm.telemetry.kv_evictions.reset_detected is True
        assert pm.telemetry.kv_evictions.delta is None
        assert pm.telemetry.eviction_attribution.status == "counter_reset"
    assert ser.pressure_evidence.counter_resets_detected
    assert "counter_reset_invalidated_telemetry" in ser.pressure_evidence.unexercised_paths


def test_preflight_headroom_blocks_oversized_plan_before_traffic(pass_canonical_gates):
    plan = _smoke_plan(
        target_context_tokens=65536,
        interleaved_sessions=4,
        concurrency=4,
        budgets=EnduranceBudgets(
            max_model_len=32768,
            kv_cache_capacity_tokens=100000,
            generation_headroom_tokens=2048,
        ),
    )
    headroom = check_endurance_headroom(plan)
    assert not headroom.passed
    assert any("insufficient_generation_headroom" in r for r in headroom.reasons)
    assert any("insufficient_kv_headroom" in r for r in headroom.reasons)

    client = EnduranceFixtureClient()
    report = run_endurance_benchmark(client, plan, fingerprint=_fp())
    assert not report.passed
    assert "preflight_headroom" in report.endurance_gates.failed_case_ids
    assert client.seen_phases == []


def test_gpu_memory_budget_violation_fails_resource_gate(pass_canonical_gates):
    plan = _smoke_plan(budgets=EnduranceBudgets(max_gpu_memory_mb=28000.0))
    report = run_endurance_benchmark(
        EnduranceFixtureClient(),
        plan,
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="oom_budget"),
    )
    assert not report.passed
    assert "resource_budget" in report.endurance_gates.failed_case_ids


# =============================================================================
# 3. Comparison Fixtures (AC 3): Faster Cold TTFT + Worse Warm Tails, AB/BA,
#    Inconclusive, Diagnostic Guard, Clean-Start vs Preloaded
# =============================================================================


def _reseal(rep: EnduranceReportV1) -> EnduranceReportV1:
    rep = rep.model_copy(
        update={
            "manifest": rep.manifest.model_copy(
                update={"content_sha256": compute_report_content_sha256(rep)}
            )
        }
    )
    return rep.model_copy(
        update={
            "manifest": rep.manifest.model_copy(
                update={"integrity_sha256": compute_report_integrity_sha256(rep)}
            )
        }
    )


def _make_run(
    pass_canonical_gates,
    *,
    cold_ttft_ms: float,
    warm_ttft_ms: float,
    tpot_ms: float = 8.0,
    version: str = "v1",
    diagnostic_only: bool = False,
    cache_state: str = "clean_start",
    seed: int = 42,
    fault: str = "",
    telemetry_mode: str = "pressure",
) -> EnduranceReportV1:
    plan = _smoke_plan(
        diagnostic_only=diagnostic_only,
        cache_state=cache_state,
        seed=seed,
    )
    client = EnduranceFixtureClient(
        fault=fault,
        cold_ttft_ms=cold_ttft_ms,
        warm_ttft_ms=warm_ttft_ms,
        tpot_ms=tpot_ms,
    )
    report = run_endurance_benchmark(
        client,
        plan,
        fingerprint=_fp(version=version),
        telemetry=ScriptedTelemetryAdapter(mode=telemetry_mode),
    )
    # Normalize wall-clock-derived throughput/task-completion from deterministic simulated
    # request wall_s so microsecond Python GC jitter never flakes comparison assertions.
    for ser in report.series.values():
        sim_wall = max(0.1, sum(t.wall_s for t in ser.traces if not t.is_cold_control))
        ser.wall_s = round(sim_wall, 3)
        ser.measured_wall_s = round(sim_wall, 3)
        ser.total_execution_wall_s = round(sim_wall + ser.cold_control_wall_s, 3)
        ser.successful_tasks_per_hour = round(
            3600.0 * ser.sample_counts.completed_tasks / sim_wall, 2
        )
        ser.slo_goodput_tasks_per_hour = round(
            ser.successful_tasks_per_hour * ser.slo_goodput_ratio, 2
        )
        ser.overall_task_completion_s = ser.overall_task_completion_s.model_copy(
            update={
                "p50": round(warm_ttft_ms / 1000.0 + 0.1, 3),
                "p95": round(warm_ttft_ms / 1000.0 + 0.15, 3),
                "p99": round(warm_ttft_ms / 1000.0 + 0.2, 3),
                "mean": round(warm_ttft_ms / 1000.0 + 0.12, 3),
            }
        )
        for pname, pm in ser.phases.items():
            p_wall = max(0.05, sum(t.wall_s for t in ser.traces if t.phase == pname))
            pm.wall_s = round(p_wall, 3)
            pm.successful_tasks_per_hour = round(
                3600.0 * pm.sample_counts.completed_tasks / p_wall, 2
            )
            pm.slo_goodput_tasks_per_hour = round(
                pm.successful_tasks_per_hour * pm.slo_goodput_ratio, 2
            )
    # Recompute content_sha256 & integrity_sha256 after normalizing deterministic test timings.
    return _reseal(report)


def test_comparison_catches_faster_cold_ttft_with_worse_warm_tails(pass_canonical_gates):
    # Pair 1 (AB): incumbent then candidate (seed 42)
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=400.0, warm_ttft_ms=50.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=320.0, warm_ttft_ms=70.0, version="cand", seed=42
    )
    # Pair 2 (BA): candidate then incumbent (seed 43)
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=320.0, warm_ttft_ms=70.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=400.0, warm_ttft_ms=50.0, version="inc", seed=43
    )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.REJECTED
    sv = verdict.series_verdicts["tool_use"]
    assert sv.cold_faster_warm_tail_worse is True
    assert sv.cold_ttft.delta_p50_pct is not None and sv.cold_ttft.delta_p50_pct < -15.0
    assert sv.warm_ttft.delta_p95_pct is not None and sv.warm_ttft.delta_p95_pct > 25.0
    assert sv.warm_ttft.delta_p99_pct is not None and sv.warm_ttft.delta_p99_pct > 25.0

    md = render_endurance_comparison_markdown(verdict)
    assert "**Cold TTFT**" in md
    assert "**Warm TTFT**" in md
    assert "cold_faster_warm_tail_worse" in md


def test_comparison_accepts_matched_ab_ba_warm_improvement(pass_canonical_gates):
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=60.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=60.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.ACCEPTED
    sv = verdict.series_verdicts["tool_use"]
    assert sv.cold_faster_warm_tail_worse is False
    assert sv.warm_ttft.delta_p50_pct == pytest.approx(-25.0)


def test_diagnostic_runs_can_never_certify_accepted(pass_canonical_gates):
    inc_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=80.0,
        diagnostic_only=True,
        version="inc",
        seed=42,
    )
    cand_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=290.0,
        warm_ttft_ms=55.0,
        diagnostic_only=True,
        version="cand",
        seed=42,
    )
    cand_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=290.0,
        warm_ttft_ms=55.0,
        diagnostic_only=True,
        version="cand",
        seed=43,
    )
    inc_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=80.0,
        diagnostic_only=True,
        version="inc",
        seed=43,
    )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert verdict.series_verdicts["tool_use"].diagnostic_blocked is True


def test_comparison_marks_insufficient_or_incompatible_inconclusive(pass_canonical_gates):
    inc = _make_run(pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, seed=42)
    cand = _make_run(pass_canonical_gates, cold_ttft_ms=290.0, warm_ttft_ms=60.0, seed=42)
    # Single pair -> insufficient pairs & unbalanced order -> INCONCLUSIVE
    v_small = compare_endurance_runs(
        [PairedEnduranceRun(order="AB", candidate=cand, incumbent=inc)],
        policy=EnduranceComparisonPolicy(min_ab_ba_pairs=2, min_warm_samples_per_run=5),
    )
    assert v_small.status == VerdictStatus.INCONCLUSIVE
    assert v_small.series_verdicts["tool_use"].insufficiency_issues

    # Mismatched seed -> incompatible evidence -> INCONCLUSIVE
    cand_diff_seed = _make_run(pass_canonical_gates, cold_ttft_ms=290.0, warm_ttft_ms=60.0, seed=99)
    v_incompat = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_diff_seed, incumbent=inc),
            PairedEnduranceRun(order="BA", candidate=cand_diff_seed, incumbent=inc),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert v_incompat.status == VerdictStatus.INCONCLUSIVE
    assert v_incompat.series_verdicts["tool_use"].compatibility_issues


def test_comparison_blocks_candidate_with_gate_failure(pass_canonical_gates):
    inc = _make_run(pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0)
    cand_bad = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=100.0,
        warm_ttft_ms=20.0,
        fault="cross_session_leakage",
    )
    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_bad, incumbent=inc),
            PairedEnduranceRun(order="BA", candidate=cand_bad, incumbent=inc),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.REJECTED
    assert verdict.series_verdicts["tool_use"].gate_or_resource_failures


def test_clean_start_vs_preloaded_matched_schedule(pass_canonical_gates):
    clean = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=60.0,
        cache_state="clean_start",
        seed=77,
    )
    preloaded = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=280.0,
        warm_ttft_ms=75.0,
        cache_state="preloaded",
        seed=77,
    )
    res = compare_clean_start_vs_preloaded(clean, preloaded)
    assert res.compatible is True
    assert res.warm_ttft.delta_p50_pct == pytest.approx(25.0)
    assert res.cold_ttft.delta_p50_pct is not None and res.cold_ttft.delta_p50_pct < 0.0


# =============================================================================
# 4. Real HTTP Server + Prometheus Scraper + CLI + Evolith Receipt Validation
# =============================================================================


def test_cli_endurance_http_end_to_end_and_evolith_receipt(tmp_path: Path):
    """Run HTTP SSE + Prometheus /metrics server; verify CLI, receipts, privacy & exit codes."""
    stub = EnduranceFixtureClient(cold_ttft_ms=150.0, warm_ttft_ms=20.0, tpot_ms=6.0)
    metrics_state = {"evictions": 100, "reclaims": 50}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format_str, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/metrics":
                with lock:
                    metrics_state["evictions"] += 7
                    metrics_state["reclaims"] += 3
                    ev = metrics_state["evictions"]
                    rec = metrics_state["reclaims"]
                body = (
                    "# TYPE zstep:prefix_cache_evictions_total counter\n"
                    f"zstep:prefix_cache_evictions_total {ev}\n"
                    "# TYPE zstep:apc_recurrent_internal_reclaims_total counter\n"
                    f"zstep:apc_recurrent_internal_reclaims_total {rec}\n"
                    "# TYPE zstep:apc_recurrent_checkpoints_used gauge\n"
                    "zstep:apc_recurrent_checkpoints_used 240\n"
                    "# TYPE zstep:apc_recurrent_checkpoints_capacity gauge\n"
                    "zstep:apc_recurrent_checkpoints_capacity 255\n"
                    "# TYPE zstep:kv_cache_usage_perc gauge\n"
                    "zstep:kv_cache_usage_perc 0.89\n"
                    "# TYPE DCGM_FI_DEV_FB_USED gauge\n"
                    'DCGM_FI_DEV_FB_USED{gpu="0"} 12000\n'
                    'DCGM_FI_DEV_FB_USED{gpu="1"} 12500\n'
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req["messages"]
            if not req.get("stream"):
                prompt = messages[0]["content"]
                if req.get("max_tokens") == 1:
                    usage = {
                        "prompt_tokens": 260,
                        "completion_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                    text = "ok"
                else:
                    code = next((c for c in ("739184", "842917", "519283") if c in prompt), None)
                    text = code or ("Paris" if "France" in prompt else "1591")
                    usage = {
                        "prompt_tokens": 33000,
                        "completion_tokens": 8,
                        "prompt_tokens_details": {"cached_tokens": 20000},
                    }
                payload = json.dumps(
                    {"choices": [{"message": {"content": text}}], "usage": usage}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return

            headers = {
                "x-evalith-phase": self.headers.get("x-evalith-phase", ""),
                "x-agent-branch-id": self.headers.get("x-agent-branch-id", ""),
            }
            with lock:
                res = stub.chat_completion_messages(
                    messages,
                    max_tokens=req["max_tokens"],
                    tools=req.get("tools"),
                    extra_headers=headers,
                )
            frames = [
                {
                    "choices": [
                        {
                            "delta": {"content": res.content, "tool_calls": res.tool_calls},
                            "finish_reason": res.finish_reason,
                        }
                    ]
                },
                {
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
                    }
                },
            ]
            sse = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse.encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        tested_patch = tmp_path / "fixture.patch"
        tested_patch.write_bytes(b"fixture changes")
        out_path = tmp_path / "endurance_smoke.json"
        receipt_path = tmp_path / "evolith_receipt.json"
        ledger_path = tmp_path / "ledger.jsonl"
        runner = CliRunner()
        res = runner.invoke(
            app,
            [
                "endurance",
                "--endpoint",
                f"http://127.0.0.1:{port}",
                "--model",
                "fixture-model",
                "--profile",
                "smoke",
                "--concurrency",
                "1",
                "--target-context-tokens",
                "1024",
                "--metrics-url",
                f"http://127.0.0.1:{port}/metrics",
                "--engine",
                "zstep",
                "--version",
                "wave35-test",
                "--tested-patch",
                str(tested_patch),
                "--apc-eviction-policy",
                "2q",
                "--hardware",
                "sm120-8x5090",
                "--tp-size",
                "8",
                "--api-key",
                "super-secret-token",
                "--output",
                str(out_path),
                "--save-receipt",
                str(receipt_path),
                "--ledger",
                str(ledger_path),
            ],
        )
        assert res.exit_code == 0, res.output
        assert out_path.is_file() and receipt_path.is_file() and ledger_path.is_file()
        flags = endurance.load_endurance_report(out_path).manifest.fingerprint.extra_flags
        assert flags["patch_sha256"] == hashlib.sha256(tested_patch.read_bytes()).hexdigest()
        assert flags["apc_eviction_policy"] == "2q"

        # Append-only guard refuses overwriting existing --output path
        res_overwrite = runner.invoke(
            app,
            [
                "endurance",
                "--endpoint",
                f"http://127.0.0.1:{port}",
                "--model",
                "fixture-model",
                "--profile",
                "smoke",
                "--output",
                str(out_path),
            ],
        )
        assert res_overwrite.exit_code != 0

        # Validate privacy on both artifacts
        out_text = out_path.read_text(encoding="utf-8")
        rec_text = receipt_path.read_text(encoding="utf-8")
        assert find_privacy_violations(out_text) == []
        assert find_privacy_violations(rec_text) == []
        assert "super-secret-token" not in out_text
        assert "PRIVATE_FACT" not in out_text

        # Validate endurance report telemetry from live Prometheus scrape
        report = EnduranceReportV1.model_validate_json(out_text)
        assert report.passed
        ser = report.series["tool_use"]
        assert ser.pressure_evidence.pressure_observed is True
        assert ser.pressure_evidence.post_reclaim_continuation_observed is True
        p2_tel = ser.phases["phase2_interleaved_long"].telemetry
        assert p2_tel is not None
        assert p2_tel.kv_evictions.status == "available"
        assert (p2_tel.kv_evictions.delta or 0) > 0
        assert p2_tel.peak_gpu_memory_used_mb == 24500.0

        # Validate Evolith ReceiptV1 wire compatibility (smoke profile is diagnostic-only ->
        # fail-closed certification_eligible=False so Evolith cannot promote smoke runs!)
        receipt = load_receipt(receipt_path)
        assert receipt.schema_version == "evalith.receipt.v1"
        assert receipt.receipt_kind == "diagnostic"
        assert receipt.certification_eligible is False
        assert receipt.gates.passed is False
        assert "certification_eligibility" in receipt.gates.failed_case_ids
        assert len(receipt.scenarios) == 6
        assert receipt.agent_trace is not None
        assert receipt.fingerprint.extra_flags["endurance_profile"] == "smoke"
        assert receipt.fingerprint.extra_flags["never_reset_service"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_cli_endurance_fails_nonzero_on_gate_failure_and_compare_cli_exit_codes(
    pass_canonical_gates,
    tmp_path: Path,
    monkeypatch,
):
    # CLI endurance exits 1 on required gate failure and still preserves diagnostics!
    monkeypatch.setattr(
        "evalith.cli.OpenAIEndpointClient",
        lambda *a, **kw: EnduranceFixtureClient(fault="malformed_tool_json"),
    )
    bad_out = tmp_path / "failed_endurance.json"
    bad_rec = tmp_path / "failed_receipt.json"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "endurance",
            "--endpoint",
            "http://fixture.invalid",
            "--model",
            "fixture-model",
            "--profile",
            "smoke",
            "--concurrency",
            "1",
            "--output",
            str(bad_out),
            "--save-receipt",
            str(bad_rec),
        ],
    )
    assert res.exit_code == 1
    assert bad_out.is_file() and bad_rec.is_file()
    failed_report = EnduranceReportV1.model_validate_json(bad_out.read_text(encoding="utf-8"))
    assert not failed_report.passed
    assert "tool_call_validity" in failed_report.endurance_gates.failed_case_ids

    # CLI endurance-compare exit codes: 1=REJECTED, 2=INCONCLUSIVE, 0=ACCEPTED
    inc1 = tmp_path / "inc1.json"
    inc2 = tmp_path / "inc2.json"
    cand_win1 = tmp_path / "cand_win1.json"
    cand_win2 = tmp_path / "cand_win2.json"
    cand_reg1 = tmp_path / "cand_reg1.json"
    cand_reg2 = tmp_path / "cand_reg2.json"

    # Pair 1 (AB): incumbent then candidate (seed 42)
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=400.0, warm_ttft_ms=60.0, version="inc", seed=42
        ),
        inc1,
    )
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=390.0, warm_ttft_ms=45.0, version="cand", seed=42
        ),
        cand_win1,
    )
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=90.0, version="cand", seed=42
        ),
        cand_reg1,
    )
    # Pair 2 (BA): candidate then incumbent (seed 43)
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=390.0, warm_ttft_ms=45.0, version="cand", seed=43
        ),
        cand_win2,
    )
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=90.0, version="cand", seed=43
        ),
        cand_reg2,
    )
    save_endurance_report(
        _make_run(
            pass_canonical_gates, cold_ttft_ms=400.0, warm_ttft_ms=60.0, version="inc", seed=43
        ),
        inc2,
    )

    md_out = tmp_path / "compare.md"
    json_out = tmp_path / "compare.json"
    res_acc = runner.invoke(
        app,
        [
            "endurance-compare",
            "--candidate", str(cand_win1),
            "--candidate", str(cand_win2),
            "--incumbent", str(inc1),
            "--incumbent", str(inc2),
            "--orders", "AB,BA",
            "--min-warm-samples", "5",
            "--json-out", str(json_out),
            "--markdown-out", str(md_out),
        ],
    )
    assert res_acc.exit_code == 0, res_acc.output
    assert json_out.is_file() and md_out.is_file()

    res_rej = runner.invoke(
        app,
        [
            "endurance-compare",
            "--candidate", str(cand_reg1),
            "--candidate", str(cand_reg2),
            "--incumbent", str(inc1),
            "--incumbent", str(inc2),
            "--orders", "AB,BA",
            "--min-warm-samples", "5",
        ],
    )
    assert res_rej.exit_code == 1

    res_inc = runner.invoke(
        app,
        [
            "endurance-compare",
            "--candidate", str(cand_win1),
            "--incumbent", str(inc1),
            "--orders", "AB",
            "--min-pairs", "2",
            "--min-warm-samples", "5",
        ],
    )
    assert res_inc.exit_code == 2


def test_telemetry_unit_adapters_and_composite_delta():
    # Direct unit test on counter delta reset + composite adapter fallback
    snaps = [
        TelemetrySnapshot(phase="p2", available=True, kv_evictions_total=50),
        TelemetrySnapshot(phase="p2", available=True, kv_evictions_total=80),
        TelemetrySnapshot(phase="p2", available=True, kv_evictions_total=12),
    ]
    delta = compute_counter_delta(snaps, "kv_evictions_total")
    assert delta.status == "counter_reset"
    assert delta.reset_detected is True
    assert delta.delta is None

    phase_delta = compute_phase_telemetry_delta("p2", snaps)
    assert phase_delta.eviction_attribution.status == "counter_reset"
    assert "kv_evictions_total" in phase_delta.counter_resets

    # Null + unreachable HTTP adapters stay cleanly unavailable without throwing
    comp = CompositeTelemetryAdapter(
        [
            NullTelemetryAdapter(),
            PrometheusMetricsAdapter("http://127.0.0.1:1/metrics", timeout_s=0.1),
            JsonTelemetryAdapter("http://127.0.0.1:1/gpu", timeout_s=0.1),
        ]
    )
    snap = comp.collect(phase="p1", elapsed_s=0.5)
    assert snap.available is False
    assert snap.kv_evictions_total is None
    assert snap.gpu_memory_used_mb is None


def test_core_modules_free_of_torch_cuda_and_z3():
    """Verify endurance and telemetry core modules stay pure stdlib HTTP with zero Torch/CUDA/Z3."""
    root = Path(__file__).resolve().parents[1] / "src" / "evalith"
    for mod_name in ("telemetry.py", "endurance.py", "endurance_compare.py"):
        src = (root / mod_name).read_text(encoding="utf-8")
        assert "import torch" not in src
        assert "from torch" not in src
        assert "import z3" not in src
        assert "from z3" not in src
        assert "pynvml" not in src


def test_window_drift_regression_is_rejected(pass_canonical_gates):
    inc1 = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=50.0, version="inc", seed=42
    )
    cand1 = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=50.0, version="cand", seed=42
    )
    cand2 = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=50.0, version="cand", seed=43
    )
    inc2 = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=50.0, version="inc", seed=43
    )

    for rep in (inc1, inc2):
        rep.series["tool_use"].window_drift.window_count = 3
        rep.series["tool_use"].window_drift.warm_ttft_p95_drift_pct = 2.0
    for rep in (cand1, cand2):
        rep.series["tool_use"].window_drift.window_count = 3
        rep.series["tool_use"].window_drift.warm_ttft_p95_drift_pct = 22.0
    inc1, inc2, cand1, cand2 = [_reseal(r) for r in (inc1, inc2, cand1, cand2)]

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand1, incumbent=inc1),
            PairedEnduranceRun(order="BA", candidate=cand2, incumbent=inc2),
        ],
        policy=EnduranceComparisonPolicy(
            min_warm_samples_per_run=5, max_window_drift_regression_pp=5.0
        ),
    )
    assert verdict.status == VerdictStatus.REJECTED
    assert any("drift" in r for r in verdict.series_verdicts["tool_use"].regression_reasons)


def test_clean_start_vs_preloaded_rejects_mismatched_seed(pass_canonical_gates):
    clean = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=60.0,
        cache_state="clean_start",
        seed=1,
    )
    preloaded = _make_run(
        pass_canonical_gates, cold_ttft_ms=280.0, warm_ttft_ms=65.0, cache_state="preloaded", seed=2
    )
    res = compare_clean_start_vs_preloaded(clean, preloaded)
    assert res.compatible is False
    assert any("seed mismatch" in i for i in res.compatibility_issues)


# =============================================================================
# 5. Adversarial Negative Regression Tests (P0-1, P0-2, P0-3, P1-1, P1-2, P2)
# =============================================================================


def test_p0_1_diagnostic_receipt_cannot_be_certified_by_evalith_or_evolith(
    pass_canonical_gates,
    tmp_path: Path,
):
    """Diagnostic endurance receipts MUST fail-closed in Evalith AND Evolith adjudication."""
    diag_report = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=250.0,
        warm_ttft_ms=20.0,
        diagnostic_only=True,
        version="cand-smoke",
    )
    assert diag_report.passed is True
    assert diag_report.receipt_kind == "diagnostic"
    assert diag_report.certification_eligible is False

    receipt = endurance_report_to_receipt(diag_report)
    assert receipt.receipt_kind == "diagnostic"
    assert receipt.certification_eligible is False
    assert receipt.gates.passed is False
    assert "certification_eligibility" in receipt.gates.failed_case_ids

    # Evalith compare MUST NOT return ACCEPTED (even without incumbent).
    ev_verdict = evaluate_verdict(receipt)
    assert ev_verdict.status != VerdictStatus.ACCEPTED

    # Direct Evalith -> Evolith cross-repo negative test (when sibling evolith repo exists).
    evolith_src = Path(__file__).resolve().parents[2] / "evolith" / "src"
    if evolith_src.is_dir():
        import sys

        if str(evolith_src) not in sys.path:
            sys.path.insert(0, str(evolith_src))
        from evolith.core.evalith_receipt import (
            EvalithVerdictStatus,
            adjudicate_evalith_receipt,
            load_evalith_receipt,
        )

        rec_path = tmp_path / "diag.receipt.v1.json"
        save_receipt(receipt, rec_path)
        loaded = load_evalith_receipt(rec_path, enforce_privacy=True)
        evo_verdict = adjudicate_evalith_receipt(loaded)
        assert evo_verdict.status != EvalithVerdictStatus.ACCEPTED


def test_p0_2_duplicate_and_renamed_ab_ba_reports_are_inconclusive(pass_canonical_gates):
    """Reusing the same report pair as AB and BA (even after renaming run_id) -> INCONCLUSIVE."""
    inc = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )

    # 1) Exact same objects tagged AB and BA
    v_dup = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand, incumbent=inc),
            PairedEnduranceRun(order="BA", candidate=cand, incumbent=inc),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert v_dup.status == VerdictStatus.INCONCLUSIVE
    sv = v_dup.series_verdicts["tool_use"]
    assert any("duplicate_run_id" in i for i in sv.compatibility_issues)
    assert any("duplicate_report_content" in i for i in sv.compatibility_issues)

    # 2) Mutating ONLY run_id & timestamps on cloned reports STILL caught by content_sha256!
    cand_clone = _reseal(
        cand.model_copy(
            update={
                "manifest": cand.manifest.model_copy(
                    update={
                        "run_id": "forged-cand-run-2",
                        "started_epoch_s": cand.manifest.finished_epoch_s + 10.0,
                        "finished_epoch_s": cand.manifest.finished_epoch_s + 20.0,
                    }
                )
            }
        )
    )
    inc_clone = _reseal(
        inc.model_copy(
            update={
                "manifest": inc.manifest.model_copy(
                    update={
                        "run_id": "forged-inc-run-2",
                        "started_epoch_s": cand.manifest.finished_epoch_s + 30.0,
                        "finished_epoch_s": cand.manifest.finished_epoch_s + 40.0,
                    }
                )
            }
        )
    )
    v_cloned = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand, incumbent=inc),
            PairedEnduranceRun(order="BA", candidate=cand_clone, incumbent=inc_clone),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert v_cloned.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "duplicate_report_content" in i
        for i in v_cloned.series_verdicts["tool_use"].compatibility_issues
    )

    # 3) Execution order mismatch: cand ran before inc, yet labeled AB
    cand_early = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    inc_late = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )
    v_order = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_early, incumbent=inc_late),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert v_order.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "ab_temporal_order_or_overlap_violation" in i
        for i in v_order.series_verdicts["tool_use"].compatibility_issues
    )


def test_p0_3_apc_zero_cache_and_missing_cache_and_cold_contamination(pass_canonical_gates):
    """Enforce APC-01..04: zero reuse fails, missing cache is INCONCLUSIVE, hot cold-ref fails."""
    # APC-02: apc_mode=required with cached_tokens=0 everywhere + reclaim telemetry MUST FAIL!
    zero_rep = run_endurance_benchmark(
        EnduranceFixtureClient(fault="zero_apc_cache"),
        _smoke_plan(diagnostic_only=False, apc_mode="required"),
        fingerprint=_fp(version="cand"),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    assert zero_rep.passed is False
    assert zero_rep.endurance_gates.passed is False
    assert "apc_cache_reuse" in zero_rep.endurance_gates.failed_case_ids
    pe = zero_rep.series["tool_use"].pressure_evidence
    assert pe.semantic_recovery_verified is True
    assert pe.apc_cache_reuse_verified is False
    assert pe.post_reclaim_recovery_verified is False
    assert pe.post_reclaim_continuation_observed is False
    assert pe.original_tail_recovery_verified is False
    assert "apc_cache_reuse_unverified" in pe.unexercised_paths
    assert "post_reclaim_continuation_unexercised" in pe.unexercised_paths
    assert endurance_report_to_receipt(zero_rep).gates.passed is False

    # APC-01: apc_mode=required with unreported cached_tokens -> INCONCLUSIVE in comparison
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=42,
        fault="missing_apc_cache_telemetry",
    )
    cand_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=43,
        fault="missing_apc_cache_telemetry",
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )
    assert cand_ab.certification_eligible is False
    assert endurance_report_to_receipt(cand_ab).gates.passed is False
    v_apc01 = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert v_apc01.status == VerdictStatus.INCONCLUSIVE

    # APC-04: cold fork control hits warm cache -> fork_vs_cold_parity gate FAILS
    contam_rep = run_endurance_benchmark(
        EnduranceFixtureClient(fault="cold_control_contaminated"),
        _smoke_plan(diagnostic_only=False, apc_mode="required"),
        fingerprint=_fp(version="cand"),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    assert contam_rep.passed is False
    assert "fork_vs_cold_parity" in contam_rep.endurance_gates.failed_case_ids
    assert any(
        f.cold_ref_cache_contaminated for f in contam_rep.series["tool_use"].fork_parity
    )


def test_p1_1_gpu_budget_with_missing_telemetry_blocks_certification_and_returns_inconclusive(
    pass_canonical_gates,
):
    """max_gpu_memory_mb=1.0 with unavailable GPU telemetry MUST NEVER return ACCEPTED."""
    def _run_missing_gpu(
        *, cold_ms: float, warm_ms: float, version: str, seed: int
    ) -> EnduranceReportV1:
        plan = _smoke_plan(
            diagnostic_only=False,
            seed=seed,
            budgets=EnduranceBudgets(max_gpu_memory_mb=1.0),
        )
        rep = run_endurance_benchmark(
            EnduranceFixtureClient(cold_ttft_ms=cold_ms, warm_ttft_ms=warm_ms),
            plan,
            fingerprint=_fp(version=version),
            telemetry=ScriptedTelemetryAdapter(mode="missing"),
        )
        ser = rep.series["tool_use"]
        sim_wall = max(0.1, sum(t.wall_s for t in ser.traces if not t.is_cold_control))
        ser.wall_s = ser.measured_wall_s = round(sim_wall, 3)
        ser.successful_tasks_per_hour = round(
            3600.0 * ser.sample_counts.completed_tasks / sim_wall, 2
        )
        ser.slo_goodput_tasks_per_hour = round(
            ser.successful_tasks_per_hour * ser.slo_goodput_ratio, 2
        )
        ser.overall_task_completion_s = ser.overall_task_completion_s.model_copy(
            update={"p50": warm_ms / 1000.0, "p95": warm_ms / 1000.0, "p99": warm_ms / 1000.0}
        )
        return _reseal(rep)

    inc_ab = _run_missing_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=42)
    cand_ab = _run_missing_gpu(cold_ms=295.0, warm_ms=50.0, version="cand", seed=42)
    cand_ba = _run_missing_gpu(cold_ms=295.0, warm_ms=50.0, version="cand", seed=43)
    inc_ba = _run_missing_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=43)

    assert cand_ab.resource_budget_status == "telemetry_unavailable"
    assert cand_ab.certification_eligible is False
    assert endurance_report_to_receipt(cand_ab).gates.passed is False

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "GPU memory telemetry coverage is incomplete" in msg
        for msg in verdict.series_verdicts["tool_use"].insufficiency_issues
    )


def test_p1_2_deterministic_workload_no_run_id_in_prompts_and_exact_isolated_cold_control(
    pass_canonical_gates,
):
    """Different run_ids share prompt digests; isolated cold client keeps exact fork input."""
    c1 = EnduranceFixtureClient()
    c2 = EnduranceFixtureClient()
    cold_c = EnduranceFixtureClient()
    plan = _smoke_plan(seed=123, diagnostic_only=False)

    r1 = run_endurance_benchmark(
        c1,
        plan,
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
        run_id="run-alpha-1111",
    )
    r2 = run_endurance_benchmark(
        c2,
        plan,
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
        cold_control_client=cold_c,
        run_id="run-beta-9999",
    )

    assert r1.manifest.workload_id == r2.manifest.workload_id
    s1, s2 = r1.series["tool_use"], r2.series["tool_use"]
    assert s1.workload_prompts_sha256 == s2.workload_prompts_sha256
    assert s1.measured_wall_s > 0.0
    assert s1.total_execution_wall_s >= s1.measured_wall_s
    assert s2.cold_control_input_mode == "isolated_endpoint_exact_input"

    # Random run_id MUST NEVER appear in any prompt sent to the model.
    for msgs in c1.seen_messages:
        serialized = json.dumps(msgs)
        assert "run-alpha-1111" not in serialized
    for msgs in cold_c.seen_messages:
        # Isolated cold control sends byte-exact fork_messages without isolation prefix.
        assert "Isolated Cold Control Verification" not in str(msgs[0].get("content", ""))


def test_p2_2_deployment_realistic_5090_profiles_exist_and_respect_320k_kv_pool():
    expected = {
        "smoke",
        "endurance_64k_30m",
        "endurance_64k_60m",
        "agent_4x48k",
        "agent_4x64k",
        "agent_4x74k_pressure",
        "agent_shared_repo",
        "agent_cache_pollution",
    }
    assert expected.issubset(set(list_builtin_endurance_profiles()))

    p48 = builtin_endurance_profile("agent_4x48k").model_copy(
        update={"budgets": EnduranceBudgets(max_model_len=131072, kv_cache_capacity_tokens=320000)}
    )
    assert check_endurance_headroom(p48).passed is True

    p64 = builtin_endurance_profile("agent_4x64k").model_copy(
        update={"budgets": EnduranceBudgets(max_model_len=131072, kv_cache_capacity_tokens=320000)}
    )
    assert check_endurance_headroom(p64).passed is True


# =============================================================================
# 6. Round-2 Adversarial Regression Tests (P0-1, P0-2, P1-1, P1-2, P1-3)
# =============================================================================


def test_measurement_without_incumbent_evolith(pass_canonical_gates, tmp_path: Path):
    """Single measurement without incumbent -> INCONCLUSIVE in Evalith & Evolith."""
    meas_report = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=45.0,
        diagnostic_only=False,
        version="cand-v2",
    )
    assert meas_report.receipt_kind == "measurement"
    assert meas_report.certification_eligible is True
    receipt = endurance_report_to_receipt(meas_report)
    assert receipt.receipt_kind == "measurement"
    assert receipt.gates.passed is True

    # Evalith compare without incumbent MUST return INCONCLUSIVE
    assert evaluate_verdict(receipt).status == VerdictStatus.INCONCLUSIVE

    # Evolith adjudicate_evalith_receipt without incumbent MUST ALSO return INCONCLUSIVE!
    evolith_src = Path(__file__).resolve().parents[2] / "evolith" / "src"
    if evolith_src.is_dir():
        import importlib
        import sys

        if str(evolith_src) not in sys.path:
            sys.path.insert(0, str(evolith_src))
        evo_mod = importlib.import_module("evolith.core.evalith_receipt")
        if hasattr(evo_mod, "ApprovedIncumbent"):
            rec_path = tmp_path / "meas.receipt.v1.json"
            save_receipt(receipt, rec_path)
            loaded = evo_mod.load_evalith_receipt(rec_path, enforce_privacy=True)
            evo_verdict = evo_mod.adjudicate_evalith_receipt(loaded)
            assert evo_verdict.status == evo_mod.EvalithVerdictStatus.INCONCLUSIVE

    # Comparative certification receipt carries policy_sha256 & AB/BA provenance
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )
    pairs = [
        PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
        PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
    ]
    cert = certify_endurance_runs(
        pairs, policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5)
    )
    assert cert.receipt_kind == "certification"
    assert cert.certification_eligible is True
    assert cert.status == VerdictStatus.ACCEPTED
    assert len(cert.ab_ba_evidence) == 2
    assert len(cert.policy_sha256) == 64
    assert len(cert.certification_sha256) == 64


def test_endurance_max_cycles_before_duration(pass_canonical_gates):
    """P0-2: 1800s endurance stopping early at max_cycles=1 MUST fail completeness & block cert."""
    plan = _smoke_plan(
        diagnostic_only=False,
        endurance_duration_s=1800.0,
        endurance_min_cycles=1,
        endurance_max_cycles=1,
    )
    rep = run_endurance_benchmark(
        EnduranceFixtureClient(),
        plan,
        fingerprint=_fp(version="cand"),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    ser = rep.series["tool_use"]
    assert ser.duration_satisfied is False
    assert ser.partial_run is True
    assert ser.phases["phase6_endurance_loop"].completed is False
    assert len(ser.traces) > 0  # All measured data preserved!
    assert rep.passed is False
    assert rep.certification_eligible is False
    assert "run_completeness" in rep.endurance_gates.failed_case_ids
    assert endurance_report_to_receipt(rep).gates.passed is False


def test_missing_execution_timestamps(pass_canonical_gates):
    """P1-1: Missing (zero) execution timestamps MUST return INCONCLUSIVE."""
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )

    def _zero_ts(rep: EnduranceReportV1) -> EnduranceReportV1:
        return rep.model_copy(
            update={
                "manifest": rep.manifest.model_copy(
                    update={"started_epoch_s": 0.0, "finished_epoch_s": 0.0}
                )
            }
        )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=_zero_ts(cand_ab), incumbent=_zero_ts(inc_ab)),
            PairedEnduranceRun(order="BA", candidate=_zero_ts(cand_ba), incumbent=_zero_ts(inc_ba)),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "invalid_or_missing_execution_timestamps" in i
        for i in verdict.series_verdicts["tool_use"].compatibility_issues
    )


def test_overlapping_ab_ba_intervals(pass_canonical_gates):
    """P1-1: Overlapping AB/BA execution intervals MUST return INCONCLUSIVE."""
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )

    def _set_ts(rep: EnduranceReportV1, start: float, end: float) -> EnduranceReportV1:
        return rep.model_copy(
            update={
                "manifest": rep.manifest.model_copy(
                    update={"started_epoch_s": start, "finished_epoch_s": end}
                )
            }
        )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(
                order="AB",
                candidate=_set_ts(cand_ab, 1.0, 10.0),
                incumbent=_set_ts(inc_ab, 1.0, 10.0),
            ),
            PairedEnduranceRun(
                order="BA",
                candidate=_set_ts(cand_ba, 20.0, 30.0),
                incumbent=_set_ts(inc_ba, 25.0, 35.0),
            ),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    issues = verdict.series_verdicts["tool_use"].compatibility_issues
    assert any("ab_temporal_order_or_overlap_violation" in i for i in issues)
    assert any("ba_temporal_order_or_overlap_violation" in i for i in issues)


def test_missing_cold_reference_cache_evidence(pass_canonical_gates):
    """P1-2: Missing cached_tokens ONLY on cold control blocks cert and returns INCONCLUSIVE."""
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=42,
        fault="missing_cold_control_cache",
    )
    cand_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=43,
        fault="missing_cold_control_cache",
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )

    assert cand_ab.certification_eligible is False
    pe = cand_ab.series["tool_use"].pressure_evidence
    assert pe.cold_control_cache_telemetry_present is False
    assert any(f.cold_ref_cache_unreported for f in cand_ab.series["tool_use"].fork_parity)
    assert endurance_report_to_receipt(cand_ab).gates.passed is False

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE


def test_random_tool_call_ids_same_workload(pass_canonical_gates):
    """P1-3: Random model tool_call_ids still compare cleanly via canonical digest."""
    inc_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=80.0,
        version="inc",
        seed=42,
        fault="random_tool_call_ids",
    )
    cand_ab = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=42,
        fault="random_tool_call_ids",
    )
    cand_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=295.0,
        warm_ttft_ms=55.0,
        version="cand",
        seed=43,
        fault="random_tool_call_ids",
    )
    inc_ba = _make_run(
        pass_canonical_gates,
        cold_ttft_ms=300.0,
        warm_ttft_ms=80.0,
        version="inc",
        seed=43,
        fault="random_tool_call_ids",
    )

    # Raw digests differ because tool_call_ids are random UUIDs, yet canonical digests match!
    assert (
        inc_ab.series["tool_use"].raw_trace_sha256 != cand_ab.series["tool_use"].raw_trace_sha256
    )
    assert (
        inc_ab.series["tool_use"].canonical_trace_sha256
        == cand_ab.series["tool_use"].canonical_trace_sha256
    )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.ACCEPTED


def test_fixed_duration_different_cycle_counts(pass_canonical_gates, monkeypatch):
    """P1-3: Faster candidate completing more Phase 6 cycles under same duration plan compares."""

    def _run_fixed_dur(
        *, step_s: float, version: str, warm_ms: float, seed: int
    ) -> EnduranceReportV1:
        # Advance simulated perf_counter deterministically per call so identical duration=5.0s
        # lets the faster candidate finish more Phase 6 cycles than the slower incumbent.
        clock = {"t": 100.0}

        def _fake_perf_counter() -> float:
            clock["t"] += step_s
            return clock["t"]

        monkeypatch.setattr(endurance.time, "perf_counter", _fake_perf_counter)
        plan = _smoke_plan(
            diagnostic_only=False,
            seed=seed,
            endurance_duration_s=5.0,
            endurance_min_cycles=1,
            endurance_max_cycles=None,
        )
        rep = run_endurance_benchmark(
            EnduranceFixtureClient(cold_ttft_ms=300.0, warm_ttft_ms=warm_ms),
            plan,
            fingerprint=_fp(version=version),
            telemetry=ScriptedTelemetryAdapter(mode="pressure"),
        )
        ser = rep.series["tool_use"]
        ser.overall_task_completion_s = ser.overall_task_completion_s.model_copy(
            update={"p50": warm_ms / 1000.0, "p95": warm_ms / 1000.0, "p99": warm_ms / 1000.0}
        )
        return _reseal(rep)

    inc_ab = _run_fixed_dur(step_s=0.10, version="inc", warm_ms=80.0, seed=42)
    cand_ab = _run_fixed_dur(step_s=0.04, version="cand", warm_ms=55.0, seed=42)
    cand_ba = _run_fixed_dur(step_s=0.04, version="cand", warm_ms=55.0, seed=43)
    inc_ba = _run_fixed_dur(step_s=0.10, version="inc", warm_ms=80.0, seed=43)

    assert cand_ab.series["tool_use"].cycles_completed > inc_ab.series["tool_use"].cycles_completed
    assert (
        inc_ab.series["tool_use"].canonical_trace_sha256
        == cand_ab.series["tool_use"].canonical_trace_sha256
    )

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.ACCEPTED


def test_kv_eviction_without_checkpoint_reclaim(pass_canonical_gates):
    """P1-2: Ordinary KV eviction MUST NOT claim checkpoint-reclaim recovery was exercised."""
    rep = run_endurance_benchmark(
        EnduranceFixtureClient(),
        _smoke_plan(diagnostic_only=False),
        fingerprint=_fp(version="cand"),
        telemetry=ScriptedTelemetryAdapter(mode="kv_eviction_only"),
    )
    pe = rep.series["tool_use"].pressure_evidence
    assert pe.kv_eviction_recovery_verified is True
    assert pe.checkpoint_reclaim_recovery_verified is False
    assert "checkpoint_reclaim_unexercised" in pe.unexercised_paths
    assert "checkpoint_reclaim_recovery_unexercised" in pe.unexercised_paths


def test_partial_gpu_telemetry_coverage(pass_canonical_gates):
    """P1-2: Partial GPU memory telemetry coverage across phases blocks cert -> INCONCLUSIVE."""

    def _run_gpu(
        *, cold_ms: float, warm_ms: float, version: str, seed: int, tel_mode: str
    ) -> EnduranceReportV1:
        plan = _smoke_plan(
            diagnostic_only=False, seed=seed, budgets=EnduranceBudgets(max_gpu_memory_mb=32000.0)
        )
        rep = run_endurance_benchmark(
            EnduranceFixtureClient(cold_ttft_ms=cold_ms, warm_ttft_ms=warm_ms),
            plan,
            fingerprint=_fp(version=version),
            telemetry=ScriptedTelemetryAdapter(mode=tel_mode),
        )
        ser = rep.series["tool_use"]
        sim_wall = max(0.1, sum(t.wall_s for t in ser.traces if not t.is_cold_control))
        ser.wall_s = ser.measured_wall_s = round(sim_wall, 3)
        ser.successful_tasks_per_hour = round(
            3600.0 * ser.sample_counts.completed_tasks / sim_wall, 2
        )
        ser.slo_goodput_tasks_per_hour = round(
            ser.successful_tasks_per_hour * ser.slo_goodput_ratio, 2
        )
        ser.overall_task_completion_s = ser.overall_task_completion_s.model_copy(
            update={"p50": warm_ms / 1000.0, "p95": warm_ms / 1000.0, "p99": warm_ms / 1000.0}
        )
        return _reseal(rep)

    inc_ab = _run_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=42, tel_mode="pressure")
    cand_ab = _run_gpu(cold_ms=295.0, warm_ms=55.0, version="cand", seed=42, tel_mode="partial_gpu")
    cand_ba = _run_gpu(cold_ms=295.0, warm_ms=55.0, version="cand", seed=43, tel_mode="partial_gpu")
    inc_ba = _run_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=43, tel_mode="pressure")

    assert cand_ab.resource_budget_status == "telemetry_unavailable"
    assert cand_ab.certification_eligible is False
    assert endurance_report_to_receipt(cand_ab).gates.passed is False

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "coverage is incomplete" in msg
        for msg in verdict.series_verdicts["tool_use"].insufficiency_issues
    )


# =============================================================================
# 7. Round-3 End-to-End Certification Chain Regression Tests
# =============================================================================


def test_empty_evidence_cannot_certify_and_verdict_must_match_evidence(pass_canonical_gates):
    """P0-2: Unbacked ACCEPTED certification receipts are structurally unrepresentable."""
    pol = EnduranceComparisonPolicy(min_warm_samples_per_run=5)
    empty_cert = certify_endurance_runs([], policy=pol)
    assert empty_cert.status == VerdictStatus.INCONCLUSIVE
    assert empty_cert.certification_eligible is False

    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )
    valid_verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=pol,
    )
    assert valid_verdict.status == VerdictStatus.ACCEPTED

    # Forging an ACCEPTED certification receipt with empty ab_ba_evidence MUST fail validation!
    with pytest.raises(ValueError, match="paired evidence"):
        EnduranceCertificationReceiptV1(
            status=VerdictStatus.ACCEPTED,
            certification_eligible=True,
            policy_sha256=compute_policy_sha256(pol),
            candidate_fingerprint=cand_ab.manifest.fingerprint,
            incumbent_fingerprint=inc_ab.manifest.fingerprint,
            ab_ba_evidence=[],
            verdict=valid_verdict,
        )

    # Mismatched status vs verdict.status MUST fail validation!
    with pytest.raises(ValueError, match="certification status"):
        EnduranceCertificationReceiptV1(
            status=VerdictStatus.REJECTED,
            certification_eligible=False,
            policy_sha256=compute_policy_sha256(pol),
            verdict=valid_verdict,
        )


def test_evolith_loads_endurance_certification_and_blocks_single_measurement_pair(
    pass_canonical_gates,
    tmp_path: Path,
):
    """P0-1: Evolith consumes certification receipts, blocks measurement pairs & wrong incumbent."""
    pol = EnduranceComparisonPolicy(min_warm_samples_per_run=5)
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc-v1", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand-v2", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand-v2", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc-v1", seed=43
    )
    pairs = [
        PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
        PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
    ]
    cert = certify_endurance_runs(pairs, policy=pol)
    assert cert.status == VerdictStatus.ACCEPTED

    # Recompute verification from archived reports
    ok_arch, errs_arch = verify_endurance_certification_receipt(
        cert, pairs=pairs, expected_incumbent_version="inc-v1"
    )
    assert ok_arch is True and errs_arch == []

    # Unapproved incumbent MUST fail verification
    ok_bad_inc, errs_bad_inc = verify_endurance_certification_receipt(
        cert, expected_incumbent_version="inc-v999"
    )
    assert ok_bad_inc is False
    assert any("unapproved incumbent" in e for e in errs_bad_inc)

    evolith_src = Path(__file__).resolve().parents[2] / "evolith" / "src"
    if evolith_src.is_dir():
        import importlib
        import sys

        if str(evolith_src) not in sys.path:
            sys.path.insert(0, str(evolith_src))
        evo_mod = importlib.import_module("evolith.core.evalith_receipt")
        if hasattr(evo_mod, "ApprovedIncumbent"):
            ApprovedIncumbent = evo_mod.ApprovedIncumbent
            EvalithVerdictStatus = evo_mod.EvalithVerdictStatus
            TrustedAdmissionPolicy = evo_mod.TrustedAdmissionPolicy
            adjudicate_endurance_certification = evo_mod.adjudicate_endurance_certification
            adjudicate_evalith_receipt = evo_mod.adjudicate_evalith_receipt
            load_endurance_certification_receipt = evo_mod.load_endurance_certification_receipt
            load_evalith_receipt = evo_mod.load_evalith_receipt

            # Single pair of measurement receipts MUST NOT promote directly in Evolith!
            inc_rec_p = tmp_path / "inc_meas.json"
            cand_rec_p = tmp_path / "cand_meas.json"
            save_receipt(endurance_report_to_receipt(inc_ab), inc_rec_p)
            save_receipt(endurance_report_to_receipt(cand_ab), cand_rec_p)
            v_meas_pair = adjudicate_evalith_receipt(
                load_evalith_receipt(cand_rec_p),
                incumbent=load_evalith_receipt(inc_rec_p),
            )
            assert v_meas_pair.status == EvalithVerdictStatus.INCONCLUSIVE

            # Full endurance certification receipt adjudicates ACCEPTED for approved incumbent
            cert_p = tmp_path / "cert.endurance.json"
            cert_p.write_text(cert.model_dump_json(indent=2) + "\n", encoding="utf-8")
            loaded_cert = load_endurance_certification_receipt(cert_p, enforce_privacy=True)
            v_ok = adjudicate_endurance_certification(
                loaded_cert,
                approved_incumbent=ApprovedIncumbent(engine="zstep", version="inc-v1"),
                admission_policy=TrustedAdmissionPolicy(approved_policy_sha256=cert.policy_sha256),
            )
            assert v_ok.status == EvalithVerdictStatus.ACCEPTED

            # Missing approved_incumbent MUST return INCONCLUSIVE (never ACCEPTED!)
            v_no_inc = adjudicate_endurance_certification(loaded_cert, approved_incumbent=None)
            assert v_no_inc.status == EvalithVerdictStatus.INCONCLUSIVE

            # Unapproved incumbent MUST be REJECTED by Evolith!
            v_unapproved = adjudicate_endurance_certification(
                loaded_cert,
                approved_incumbent=ApprovedIncumbent(engine="zstep", version="inc-other"),
            )
            assert v_unapproved.status == EvalithVerdictStatus.REJECTED


def test_incumbent_partial_gpu_telemetry_returns_inconclusive(pass_canonical_gates):
    """P1-1: Symmetrical GPU telemetry coverage blocks cert when incumbent misses telemetry."""

    def _run_gpu(
        *, cold_ms: float, warm_ms: float, version: str, seed: int, tel_mode: str
    ) -> EnduranceReportV1:
        plan = _smoke_plan(
            diagnostic_only=False, seed=seed, budgets=EnduranceBudgets(max_gpu_memory_mb=32000.0)
        )
        rep = run_endurance_benchmark(
            EnduranceFixtureClient(cold_ttft_ms=cold_ms, warm_ttft_ms=warm_ms),
            plan,
            fingerprint=_fp(version=version),
            telemetry=ScriptedTelemetryAdapter(mode=tel_mode),
        )
        ser = rep.series["tool_use"]
        sim_wall = max(0.1, sum(t.wall_s for t in ser.traces if not t.is_cold_control))
        ser.wall_s = ser.measured_wall_s = round(sim_wall, 3)
        ser.successful_tasks_per_hour = round(
            3600.0 * ser.sample_counts.completed_tasks / sim_wall, 2
        )
        ser.slo_goodput_tasks_per_hour = round(
            ser.successful_tasks_per_hour * ser.slo_goodput_ratio, 2
        )
        ser.overall_task_completion_s = ser.overall_task_completion_s.model_copy(
            update={"p50": warm_ms / 1000.0, "p95": warm_ms / 1000.0, "p99": warm_ms / 1000.0}
        )
        return _reseal(rep)

    # Candidate has FULL compliant GPU telemetry; Incumbent has PARTIAL GPU telemetry!
    inc_ab = _run_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=42, tel_mode="partial_gpu")
    cand_ab = _run_gpu(cold_ms=295.0, warm_ms=55.0, version="cand", seed=42, tel_mode="pressure")
    cand_ba = _run_gpu(cold_ms=295.0, warm_ms=55.0, version="cand", seed=43, tel_mode="pressure")
    inc_ba = _run_gpu(cold_ms=300.0, warm_ms=80.0, version="inc", seed=43, tel_mode="partial_gpu")

    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE


def test_interpair_execution_overlap_returns_inconclusive(pass_canonical_gates):
    """P1-2: Pair AB and Pair BA overlapping across pairs MUST return INCONCLUSIVE."""
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )

    def _ts(rep: EnduranceReportV1, start: float, end: float) -> EnduranceReportV1:
        return _reseal(
            rep.model_copy(
                update={
                    "manifest": rep.manifest.model_copy(
                        update={"started_epoch_s": start, "finished_epoch_s": end}
                    )
                }
            )
        )

    # Pair AB: A1=[1,2], B1=[3,4] (valid internally)
    # Pair BA: B2=[1.5,2.5], A2=[3.5,4.5] (valid internally, but overlaps Pair AB!)
    verdict = compare_endurance_runs(
        [
            PairedEnduranceRun(
                order="AB", candidate=_ts(cand_ab, 3.0, 4.0), incumbent=_ts(inc_ab, 1.0, 2.0)
            ),
            PairedEnduranceRun(
                order="BA", candidate=_ts(cand_ba, 1.5, 2.5), incumbent=_ts(inc_ba, 3.5, 4.5)
            ),
        ],
        policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5),
    )
    assert verdict.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "interpair_execution_overlap" in i
        for i in verdict.series_verdicts["tool_use"].compatibility_issues
    )


def test_sample_counts_change_content_digest(pass_canonical_gates):
    """P1-3: Mutating sample_counts.warm_requests MUST change content_sha256."""
    rep = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=60.0, version="cand", seed=42
    )
    orig_digest = compute_report_content_sha256(rep)
    assert rep.manifest.content_sha256 == orig_digest

    rep.series["tool_use"].sample_counts.warm_requests = 1
    new_digest = compute_report_content_sha256(rep)
    assert new_digest != orig_digest


def test_archive_reverification_rejects_run_id_swap_and_candidate_ineligibility(
    pass_canonical_gates,
):
    """P1-1 & P1-2: Swapped archived run_id fails verification; ineligible cand -> INCONCLUSIVE."""
    pol = EnduranceComparisonPolicy(min_warm_samples_per_run=5)
    inc_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=42
    )
    cand_ab = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=42
    )
    cand_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=295.0, warm_ttft_ms=55.0, version="cand", seed=43
    )
    inc_ba = _make_run(
        pass_canonical_gates, cold_ttft_ms=300.0, warm_ttft_ms=80.0, version="inc", seed=43
    )
    pairs = [
        PairedEnduranceRun(order="AB", candidate=cand_ab, incumbent=inc_ab),
        PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
    ]
    cert = certify_endurance_runs(pairs, policy=pol)
    assert cert.status == VerdictStatus.ACCEPTED

    # P1-1: Replace run_id on an archived report and re-seal integrity -> MUST FAIL verification!
    swapped_cand = _reseal(
        cand_ab.model_copy(
            update={"manifest": cand_ab.manifest.model_copy(update={"run_id": "swapped-run-id"})}
        )
    )
    ok_swapped, errs_swapped = verify_endurance_certification_receipt(
        cert,
        pairs=[
            PairedEnduranceRun(order="AB", candidate=swapped_cand, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
    )
    assert ok_swapped is False
    assert any("candidate_run_id mismatch" in e for e in errs_swapped)
    assert any("archived certification_sha256 mismatch" in e for e in errs_swapped)

    # P1-2: Candidate explicitly marked certification_eligible=False -> INCONCLUSIVE!
    inelig_cand = _reseal(
        cand_ab.model_copy(
            update={
                "certification_eligible": False,
                "certification_block_reasons": ["ineligible"],
            }
        )
    )
    v_inelig = compare_endurance_runs(
        [
            PairedEnduranceRun(order="AB", candidate=inelig_cand, incumbent=inc_ab),
            PairedEnduranceRun(order="BA", candidate=cand_ba, incumbent=inc_ba),
        ],
        policy=pol,
    )
    assert v_inelig.status == VerdictStatus.INCONCLUSIVE
    assert any(
        "candidate is not certification-eligible" in msg
        for msg in v_inelig.series_verdicts["tool_use"].insufficiency_issues
    )


def test_sglang_prometheus_usage_and_cold_system_isolation(pass_canonical_gates):
    """Real-HW finding: zstep Wave 36A victim metrics & *_usage gauges parse cleanly."""
    from evalith.telemetry import (
        _DEFAULT_PROM_CANDIDATES,
        TelemetrySnapshot,
        compute_phase_telemetry_delta,
        parse_prometheus_text,
    )

    prom = "\n".join(
        [
            "zstep:prefix_cache_evictions_total 4188",
            "zstep:apc_evicted_unhit_leaves_total 236",
            "zstep:apc_evicted_reused_leaves_total 3952",
            "zstep:apc_evicted_soft_pinned_total 0",
            'sglang:token_usage{tp_rank="0"} 0.12',
            'sglang:token_usage{tp_rank="1"} 0.18',
            'sglang:full_token_usage{tp_rank="0"} 0.10',
            'sglang:full_token_usage{tp_rank="1"} 0.15',
        ]
    )
    parsed = parse_prometheus_text(prom)
    assert parsed["zstep:prefix_cache_evictions_total"] == 4188.0
    assert parsed["zstep:apc_evicted_unhit_leaves_total"] == 236.0
    # P1-1: unhit_leaves is a separate proxy/leaf counter and MUST NOT map to active_tail_evictions.
    assert "zstep:apc_evicted_unhit_leaves_total" not in (
        _DEFAULT_PROM_CANDIDATES["active_tail_evictions_total"]
    )
    assert "zstep:apc_evicted_unhit_leaves_total" in (
        _DEFAULT_PROM_CANDIDATES["unhit_leaf_evictions_total"]
    )
    assert "zstep:apc_evicted_reused_leaves_total" in (
        _DEFAULT_PROM_CANDIDATES["reused_leaf_evictions_total"]
    )
    assert "zstep:apc_evicted_soft_pinned_total" in (
        _DEFAULT_PROM_CANDIDATES["soft_pinned_evictions_total"]
    )
    assert parsed["sglang:token_usage"] == pytest.approx(0.18)
    assert parsed["sglang:full_token_usage"] == pytest.approx(0.15)

    # P1-1 direct repro: ONLY unhit_leaf_evictions_total (0 -> 9) MUST NOT trigger active_tail!
    s0 = TelemetrySnapshot(
        phase="phase2_interleaved_long",
        elapsed_s=0.0,
        available=True,
        source="prometheus",
        unhit_leaf_evictions_total=0,
    )
    s1 = TelemetrySnapshot(
        phase="phase2_interleaved_long",
        elapsed_s=5.0,
        available=True,
        source="prometheus",
        unhit_leaf_evictions_total=9,
    )
    delta = compute_phase_telemetry_delta("phase2_interleaved_long", [s0, s1])
    assert delta.unhit_leaf_evictions is not None
    assert delta.unhit_leaf_evictions.status == "available"
    assert delta.unhit_leaf_evictions.delta == 9
    assert delta.active_tail_evictions.status == "unavailable"
    assert delta.eviction_attribution.active_tail_evictions_observed is False
    assert delta.eviction_attribution.status == "unavailable"
    assert "active_tail_evictions_total" not in delta.eviction_attribution.evidence_sources

    client = EnduranceFixtureClient()
    report = run_endurance_benchmark(
        client,
        _smoke_plan(),
        fingerprint=_fp(),
        telemetry=ScriptedTelemetryAdapter(mode="pressure"),
    )
    assert report.passed is True
    # Phase 1 sessions MUST have distinct system headers to prevent tool-schema page sharing.
    p1_sys = [
        msgs[0]["content"]
        for msgs in client.seen_messages
        if msgs
        and msgs[0].get("role") == "system"
        and "Cold Baseline Isolation" in msgs[0]["content"]
    ]
    assert len(set(p1_sys)) >= 2


@pytest.mark.parametrize("field", ["patch_sha256", "apc_eviction_policy"])
def test_replicates_cannot_change_artifact_or_policy(pass_canonical_gates, field):
    def run(side, seed):
        return _make_run(pass_canonical_gates, cold_ttft_ms=300, version=side,
                         warm_ttft_ms=60 if side == "cand" else 80, seed=seed)

    a, b = run("inc", 42), run("cand", 42)
    c, d = run("cand", 43), run("inc", 43)
    c.manifest.fingerprint.extra_flags[field] = "f" * 64 if field == "patch_sha256" else "2q"
    c.manifest.content_sha256 = compute_report_content_sha256(c)
    c.manifest.integrity_sha256 = compute_report_integrity_sha256(c)
    cert = certify_endurance_runs([
        PairedEnduranceRun(order="AB", candidate=b, incumbent=a),
        PairedEnduranceRun(order="BA", candidate=c, incumbent=d),
    ], policy=EnduranceComparisonPolicy(min_warm_samples_per_run=5))
    assert cert.status == VerdictStatus.INCONCLUSIVE
    assert any("changed artifact" in reason for reason in cert.verdict.reasons)


def test_wave36b_matrix_rejects_mixed_builds(tmp_path, pass_canonical_gates):
    import runpy

    matrix = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/wave36b.py"))
    for cell, (hardware, engine, policy) in matrix["CELLS"].items():
        report = _make_run(pass_canonical_gates, cold_ttft_ms=300, warm_ttft_ms=60,
                           diagnostic_only=True)
        report.plan = builtin_endurance_profile("agent_4x64k")
        report.plan.diagnostic_only = True
        report.series["tool_use"].workload_spec_sha256 = report.plan.workload_id()
        fp = report.manifest.fingerprint
        fp.hardware, fp.engine, fp.tp_size = hardware, engine, 8
        if policy:
            fp.extra_flags["apc_eviction_policy"] = policy
        report.manifest.content_sha256 = compute_report_content_sha256(report)
        report.manifest.integrity_sha256 = compute_report_integrity_sha256(report)
        (tmp_path / f"{cell}.json").write_text(report.model_dump_json())
    summary = matrix["summarize"](tmp_path)
    assert summary["diagnostic_only"] and len(summary["cells"]) == 6
    path = tmp_path / "6000d-2q.json"
    report = endurance.load_endurance_report(path)
    report.manifest.fingerprint.version = "different"
    report.manifest.content_sha256 = compute_report_content_sha256(report)
    report.manifest.integrity_sha256 = compute_report_integrity_sha256(report)
    path.write_text(report.model_dump_json())
    with pytest.raises(ValueError, match="build mismatch"):
        matrix["summarize"](tmp_path)
