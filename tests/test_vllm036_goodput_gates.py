"""Unit and mock-HTTP integration tests for vLLM-0.36 learnings in Evalith:
1. Request-level joint SLO Goodput + SSE chunk gap vs token ITL separation
2. Effective stream concurrency overlap telemetry & CONCURRENCY_OVERLAP_MISMATCH guard
3. render_fingerprint (rf1) probing & cross-run enforcement
4. Warmup/zero-runtime-JIT, engine idle/queue/spec telemetry & KV checksum + /health_generate gates
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalith.cli import app
from evalith.client import ChatCompletionResult, OpenAIEndpointClient, normalize_chunk_itl
from evalith.compare import (
    check_slo_contract_comparability,
    evaluate_verdict,
    load_receipt,
    render_markdown_report,
    save_receipt,
)
from evalith.gates import (
    check_health_generate_probe,
    check_kv_checksum_parity,
    check_zero_runtime_recompilations,
)
from evalith.runner import (
    CalibratedPromptBuilder,
    EffectiveConcurrencyStats,
    aggregate_goodput_summaries,
    aggregate_scenario_metrics,
    compute_effective_concurrency,
    compute_goodput_summary,
    probe_render_fingerprint,
    run_suite_scenarios,
    run_suite_with_gates,
)
from evalith.schema import (
    EngineFingerprint,
    GateCaseResult,
    GateCaseSpec,
    GateConfig,
    GateSuiteResult,
    GoodputSummary,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    ScenarioSpec,
    SloSpec,
    SuiteSpec,
    VerdictStatus,
)
from evalith.telemetry import (
    CompositeTelemetryAdapter,
    JsonTelemetryAdapter,
    PrometheusMetricsAdapter,
    TelemetrySnapshot,
    compute_phase_telemetry_delta,
    extract_render_fingerprint_from_prometheus,
)


def _mk_result(
    *,
    ok: bool = True,
    ttft_ms: float = 100.0,
    tpot_ms: float = 15.0,
    wall_s: float = 1.0,
    completion_tokens: int = 32,
    itl_ms: list[float] | None = None,
    sse_gap_ms: list[float] | None = None,
    sse_chunk_count: int | None = None,
    first_token_ts: float | None = None,
    last_token_ts: float | None = None,
    is_streaming: bool = True,
    usage_only_chunks: int = 0,
    missing_usage: bool = False,
    stream_aborted: bool = False,
) -> ChatCompletionResult:
    resolved_chunks = (
        sse_chunk_count
        if sse_chunk_count is not None
        else (len(sse_gap_ms) + 1 if sse_gap_ms is not None else 3)
    )
    return ChatCompletionResult(
        ok=ok,
        status_code=200 if ok else 500,
        prompt_tokens=128,
        cached_tokens=0,
        completion_tokens=completion_tokens if ok else 0,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        itl_ms=itl_ms if itl_ms is not None else [15.0, 15.0],
        sse_gap_ms=sse_gap_ms if sse_gap_ms is not None else [15.0, 15.0],
        sse_chunk_count=resolved_chunks,
        wall_s=wall_s,
        first_token_ts=first_token_ts,
        last_token_ts=last_token_ts,
        is_streaming=is_streaming,
        usage_only_chunks=usage_only_chunks,
        missing_usage=missing_usage,
        stream_aborted=stream_aborted,
    )


def _mk_scenario(
    sid: str = "s1",
    *,
    tps: float = 200.0,
    ttft: float = 500.0,
    tpot: float = 20.0,
    itl_p99: float = 35.0,
    num_requests: int = 8,
    completed_requests: int | None = None,
    wall_s: float | None = None,
    total_output_tokens: int | None = None,
    failed_requests: int | None = None,
    error_rate: float | None = None,
    completion_rate: float | None = None,
    sse_gap_p99: float | None = None,
    sse_gap_max: float | None = None,
    goodput: GoodputSummary | None = None,
    effective_slo: SloSpec | None = None,
    slo_override_applied: bool | None = None,
    eff_conc_mean: float | None = None,
    eff_conc_wall_mean: float | None = None,
    stream_active_ratio: float | None = None,
    eff_conc_max: int | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    concurrency: int | None = None,
    prefix_hit_ratio: float | None = None,
    scenario_name: str | None = None,
    weight: float | None = None,
) -> ScenarioMetrics:
    comp_req = completed_requests if completed_requests is not None else num_requests
    if wall_s is None:
        resolved_tot_out = total_output_tokens if total_output_tokens is not None else 2048
        resolved_wall_s = round(resolved_tot_out / tps, 4) if tps > 0.0 else 10.0
    else:
        resolved_wall_s = wall_s
        resolved_tot_out = (
            total_output_tokens
            if total_output_tokens is not None
            else (max(1, int(round(tps * wall_s))) if (wall_s > 0.0 and tps > 0.0) else 2048)
        )
    resolved_cr = (
        completion_rate
        if completion_rate is not None
        else (round(comp_req / num_requests, 4) if num_requests > 0 else 0.0)
    )
    return ScenarioMetrics(
        scenario_id=sid,
        title=f"Scenario {sid}",
        num_requests=num_requests,
        completed_requests=comp_req,
        failed_requests=failed_requests,
        avg_input_tokens=1024.0,
        avg_cached_tokens=0.0,
        total_output_tokens=resolved_tot_out,
        ttft_mean_ms=ttft,
        ttft_p50_ms=ttft,
        ttft_p90_ms=ttft,
        ttft_p99_ms=ttft,
        tpot_mean_ms=tpot,
        tpot_p90_ms=tpot,
        tpot_p99_ms=tpot,
        itl_p99_ms=itl_p99,
        output_tps=tps,
        wall_s=resolved_wall_s,
        e2el_mean_ms=ttft,
        e2el_p99_ms=ttft,
        completion_rate=resolved_cr,
        error_rate=error_rate,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        concurrency=concurrency,
        prefix_hit_ratio=prefix_hit_ratio,
        scenario_name=scenario_name,
        weight=weight,
        effective_slo=effective_slo,
        slo_override_applied=slo_override_applied,
        sse_gap_p99_ms=sse_gap_p99,
        sse_gap_max_ms=sse_gap_max,
        goodput=goodput,
        effective_concurrency_mean=eff_conc_mean,
        effective_concurrency_wall_mean=eff_conc_wall_mean,
        stream_active_ratio=stream_active_ratio,
        effective_concurrency_max=eff_conc_max,
    )


def _mk_receipt(
    version: str,
    scenarios: list[ScenarioMetrics],
    *,
    suite_id: str = "test_suite",
    suite_digest: str | None = None,
    protocol_version: str | None = None,
    render_fingerprint: str | None = None,
    goodput: GoodputSummary | None = None,
    gate_ok: bool = True,
    gate_cases: list[GateCaseResult] | None = None,
) -> ReceiptV1:
    cases = list(gate_cases) if gate_cases is not None else []
    failed_ids = [c.case_id for c in cases if not c.passed] if cases else ([] if gate_ok else ["g1"])
    return ReceiptV1(
        run_id=f"run-{version}",
        suite_id=suite_id,
        suite_digest=suite_digest,
        protocol_version=protocol_version,
        fingerprint=EngineFingerprint(
            engine="xengine",
            version=version,
            model="Qwen/Qwen3-32B",
            hardware="sm120",
            tp_size=2,
            render_fingerprint=render_fingerprint,
        ),
        gates=GateSuiteResult(passed=gate_ok and not failed_ids, cases=cases, failed_case_ids=failed_ids),
        scenarios=scenarios,
        goodput=goodput,
    )


# ---------------------------------------------------------------------------
# 1. Request-level joint SLO Goodput & SSE chunk gap vs token ITL
# ---------------------------------------------------------------------------


def test_joint_slo_goodput_calculation_and_violation_accounting() -> None:
    slo = SloSpec(ttft_ms=500.0, tpot_ms=25.0, e2el_ms=2000.0, sse_gap_p99_ms=80.0)
    results = [
        # Passes all 4 SLOs
        _mk_result(ttft_ms=300.0, tpot_ms=20.0, wall_s=1.5, sse_gap_ms=[20.0, 40.0, 60.0]),
        # Passes all 4 SLOs (exact boundary)
        _mk_result(ttft_ms=500.0, tpot_ms=25.0, wall_s=2.0, sse_gap_ms=[80.0, 80.0]),
        # Fails TTFT only
        _mk_result(ttft_ms=650.0, tpot_ms=20.0, wall_s=1.8, sse_gap_ms=[25.0, 30.0]),
        # Fails BOTH TPOT and E2EL
        _mk_result(ttft_ms=200.0, tpot_ms=30.0, wall_s=2.5, sse_gap_ms=[30.0, 35.0]),
        # Fails SSE gap p99 ONLY (token ITL is fine at 20ms, but SSE chunk buffered to 120ms)
        _mk_result(
            ttft_ms=200.0,
            tpot_ms=20.0,
            wall_s=1.5,
            itl_ms=[20.0, 20.0, 20.0],
            sse_gap_ms=[20.0, 120.0],
        ),
        # Failed HTTP request -> never passes SLO, does not fabricate latency violations
        _mk_result(ok=False, ttft_ms=9999.0, tpot_ms=999.0, wall_s=10.0),
    ]

    gp = compute_goodput_summary(results, wall_s=4.0, slo=slo)
    assert gp.total_requests == 6
    assert gp.slo_passing_requests == 2
    assert gp.goodput_qps == 0.5
    assert gp.slo_pass_rate == round(2 / 6, 4)
    assert gp.ttft_violations == 1
    assert gp.tpot_violations == 1
    assert gp.e2el_violations == 1
    assert gp.sse_gap_violations == 1
    assert gp.slo_spec == slo


def test_sse_chunk_gap_vs_token_itl_normalization_and_streaming() -> None:
    # 1. Pure unit test for normalize_chunk_itl
    # 1-token-per-chunk: itl == sse_gap
    assert normalize_chunk_itl([10.0, 20.0, 30.0], chunk_count=4, completion_tokens=4) == [
        10.0,
        20.0,
        30.0,
    ]
    # Multi-token chunking via usage (16 tokens in 4 chunks = 4 tok/chunk)
    assert normalize_chunk_itl([40.0, 40.0, 40.0], chunk_count=4, completion_tokens=16) == [
        10.0,
        10.0,
        10.0,
    ]
    # Explicit per-chunk token counts (2 tokens in 20ms, 4 tokens in 40ms)
    assert normalize_chunk_itl(
        [20.0, 40.0],
        chunk_count=3,
        completion_tokens=7,
        chunk_token_counts=[2, 4],
    ) == [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]

    # 2. Live mock-HTTP SSE test with multi-token chunks (4 chunks x 4 tokens = 16 tokens)
    class MultiTokenSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(4):
                if i > 0:
                    time.sleep(0.04)  # 40ms SSE frame gap for 4 tokens => ~10ms/token ITL
                chunk = {"choices": [{"delta": {"content": f"w{i}a w{i}b w{i}c w{i}d "}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            usage_chunk = {
                "choices": [],
                "usage": {"prompt_tokens": 32, "completion_tokens": 16},
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MultiTokenSSEHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-m")
        res = client.chat_completion("hello", max_tokens=16, stream=True)
        assert res.ok
        assert res.sse_chunk_count == 4
        assert res.completion_tokens == 16
        assert len(res.sse_gap_ms) == 3
        assert len(res.itl_ms) == 3
        assert res.first_token_ts is not None and res.last_token_ts is not None
        assert res.last_token_ts > res.first_token_ts
        # SSE frame gap is ~40ms while normalized token ITL is ~10ms (4x smaller)
        assert min(res.sse_gap_ms) >= 30.0
        assert max(res.itl_ms) < min(res.sse_gap_ms) / 3.0
        # Aggregate with SLO catching SSE gap (>25ms) even though TPOT (~8ms) is fast
        spec = ScenarioSpec(
            scenario_id="multi_tok",
            title="Multi-token SSE",
            input_tokens=32,
            output_tokens=16,
            slo=SloSpec(tpot_ms=25.0, sse_gap_p99_ms=25.0),
        )
        m = aggregate_scenario_metrics(spec, [res], wall_s=res.wall_s)
        assert m.sse_gap_p99_ms is not None and m.sse_gap_p99_ms >= 30.0
        assert m.itl_p99_ms < m.sse_gap_p99_ms / 3.0
        assert m.goodput is not None
        assert m.goodput.slo_passing_requests == 0
        assert m.goodput.sse_gap_violations == 1
        assert m.goodput.tpot_violations == 0
    finally:
        srv.shutdown()


def test_goodput_comparison_regression_and_legacy_receipt_compat() -> None:
    inc_gp = GoodputSummary(
        goodput_qps=2.0, slo_pass_rate=1.0, total_requests=10, slo_passing_requests=10
    )
    cand_gp_win = GoodputSummary(
        goodput_qps=2.4, slo_pass_rate=1.0, total_requests=10, slo_passing_requests=10
    )
    cand_gp_reg = GoodputSummary(
        goodput_qps=1.5,
        slo_pass_rate=0.80,
        total_requests=10,
        slo_passing_requests=8,
        ttft_violations=2,
    )

    inc = _mk_receipt(
        "v1", [_mk_scenario("s1", tps=200.0, num_requests=10, wall_s=5.0, goodput=inc_gp)]
    )
    cand_win = _mk_receipt(
        "v2",
        [_mk_scenario("s1", tps=220.0, num_requests=10, wall_s=round(10 / 2.4, 4), goodput=cand_gp_win)],
    )
    v_win = evaluate_verdict(cand_win, incumbent=inc)
    assert v_win.status == VerdictStatus.ACCEPTED
    assert v_win.weighted_goodput_gain_pct == 20.0
    assert v_win.deltas[0].vs_incumbent_goodput_qps_pct == 20.0

    # Candidate improved raw TPS (+10%) but regressed joint SLO Goodput (-25%) -> REJECTED!
    cand_reg = _mk_receipt(
        "v2-reg",
        [_mk_scenario("s1", tps=220.0, num_requests=10, wall_s=round(8 / 1.5, 4), goodput=cand_gp_reg)],
    )
    v_reg = evaluate_verdict(cand_reg, incumbent=inc)
    assert v_reg.status == VerdictStatus.REJECTED
    assert any("Goodput QPS regressed" in r for r in v_reg.reasons)

    # min_slo_pass_rate policy gate
    v_rate = evaluate_verdict(
        cand_reg, policy=RegressionPolicy(min_slo_pass_rate=0.90)
    )
    assert v_rate.status == VerdictStatus.REJECTED
    assert any("SLO pass rate" in r for r in v_rate.reasons)

    # Aggregate receipt-level goodput helper
    agg = aggregate_goodput_summaries(cand_win.scenarios)
    assert agg is not None and agg.slo_passing_requests == 10

    # Backward compatibility: legacy ReceiptV1 JSON lacking all new fields still loads cleanly
    legacy_payload = {
        "schema_version": "evalith.receipt.v1",
        "evalith_version": "0.4.0",
        "run_id": "legacy001",
        "suite_id": "legacy_suite",
        "fingerprint": {
            "engine": "zstep",
            "version": "v1.6.4",
            "model": "Qwen/Qwen4-35B-A3B",
            "hardware": "ppu-zw810e",
            "tp_size": 2,
        },
        "gates": {"passed": True, "cases": [], "failed_case_ids": []},
        "scenarios": [
            {
                "scenario_id": "s1",
                "title": "Legacy",
                "num_requests": 4,
                "completed_requests": 4,
                "avg_input_tokens": 1000.0,
                "avg_cached_tokens": 0.0,
                "total_output_tokens": 512,
                "ttft_mean_ms": 200.0,
                "ttft_p50_ms": 200.0,
                "ttft_p90_ms": 210.0,
                "ttft_p99_ms": 220.0,
                "tpot_mean_ms": 15.0,
                "tpot_p90_ms": 16.0,
                "tpot_p99_ms": 17.0,
                "itl_p99_ms": 18.0,
                "output_tps": 100.0,
                "wall_s": 5.12,
                "completion_rate": 1.0,
            }
        ],
    }
    legacy = ReceiptV1.model_validate(legacy_payload)
    assert legacy.render_fingerprint is None
    assert legacy.goodput is None
    assert legacy.scenarios[0].goodput is None
    assert legacy.scenarios[0].effective_concurrency_mean is None
    assert legacy.scenarios[0].sse_gap_p99_ms is None


# ---------------------------------------------------------------------------
# 2. Effective Stream Concurrency Overlap Telemetry
# ---------------------------------------------------------------------------


def test_effective_concurrency_sweep_line_and_zw810e_trap() -> None:
    assert compute_effective_concurrency([]) == EffectiveConcurrencyStats(None, None, None, None)

    # Finding #14 canonical fixture: [0,1], [0,1], [10,11]
    # weighted_area = 2*1 + 1*1 = 3, active_union = 2, wall_span = 11
    s_canon = compute_effective_concurrency([(0.0, 1.0), (0.0, 1.0), (10.0, 11.0)])
    assert s_canon.effective_concurrency_active_mean == pytest.approx(1.5)
    assert s_canon.effective_concurrency_wall_mean == pytest.approx(3.0 / 11.0)
    assert s_canon.stream_active_ratio == pytest.approx(2.0 / 11.0)
    assert s_canon.effective_concurrency_max == 2
    assert s_canon.active_mean == pytest.approx(1.5)
    assert s_canon.wall_mean == pytest.approx(3.0 / 11.0)
    assert s_canon.active_ratio == pytest.approx(2.0 / 11.0)
    assert s_canon.max_concurrency == 2

    # Full overlap: [0,4], [0,4], [0,4] -> active=3, wall=3, ratio=1, max=3
    s_full = compute_effective_concurrency([(0.0, 4.0), (0.0, 4.0), (0.0, 4.0)])
    assert s_full.active_mean == pytest.approx(3.0)
    assert s_full.wall_mean == pytest.approx(3.0)
    assert s_full.active_ratio == pytest.approx(1.0)
    assert s_full.effective_concurrency_max == 3

    # Fully overlapping 7 streams over [0, 10]
    s_seven = compute_effective_concurrency([(0.0, 10.0)] * 7)
    assert s_seven.active_mean == pytest.approx(7.0)
    assert s_seven.wall_mean == pytest.approx(7.0)
    assert s_seven.active_ratio == pytest.approx(1.0)
    assert s_seven.effective_concurrency_max == 7

    # Strictly serial with idle gaps -> active_mean=1.0, wall_mean=0.5, active_ratio=0.5
    s_ser = compute_effective_concurrency([(0.0, 2.0), (5.0, 7.0), (10.0, 12.0)])
    assert s_ser.active_mean == pytest.approx(1.0)
    assert s_ser.wall_mean == pytest.approx(0.5)
    assert s_ser.active_ratio == pytest.approx(0.5)
    assert s_ser.effective_concurrency_max == 1

    # Boundary-touching half-open intervals [0, 1) and [1, 2) must NOT double-count at t=1
    s_adj = compute_effective_concurrency([(0.0, 1.0), (1.0, 2.0)])
    assert s_adj.active_mean == pytest.approx(1.0)
    assert s_adj.wall_mean == pytest.approx(1.0)
    assert s_adj.active_ratio == pytest.approx(1.0)
    assert s_adj.effective_concurrency_max == 1

    # ZW810E #133 trap: same client concurrency c=8, staggered vs aligned decode overlap
    staggered = [(i * 0.7, i * 0.7 + 1.0) for i in range(8)]  # total=8.0s over 5.9s -> ~1.356
    aligned = [(i * 0.02, i * 0.02 + 1.0) for i in range(8)]  # total=8.0s over 1.14s -> ~7.018
    s_stag = compute_effective_concurrency(staggered)
    s_alig = compute_effective_concurrency(aligned)
    assert s_stag.active_mean is not None and 1.3 <= s_stag.active_mean <= 1.5
    assert s_stag.wall_mean is not None and 1.3 <= s_stag.wall_mean <= 1.5
    assert s_stag.effective_concurrency_max == 2
    assert s_alig.active_mean is not None and 6.8 <= s_alig.active_mean <= 7.2
    assert s_alig.wall_mean is not None and 6.8 <= s_alig.wall_mean <= 7.2
    assert s_alig.effective_concurrency_max == 8

    # Degenerate zero-length point intervals (1-token responses)
    s_pt1 = compute_effective_concurrency([(5.0, 5.0)])
    assert s_pt1.active_mean == pytest.approx(1.0)
    assert s_pt1.wall_mean == pytest.approx(0.0)
    assert s_pt1.active_ratio == pytest.approx(0.0)
    assert s_pt1.effective_concurrency_max == 1

    s_pt_disjoint = compute_effective_concurrency([(1.0, 1.0), (2.0, 2.0)])
    assert s_pt_disjoint.active_mean == pytest.approx(1.0)
    assert s_pt_disjoint.wall_mean == pytest.approx(0.0)
    assert s_pt_disjoint.active_ratio == pytest.approx(0.0)
    assert s_pt_disjoint.effective_concurrency_max == 1

    s_pt_same = compute_effective_concurrency([(1.0, 1.0), (1.0, 1.0)])
    assert s_pt_same.active_mean == pytest.approx(2.0)
    assert s_pt_same.wall_mean == pytest.approx(0.0)
    assert s_pt_same.active_ratio == pytest.approx(0.0)
    assert s_pt_same.effective_concurrency_max == 2

    # ScenarioMetrics populates both active_mean (+ backward-compat mean), wall_mean, active_ratio
    spec = ScenarioSpec(scenario_id="dual", title="Dual", input_tokens=64, output_tokens=8, concurrency=2)
    res_list = [
        _mk_result(first_token_ts=0.0, last_token_ts=1.0),
        _mk_result(first_token_ts=0.0, last_token_ts=1.0),
        _mk_result(first_token_ts=10.0, last_token_ts=11.0),
    ]
    m = aggregate_scenario_metrics(spec, res_list, wall_s=11.0)
    assert m.effective_concurrency_active_mean == pytest.approx(1.5)
    assert m.effective_concurrency_mean == pytest.approx(1.5)
    assert m.effective_concurrency_wall_mean == pytest.approx(3.0 / 11.0)
    assert m.stream_active_ratio == pytest.approx(2.0 / 11.0)
    assert m.effective_concurrency_max == 2


def test_compare_flags_concurrency_overlap_mismatch() -> None:
    inc = _mk_receipt(
        "inc",
        [_mk_scenario("c8", tps=200.0, tpot=15.0, eff_conc_mean=1.4, eff_conc_max=2)],
    )
    cand = _mk_receipt(
        "cand",
        [_mk_scenario("c8", tps=240.0, tpot=15.5, eff_conc_mean=7.0, eff_conc_max=8)],
    )

    # Default policy flags CONCURRENCY_OVERLAP_MISMATCH warning & anomaly without falsely rejecting
    v_warn = evaluate_verdict(cand, incumbent=inc)
    assert v_warn.status == VerdictStatus.ACCEPTED
    assert v_warn.deltas[0].concurrency_overlap_mismatch is True
    assert any("CONCURRENCY_OVERLAP_MISMATCH" in w for w in v_warn.warnings)
    assert any(
        a.code == "CONCURRENCY_OVERLAP_MISMATCH" and a.source == "comparison"
        for a in v_warn.telemetry_anomalies
    )
    md = render_markdown_report(cand, v_warn, incumbent=inc)
    assert "CONCURRENCY_OVERLAP_MISMATCH" in md
    assert "Goodput & Effective Concurrency Telemetry" in md

    # Strict policy rejects when effective concurrency diverges
    v_strict = evaluate_verdict(
        cand,
        incumbent=inc,
        policy=RegressionPolicy(reject_concurrency_overlap_mismatch=True),
    )
    assert v_strict.status == VerdictStatus.REJECTED
    assert any("CONCURRENCY_OVERLAP_MISMATCH" in r for r in v_strict.reasons)

    # Closely matched effective concurrency (6.5 vs 7.0 = 1.08x < 1.5x) does NOT flag
    inc_close = _mk_receipt(
        "inc-close",
        [_mk_scenario("c8", tps=200.0, tpot=15.0, eff_conc_mean=6.5, eff_conc_max=8)],
    )
    v_close = evaluate_verdict(cand, incumbent=inc_close)
    assert v_close.deltas[0].concurrency_overlap_mismatch is False
    assert not any("CONCURRENCY_OVERLAP_MISMATCH" in w for w in v_close.warnings)


def test_runner_records_live_effective_concurrency_overlap() -> None:
    class ParallelSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream", False):
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 1},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(4):
                if i > 0:
                    time.sleep(0.025)
                ev = {"choices": [{"delta": {"content": f"t{i} "}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
            usage_ev = {"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 4}}
            self.wfile.write(f"data: {json.dumps(usage_ev)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ParallelSSEHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-m")
        suite = SuiteSpec(
            suite_id="overlap_suite",
            slo=SloSpec(ttft_ms=5000.0, tpot_ms=200.0, e2el_ms=5000.0, sse_gap_p99_ms=200.0),
            scenarios=[
                ScenarioSpec(
                    scenario_id="c4",
                    title="Parallel C4",
                    input_tokens=64,
                    output_tokens=4,
                    concurrency=4,
                )
            ],
        )
        metrics, _ = run_suite_scenarios(
            client, suite, run_nonce="ov1", builder=CalibratedPromptBuilder(1.0)
        )
        assert len(metrics) == 1
        m = metrics[0]
        assert m.effective_concurrency_max is not None and m.effective_concurrency_max >= 2
        assert m.effective_concurrency_mean is not None and m.effective_concurrency_mean >= 1.5
        assert m.goodput is not None and m.goodput.slo_pass_rate == 1.0
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# 3. render_fingerprint (rf1) Capture & Cross-Run Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected_rf"),
    [
        ("health_json", "rf1:health-abc"),
        ("health_header", "rf1:hdr-xyz"),
        ("models_json", "rf1:models-qwen"),
        ("prom_xengine", "rf1:prom-xengine-01"),
        ("prom_vllm", "rf1:prom-vllm-02"),
        ("missing", None),
    ],
)
def test_probe_render_fingerprint_sources_and_missing_stays_none(
    mode: str, expected_rf: str | None
) -> None:
    class RFHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                if mode == "health_header":
                    self.send_header("X-Render-Fingerprint", "rf1:hdr-xyz")
                    self.end_headers()
                    self.wfile.write(b"ok")
                elif mode == "health_json":
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    body = json.dumps({"status": "ok", "render_fingerprint": "rf1:health-abc"})
                    self.wfile.write(body.encode())
                else:
                    self.end_headers()
                    self.wfile.write(b"ok")
                return
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if mode == "models_json":
                    payload = {
                        "object": "list",
                        "data": [
                            {"id": "other-model", "render_fingerprint": "rf1:other"},
                            {"id": "target-model", "render_fingerprint": "rf1:models-qwen"},
                        ],
                    }
                else:
                    payload = {"object": "list", "data": [{"id": "target-model"}]}
                self.wfile.write(json.dumps(payload).encode())
                return
            if self.path == "/metrics":
                self.send_response(200)
                self.end_headers()
                if mode == "prom_xengine":
                    self.wfile.write(
                        b'xengine:render_fingerprint_info{fingerprint="rf1:prom-xengine-01"} 1\n'
                    )
                elif mode == "prom_vllm":
                    self.wfile.write(
                        b'vllm:render_fingerprint_info{render_fingerprint="rf1:prom-vllm-02"} 1\n'
                    )
                else:
                    self.wfile.write(b"vllm:num_requests_running 0\n")
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RFHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "target-model")
        assert probe_render_fingerprint(client) == expected_rf
    finally:
        srv.shutdown()


def test_render_fingerprint_sync_and_cross_run_enforcement(tmp_path: Path) -> None:
    # ReceiptV1 syncs render_fingerprint from EngineFingerprint and vice-versa
    r_sync = _mk_receipt("v1", [_mk_scenario("s1")], render_fingerprint="rf1:aaa")
    assert r_sync.render_fingerprint == "rf1:aaa"
    assert r_sync.fingerprint.render_fingerprint == "rf1:aaa"

    with pytest.raises(ValueError, match="Conflicting render_fingerprint"):
        ReceiptV1(
            run_id="bad",
            suite_id="s",
            fingerprint=EngineFingerprint(
                engine="xengine", model="m", render_fingerprint="rf1:one"
            ),
            render_fingerprint="rf1:two",
            gates=GateSuiteResult(passed=True),
        )

    # Matching non-null render_fingerprint -> ACCEPTED
    inc = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0)], render_fingerprint="rf1:same")
    cand_same = _mk_receipt("v2", [_mk_scenario("s1", tps=220.0)], render_fingerprint="rf1:same")
    v_same = evaluate_verdict(cand_same, incumbent=inc)
    assert v_same.status == VerdictStatus.ACCEPTED
    assert v_same.render_fingerprint_mismatch is False

    # Both sides None (legacy-vs-legacy) -> readable and comparable by default
    inc_none = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0)], render_fingerprint=None)
    cand_none = _mk_receipt("v2", [_mk_scenario("s1", tps=220.0)], render_fingerprint=None)
    v_legacy_both = evaluate_verdict(cand_none, incumbent=inc_none)
    assert v_legacy_both.status == VerdictStatus.ACCEPTED
    assert v_legacy_both.render_fingerprint_mismatch is False

    # One-sided missing rf1 -> blocked by default with RENDER_FINGERPRINT_INCOMPLETE
    v_one_sided = evaluate_verdict(cand_same, incumbent=inc_none)
    assert v_one_sided.status == VerdictStatus.REJECTED
    assert any("RENDER_FINGERPRINT_INCOMPLETE" in r for r in v_one_sided.reasons)

    # Explicit allow_legacy_missing_rf1=True opt-out permits one-sided missing rf1 with warning
    v_opt_out = evaluate_verdict(
        cand_same,
        incumbent=inc_none,
        policy=RegressionPolicy(allow_legacy_missing_rf1=True),
    )
    assert v_opt_out.status == VerdictStatus.ACCEPTED
    assert any("RENDER_FINGERPRINT_INCOMPLETE" in w for w in v_opt_out.warnings)

    # Differing non-null render_fingerprint -> fail-stop REJECTED by default
    cand_diff = _mk_receipt("v2", [_mk_scenario("s1", tps=250.0)], render_fingerprint="rf1:other")
    v_diff = evaluate_verdict(cand_diff, incumbent=inc)
    assert v_diff.status == VerdictStatus.REJECTED
    assert v_diff.render_fingerprint_mismatch is True
    assert any("RENDER_FINGERPRINT_MISMATCH" in w for w in v_diff.warnings)
    assert any("RENDER_FINGERPRINT_MISMATCH" in r for r in v_diff.reasons)

    # Warning-only mode when fail_on_render_fingerprint_mismatch=False
    v_warn_only = evaluate_verdict(
        cand_diff,
        incumbent=inc,
        policy=RegressionPolicy(fail_on_render_fingerprint_mismatch=False),
    )
    assert v_warn_only.status == VerdictStatus.ACCEPTED
    assert v_warn_only.render_fingerprint_mismatch is True
    assert any("RENDER_FINGERPRINT_MISMATCH" in w for w in v_warn_only.warnings)

    # CLI compare respects default fail-stop and --allow-render-fingerprint-mismatch
    inc_p = tmp_path / "inc.json"
    cand_p = tmp_path / "cand.json"
    save_receipt(inc, inc_p)
    save_receipt(cand_diff, cand_p)
    assert load_receipt(cand_p).render_fingerprint == "rf1:other"

    cli = CliRunner()
    res_fail = cli.invoke(app, ["compare", str(cand_p), "--incumbent", str(inc_p)])
    assert res_fail.exit_code == 1
    assert "RENDER_FINGERPRINT_MISMATCH" in res_fail.output

    res_allow = cli.invoke(
        app,
        ["compare", str(cand_p), "--incumbent", str(inc_p), "--allow-render-fingerprint-mismatch"],
    )
    assert res_allow.exit_code == 0
    assert "RENDER_FINGERPRINT_MISMATCH" in res_allow.output


# ---------------------------------------------------------------------------
# 4. Warmup/Zero-Runtime-JIT, Engine Idle/Spec Telemetry & Deterministic Gates
# ---------------------------------------------------------------------------


def test_telemetry_parses_vllm036_metrics_and_preserves_none_when_missing() -> None:
    prom_text = "\n".join(
        [
            '# HELP xengine:render_fingerprint_info Render fingerprint',
            'xengine:render_fingerprint_info{render_fingerprint="rf1:xe99",model="qwen"} 1',
            "xengine:triton_recompilations_total 2",
            "xengine:engine_idle 0",
            "xengine:engine_busy_seconds_total 42.5",
            "xengine:engine_idle_seconds_total 7.25",
            "xengine:queued_prefill_tokens 4096",
            "xengine:decode_kv_tokens 131072",
            'xengine:spec_proposed_by_position_total{position="0"} 1000',
            'xengine:spec_proposed_by_position_total{position="1"} 1000',
            'xengine:spec_proposed_by_position_total{position="2"} 1000',
            'xengine:spec_accepted_by_position_total{position="0"} 860',
            'xengine:spec_accepted_by_position_total{position="1"} 640',
            'xengine:spec_accepted_by_position_total{position="2"} 410',
        ]
    )
    assert extract_render_fingerprint_from_prometheus(prom_text) == "rf1:xe99"

    state = {"body": prom_text}

    class MetricsHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            self.send_response(200)
            if self.path == "/metrics":
                self.end_headers()
                self.wfile.write(state["body"].encode("utf-8"))
            elif self.path == "/json":
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "render_fingerprint": "rf1:json-1",
                            "triton_recompilations": 0,
                            "engine_idle": 1.0,
                            "engine_busy_seconds_total": 12.0,
                            "engine_idle_seconds_total": 3.5,
                            "queued_prefill_tokens": 512,
                            "decode_kv_tokens": 8192,
                            "spec_proposed_by_position_total": {"0": 100, "1": 100},
                            "spec_accepted_by_position_total": {"0": 90, "1": 70},
                        }
                    ).encode("utf-8")
                )
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MetricsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        prom = PrometheusMetricsAdapter(f"{base}/metrics")
        s1 = prom.collect(phase="p1", elapsed_s=0.0)
        assert s1.available is True
        assert s1.render_fingerprint == "rf1:xe99"
        assert s1.triton_recompilations == 2
        assert s1.engine_idle == 0.0
        assert s1.engine_busy_seconds_total == 42.5
        assert s1.engine_idle_seconds_total == 7.25
        assert s1.queued_prefill_tokens == 4096
        assert s1.decode_kv_tokens == 131072
        assert s1.spec_proposed_by_position_total == {0: 1000, 1: 1000, 2: 1000}
        assert s1.spec_accepted_by_position_total == {0: 860, 1: 640, 2: 410}
        # Unrelated missing metrics strictly stay None (never 0)
        assert s1.kv_evictions_total is None

        # Second scrape to check PhaseTelemetryDelta
        state["body"] = "\n".join(
            [
                "xengine:triton_recompilations_total 2",
                "xengine:engine_busy_seconds_total 55.0",
                "xengine:engine_idle_seconds_total 9.75",
                "xengine:queued_prefill_tokens 8192",
                "xengine:decode_kv_tokens 163840",
            ]
        )
        s2 = prom.collect(phase="p1", elapsed_s=15.0)
        delta = compute_phase_telemetry_delta("p1", [s1, s2])
        assert delta.triton_recompilations is not None
        assert delta.triton_recompilations.status == "available"
        assert delta.triton_recompilations.delta == 0
        assert delta.engine_busy_seconds_delta == 12.5
        assert delta.engine_idle_seconds_delta == 2.5
        assert delta.peak_queued_prefill_tokens == 8192
        assert delta.peak_decode_kv_tokens == 163840

        # Empty Prometheus response keeps every field strictly None
        state["body"] = "# no matching metrics\nother_unrelated_metric 42\n"
        s_empty = prom.collect(phase="p1", elapsed_s=20.0)
        assert s_empty.available is False
        assert s_empty.triton_recompilations is None
        assert s_empty.engine_idle is None
        assert s_empty.engine_busy_seconds_total is None
        assert s_empty.engine_idle_seconds_total is None
        assert s_empty.queued_prefill_tokens is None
        assert s_empty.decode_kv_tokens is None
        assert s_empty.spec_proposed_by_position_total is None
        assert s_empty.spec_accepted_by_position_total is None
        assert s_empty.render_fingerprint is None

        # JSON & Composite adapters
        j_adapter = JsonTelemetryAdapter(f"{base}/json")
        sj = j_adapter.collect(phase="p2", elapsed_s=1.0)
        assert sj.available is True
        assert sj.render_fingerprint == "rf1:json-1"
        assert sj.triton_recompilations == 0
        assert sj.spec_accepted_by_position_total == {0: 90, 1: 70}

        comp = CompositeTelemetryAdapter([prom, j_adapter])
        sc = comp.collect(phase="p2", elapsed_s=2.0)
        assert sc.available is True
        assert sc.render_fingerprint == "rf1:json-1"
        assert sc.queued_prefill_tokens == 512
        assert sc.decode_kv_tokens == 8192
        assert sc.spec_proposed_by_position_total == {0: 100, 1: 100}
    finally:
        srv.shutdown()


def test_gate_zero_runtime_recompilations() -> None:
    before = TelemetrySnapshot(available=True, triton_recompilations=4)
    after_ok = TelemetrySnapshot(available=True, triton_recompilations=4)
    after_bad = TelemetrySnapshot(available=True, triton_recompilations=7)
    after_reset = TelemetrySnapshot(available=True, triton_recompilations=1)
    missing = TelemetrySnapshot(available=False)

    res_ok = check_zero_runtime_recompilations(before, after_ok)
    assert res_ok.passed is True
    assert "delta=0" in res_ok.sample_excerpt

    res_bad = check_zero_runtime_recompilations(before, after_bad)
    assert res_bad.passed is False
    assert "RUNTIME_JIT_RECOMPILATION" in res_bad.reason
    assert "+3" in res_bad.reason

    res_reset = check_zero_runtime_recompilations(before, after_reset)
    assert res_reset.passed is False
    assert "COUNTER_RESET" in res_reset.reason

    # Missing telemetry fails closed by default; soft-passes only when require_telemetry=False
    res_miss_strict = check_zero_runtime_recompilations(before, missing)
    assert res_miss_strict.passed is False
    assert "TELEMETRY_UNAVAILABLE" in res_miss_strict.reason

    res_miss_soft = check_zero_runtime_recompilations(
        before, missing, require_telemetry=False
    )
    assert res_miss_soft.passed is True
    assert "TELEMETRY_UNAVAILABLE" in res_miss_soft.reason


def test_gate_kv_checksum_parity() -> None:
    ref = {
        "layer0.k_cache": "sha256:aaaa1111",
        "layer0.v_cache": "sha256:bbbb2222",
        "layer1.mamba_ssm_state": "sha256:cccc3333",
        "layer1.gdn_conv_state": "sha256:dddd4444",
    }
    assert check_kv_checksum_parity(ref, dict(ref)).passed is True

    # Corrupted Mamba/GDN recurrent state checksum
    corrupted = dict(ref)
    corrupted["layer1.gdn_conv_state"] = "sha256:deadbeef"
    res_corrupt = check_kv_checksum_parity(ref, corrupted)
    assert res_corrupt.passed is False
    assert "KV_CHECKSUM_MISMATCH" in res_corrupt.reason
    assert "layer1.gdn_conv_state" in res_corrupt.reason

    # Missing key
    missing_k = {k: v for k, v in ref.items() if k != "layer1.mamba_ssm_state"}
    res_missing = check_kv_checksum_parity(ref, missing_k)
    assert res_missing.passed is False
    assert "missing restored key" in res_missing.reason

    # Extra key rejected by default, allowed when allow_extra_keys=True
    extra_k = {**ref, "layer2.extra": "sha256:9999"}
    assert check_kv_checksum_parity(ref, extra_k).passed is False
    assert check_kv_checksum_parity(ref, extra_k, allow_extra_keys=True).passed is True

    # Empty reference fails closed
    assert check_kv_checksum_parity({}, {}).passed is False


def test_gate_health_generate_probe() -> None:
    mode = {"behavior": "ok_json"}

    class HealthGenHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path != "/health_generate":
                self.send_response(404)
                self.end_headers()
                return
            b = mode["behavior"]
            if b == "ok_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": True, "status": "healthy"}).encode())
            elif b == "post_only":
                self.send_response(405)
                self.end_headers()
            elif b == "unhealthy_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": False, "status": "unhealthy"}).encode())
            elif b == "http_503":
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"engine wedged")

        def do_POST(self):
            if self.path == "/health_generate" and mode["behavior"] == "post_only":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), HealthGenHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        client = OpenAIEndpointClient(url, "mock-m")

        r1 = check_health_generate_probe(url)
        assert r1.passed is True

        # Also accepts OpenAIEndpointClient directly and handles 405 -> POST fallback
        mode["behavior"] = "post_only"
        r2 = check_health_generate_probe(client)
        assert r2.passed is True

        mode["behavior"] = "unhealthy_json"
        r3 = check_health_generate_probe(url)
        assert r3.passed is False
        assert "HEALTH_GENERATE_FAILED" in r3.reason

        mode["behavior"] = "http_503"
        r4 = check_health_generate_probe(url)
        assert r4.passed is False
        assert "HTTP 503" in r4.reason
    finally:
        srv.shutdown()

    # Unreachable endpoint fails cleanly without raising
    r_down = check_health_generate_probe("http://127.0.0.1:1", timeout_s=1.0)
    assert r_down.passed is False
    assert "HEALTH_GENERATE_FAILED" in r_down.reason


# ---------------------------------------------------------------------------
# 5. Issue #221 Regression Suites: Findings #02, #03, #05, #09, #11, #14
# ---------------------------------------------------------------------------


def test_finding_02_slo_contract_mismatch_blocks_auto_promotion() -> None:
    """Finding #02: candidate relaxing/dropping SLO or altering workload MUST NEVER auto-promote."""
    rf1 = "rf1:same-contract"
    inc_gp = GoodputSummary(
        goodput_qps=2.0,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=SloSpec(ttft_ms=50.0),
    )
    cand_gp_relaxed = GoodputSummary(
        goodput_qps=2.2,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=SloSpec(ttft_ms=5000.0),
    )
    inc = _mk_receipt(
        "v1",
        [_mk_scenario("s1", tps=200.0, wall_s=4.0, goodput=inc_gp, prompt_tokens=1024, output_tokens=256, concurrency=8, prefix_hit_ratio=0.0, scenario_name="Scenario s1")],
        render_fingerprint=rf1,
        goodput=inc_gp,
    )
    cand_relaxed = _mk_receipt(
        "v2",
        [_mk_scenario("s1", tps=220.0, wall_s=round(8 / 2.2, 4), goodput=cand_gp_relaxed, prompt_tokens=1024, output_tokens=256, concurrency=8, prefix_hit_ratio=0.0, scenario_name="Scenario s1")],
        render_fingerprint=rf1,
        goodput=cand_gp_relaxed,
    )

    v_relaxed = evaluate_verdict(
        cand_relaxed,
        incumbent=inc,
        policy=RegressionPolicy(min_slo_pass_rate=0.99),
    )
    assert v_relaxed.status == VerdictStatus.REJECTED
    assert any("SLO_CONTRACT_MISMATCH" in r for r in v_relaxed.reasons)
    assert any(a.code == "SLO_CONTRACT_MISMATCH" for a in v_relaxed.telemetry_anomalies)
    # Side-by-side display still renders cleanly in Markdown report
    md = render_markdown_report(cand_relaxed, v_relaxed, incumbent=inc)
    assert "SLO_CONTRACT_MISMATCH" in md
    assert "Scenario s1" in md

    # Dropping an SLO metric (ttft+tpot -> ttft only) also blocks
    inc_multi = GoodputSummary(
        goodput_qps=2.0,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=SloSpec(ttft_ms=50.0, tpot_ms=25.0),
    )
    cand_drop = GoodputSummary(
        goodput_qps=2.2,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=SloSpec(ttft_ms=50.0),
    )
    v_drop = evaluate_verdict(
        _mk_receipt("v2", [_mk_scenario("s1", tps=220.0, goodput=cand_drop)], render_fingerprint=rf1, goodput=cand_drop),
        incumbent=_mk_receipt("v1", [_mk_scenario("s1", tps=200.0, goodput=inc_multi)], render_fingerprint=rf1, goodput=inc_multi),
        policy=RegressionPolicy(min_slo_pass_rate=0.99),
    )
    assert v_drop.status == VerdictStatus.REJECTED
    assert any("SLO_CONTRACT_MISMATCH" in r for r in v_drop.reasons)

    # Workload geometry mismatch (prompt_tokens 1024 -> 512, concurrency 8 -> 4) blocks
    cand_gp_same = GoodputSummary(
        goodput_qps=2.2,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=SloSpec(ttft_ms=50.0),
    )
    cand_geom_diff = _mk_receipt(
        "v2",
        [_mk_scenario("s1", tps=220.0, goodput=cand_gp_same, prompt_tokens=512, output_tokens=256, concurrency=4, prefix_hit_ratio=0.5, scenario_name="Scenario s1")],
        render_fingerprint=rf1,
        goodput=cand_gp_same,
    )
    geom_issues = check_slo_contract_comparability(
        cand_geom_diff.scenarios[0], inc.scenarios[0], cand_geom_diff, inc
    )
    assert any("prompt_tokens" in issue for issue in geom_issues)
    assert any("concurrency" in issue for issue in geom_issues)
    assert any("prefix_hit_ratio" in issue for issue in geom_issues)
    v_geom = evaluate_verdict(
        cand_geom_diff, incumbent=inc, policy=RegressionPolicy(min_slo_pass_rate=0.99)
    )
    assert v_geom.status == VerdictStatus.REJECTED
    assert any("SLO_CONTRACT_MISMATCH" in r for r in v_geom.reasons)

    # Control test: identical 50ms TTFT SLO & workload geometry promotes normally!
    cand_ctrl = _mk_receipt(
        "v2",
        [_mk_scenario("s1", tps=220.0, wall_s=round(8 / 2.2, 4), goodput=cand_gp_same, prompt_tokens=1024, output_tokens=256, concurrency=8, prefix_hit_ratio=0.0, scenario_name="Scenario s1")],
        render_fingerprint=rf1,
        goodput=cand_gp_same,
    )
    assert check_slo_contract_comparability(cand_ctrl.scenarios[0], inc.scenarios[0], cand_ctrl, inc) == []
    v_ctrl = evaluate_verdict(
        cand_ctrl, incumbent=inc, policy=RegressionPolicy(min_slo_pass_rate=0.99)
    )
    assert v_ctrl.status == VerdictStatus.ACCEPTED
    assert not any("SLO_CONTRACT_MISMATCH" in r for r in v_ctrl.reasons)


def test_finding_03_missing_zero_contradictory_evidence_and_one_sided_rf1() -> None:
    """Finding #03: missing, partial, zero-sample, contradictory Goodput, and one-sided rf1."""
    rf1 = "rf1:evidence-check"
    slo = SloSpec(ttft_ms=50.0)
    valid_gp = GoodputSummary(
        goodput_qps=2.0,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=slo,
    )
    inc = _mk_receipt(
        "v1", [_mk_scenario("s1", tps=200.0, goodput=valid_gp)], render_fingerprint=rf1, goodput=valid_gp
    )

    # 1. Deleted candidate scenario & receipt Goodput under min_slo_pass_rate=0.99 -> REJECTED
    cand_deleted = _mk_receipt(
        "v2", [_mk_scenario("s1", tps=220.0, goodput=None)], render_fingerprint=rf1, goodput=None
    )
    v_del = evaluate_verdict(
        cand_deleted, incumbent=inc, policy=RegressionPolicy(min_slo_pass_rate=0.99)
    )
    assert v_del.status == VerdictStatus.REJECTED
    assert any("MISSING_GOODPUT_EVIDENCE" in r for r in v_del.reasons)

    # Also blocked under explicit max_goodput_regression_pct or strict_evidence even when BOTH missing
    inc_no_gp = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0, goodput=None)], render_fingerprint=rf1)
    v_explicit_gp = evaluate_verdict(
        cand_deleted, incumbent=inc_no_gp, policy=RegressionPolicy(max_goodput_regression_pct=3.0)
    )
    assert v_explicit_gp.status == VerdictStatus.REJECTED
    assert any("MISSING_GOODPUT_EVIDENCE" in r for r in v_explicit_gp.reasons)

    v_strict_ev = evaluate_verdict(
        cand_deleted, incumbent=inc_no_gp, policy=RegressionPolicy(strict_evidence=True)
    )
    assert v_strict_ev.status == VerdictStatus.REJECTED
    assert any("MISSING_GOODPUT_EVIDENCE" in r for r in v_strict_ev.reasons)

    # 2. Partial scenario missing Goodput MUST NOT be masked by receipt-level summary!
    inc_two = _mk_receipt(
        "v1",
        [
            _mk_scenario("s1", tps=200.0, goodput=valid_gp),
            _mk_scenario("s2", tps=200.0, goodput=valid_gp),
        ],
        render_fingerprint=rf1,
        goodput=valid_gp,
    )
    cand_masked = _mk_receipt(
        "v2",
        [
            _mk_scenario("s1", tps=220.0, goodput=valid_gp),
            _mk_scenario("s2", tps=220.0, goodput=None),
        ],
        render_fingerprint=rf1,
        goodput=valid_gp,
    )
    v_masked = evaluate_verdict(
        cand_masked, incumbent=inc_two, policy=RegressionPolicy(min_slo_pass_rate=0.99)
    )
    assert v_masked.status == VerdictStatus.REJECTED
    assert any("MISSING_GOODPUT_EVIDENCE" in r and "s2" in r for r in v_masked.reasons)

    # 3. Zero-sample Goodput (total_requests == 0) -> REJECTED with INSUFFICIENT_GOODPUT_SAMPLES
    zero_gp = GoodputSummary(
        goodput_qps=0.0,
        slo_pass_rate=0.0,
        total_requests=0,
        slo_passing_requests=0,
        slo_spec=slo,
    )
    cand_zero = _mk_receipt(
        "v2", [_mk_scenario("s1", tps=220.0, goodput=zero_gp)], render_fingerprint=rf1, goodput=zero_gp
    )
    v_zero = evaluate_verdict(cand_zero, incumbent=inc)
    assert v_zero.status == VerdictStatus.REJECTED
    assert any("INSUFFICIENT_GOODPUT_SAMPLES" in r for r in v_zero.reasons)

    # 4. Contradictory Goodput counts rejected at construction AND defensively inside compare.py
    with pytest.raises(ValueError, match="CONTRADICTORY_GOODPUT_COUNTS"):
        GoodputSummary(goodput_qps=2.0, slo_pass_rate=1.0, total_requests=8, slo_passing_requests=9)
    with pytest.raises(ValueError, match="CONTRADICTORY_GOODPUT_COUNTS"):
        GoodputSummary(
            goodput_qps=2.0, slo_pass_rate=0.5, total_requests=8, slo_passing_requests=4, ttft_violations=9
        )
    with pytest.raises(ValueError, match="CONTRADICTORY_GOODPUT_COUNTS"):
        GoodputSummary(
            goodput_qps=2.0, slo_pass_rate=0.9, total_requests=10, slo_passing_requests=5, ttft_violations=5
        )
    with pytest.raises(ValueError, match="CONTRADICTORY_GOODPUT_COUNTS"):
        GoodputSummary(
            goodput_qps=2.0, slo_pass_rate=0.8, total_requests=10, slo_passing_requests=8, ttft_violations=5
        )

    # Bypass Pydantic construction with model_construct to verify compare.py defensive check
    bad_gp = GoodputSummary.model_construct(
        goodput_qps=2.2,
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=10,
        ttft_violations=0,
        tpot_violations=0,
        e2el_violations=0,
        sse_gap_violations=0,
        slo_spec=slo,
    )
    bad_sc = _mk_scenario("s1", tps=220.0).model_copy(update={"goodput": bad_gp})
    cand_bad_counts = _mk_receipt("v2", [], render_fingerprint=rf1).model_copy(
        update={"scenarios": [bad_sc], "goodput": bad_gp}
    )
    v_contra = evaluate_verdict(cand_bad_counts, incumbent=inc)
    assert v_contra.status == VerdictStatus.REJECTED
    assert any("CONTRADICTORY_GOODPUT_COUNTS" in r for r in v_contra.reasons)

    # 5. One-sided missing rf1 (both directions) & require_render_fingerprint
    inc_no_rf = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0)], render_fingerprint=None)
    cand_with_rf = _mk_receipt("v2", [_mk_scenario("s1", tps=220.0)], render_fingerprint=rf1)
    v_miss_inc_rf = evaluate_verdict(cand_with_rf, incumbent=inc_no_rf)
    assert v_miss_inc_rf.status == VerdictStatus.REJECTED
    assert any("RENDER_FINGERPRINT_INCOMPLETE" in r for r in v_miss_inc_rf.reasons)

    cand_no_rf = _mk_receipt("v2", [_mk_scenario("s1", tps=220.0)], render_fingerprint=None)
    inc_with_rf = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0)], render_fingerprint=rf1)
    v_miss_cand_rf = evaluate_verdict(cand_no_rf, incumbent=inc_with_rf)
    assert v_miss_cand_rf.status == VerdictStatus.REJECTED
    assert any("RENDER_FINGERPRINT_INCOMPLETE" in r for r in v_miss_cand_rf.reasons)

    # Both None: allowed by default (legacy), blocked under require_render_fingerprint=True
    assert evaluate_verdict(cand_no_rf, incumbent=inc_no_rf).status == VerdictStatus.ACCEPTED
    v_req_rf = evaluate_verdict(
        cand_no_rf,
        incumbent=inc_no_rf,
        policy=RegressionPolicy(require_render_fingerprint=True),
    )
    assert v_req_rf.status == VerdictStatus.REJECTED
    assert any("RENDER_FINGERPRINT_INCOMPLETE" in r for r in v_req_rf.reasons)


def test_finding_05_real_xengine_rf1_format_untouched(tmp_path: Path) -> None:
    """Finding #05: XEngine exact real rf1 string parsed untouched across all 3 endpoints."""
    exact_rf1 = (
        "rf1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ":xengine-rs/1.7.7;renderer=qwen4;tokenizer=tokenizers/0.21"
    )
    mode = {"source": "health_header"}

    class XEngineRFHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            src = mode["source"]
            if self.path == "/health":
                self.send_response(200)
                if src == "health_header":
                    self.send_header("x-xengine-render-fingerprint", exact_rf1)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                model_obj = {"id": "qwen4-35b"}
                if src == "models_json":
                    model_obj["render_fingerprint"] = exact_rf1
                self.wfile.write(json.dumps({"object": "list", "data": [model_obj]}).encode())
                return
            if self.path == "/metrics":
                self.send_response(200)
                self.end_headers()
                if src == "prometheus":
                    line = f'xengine:render_fingerprint_info{{fingerprint="{exact_rf1}"}} 1\n'
                    self.wfile.write(line.encode("utf-8"))
                else:
                    self.wfile.write(b"xengine:num_requests_running 0\n")
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), XEngineRFHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "qwen4-35b")
        for src in ("health_header", "models_json", "prometheus"):
            mode["source"] = src
            assert probe_render_fingerprint(client) == exact_rf1

        prom_line = f'xengine:render_fingerprint_info{{fingerprint="{exact_rf1}"}} 1\n'
        assert extract_render_fingerprint_from_prometheus(prom_line) == exact_rf1

        # Round-trip through save_receipt (privacy scrubber) and load_receipt untouched
        rec = _mk_receipt("v1.7.7", [_mk_scenario("s1")], render_fingerprint=exact_rf1)
        out_p = tmp_path / "rf1_receipt.json"
        save_receipt(rec, out_p)
        loaded = load_receipt(out_p)
        assert loaded.render_fingerprint == exact_rf1
        assert loaded.fingerprint.render_fingerprint == exact_rf1
    finally:
        srv.shutdown()


def test_finding_09_wired_gates_end_to_end_cli_runner_receipt_verdict(tmp_path: Path) -> None:
    """Finding #09: zero_runtime_recompilations, kv_checksum_parity, and /health_generate wired E2E."""
    exact_rf1 = (
        "rf1:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
        ":xengine-rs/1.7.7;renderer=qwen4;tokenizer=tokenizers/0.21"
    )
    ref_checksums = {
        "layer0.k_cache": "sha256:1111aaaa",
        "layer0.v_cache": "sha256:2222bbbb",
        "layer1.gdn_conv_state": "sha256:3333cccc",
    }
    ref_file = tmp_path / "kv_ref.json"
    ref_file.write_text(json.dumps(ref_checksums), encoding="utf-8")

    suite_file = tmp_path / "mini_suite.json"
    suite_spec = SuiteSpec(
        suite_id="wired_gates_suite",
        gates=[
            GateCaseSpec(
                case_id="greedy_math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
                max_tokens=32,
            )
        ],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Wired S1",
                input_tokens=32,
                output_tokens=4,
                concurrency=1,
            )
        ],
    )
    suite_file.write_text(suite_spec.model_dump_json(), encoding="utf-8")

    state: dict[str, object] = {
        "health_gen_mode": "ok",
        "metrics_mode": "stable",
        "metrics_calls": 0,
        "kv_checksums": dict(ref_checksums),
    }

    class WiredGateServer(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("x-xengine-render-fingerprint", exact_rf1)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/health_generate":
                hmode = state["health_gen_mode"]
                if hmode == "ok":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"ok": True, "status": "healthy"}).encode())
                elif hmode == "404":
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"not found")
                elif hmode == "503":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"generation wedged")
                return
            if self.path == "/metrics":
                mmode = state["metrics_mode"]
                state["metrics_calls"] = int(state["metrics_calls"]) + 1
                call_n = int(state["metrics_calls"])
                self.send_response(200)
                self.end_headers()
                if mmode == "stable":
                    self.wfile.write(b"xengine:triton_recompilations_total 3\n")
                elif mmode == "recompile":
                    val = 3 if call_n == 1 else 6
                    self.wfile.write(f"xengine:triton_recompilations_total {val}\n".encode())
                elif mmode == "reset":
                    val = 5 if call_n == 1 else 1
                    self.wfile.write(f"xengine:triton_recompilations_total {val}\n".encode())
                elif mmode == "missing":
                    self.wfile.write(b"xengine:unrelated_metric 1\n")
                return
            if self.path == "/v1/kv_checksums":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"checksums": state["kv_checksums"]}).encode())
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream", False):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                body = {
                    "choices": [{"message": {"content": "1591"}}],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 4},
                }
                self.wfile.write(json.dumps(body).encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(4):
                if i > 0:
                    time.sleep(0.01)
                self.wfile.write(
                    f"data: {json.dumps({'choices': [{'delta': {'content': f't{i} '}}]})}\n\n".encode()
                )
                self.wfile.flush()
            self.wfile.write(
                f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 32, 'completion_tokens': 4}})}\n\n".encode()
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), WiredGateServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cli = CliRunner()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        # 1. All 3 wired gates PASS through formal CLI -> ReceiptV1 -> evaluate_verdict
        r_ok_path = tmp_path / "rec_ok.json"
        res_ok = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--engine", "xengine",
                "--version", "1.7.7",
                "--require-zero-recompilations",
                "--health-generate-probe",
                "--kv-checksum-ref", str(ref_file),
                "--metrics-url", f"{base}/metrics",
                "--save-receipt", str(r_ok_path),
            ],
        )
        assert res_ok.exit_code == 0, res_ok.output
        rec_ok = load_receipt(r_ok_path)
        assert rec_ok.render_fingerprint == exact_rf1
        assert rec_ok.gates.passed is True
        gate_ids = {c.case_id for c in rec_ok.gates.cases}
        assert {"greedy_math", "health_generate_probe", "zero_runtime_recompilations", "kv_checksum_parity"} <= gate_ids
        assert evaluate_verdict(rec_ok).status == VerdictStatus.ACCEPTED

        # 2. Failing zero_runtime_recompilations (counter increases 3 -> 6) -> REJECTED
        state["metrics_mode"] = "recompile"
        state["metrics_calls"] = 0
        r_rec_path = tmp_path / "rec_recompile.json"
        res_rec = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--require-zero-recompilations",
                "--save-receipt", str(r_rec_path),
            ],
        )
        assert res_rec.exit_code == 1
        rec_recompile = load_receipt(r_rec_path)
        assert rec_recompile.gates.passed is False
        assert "zero_runtime_recompilations" in rec_recompile.gates.failed_case_ids
        v_rec = evaluate_verdict(rec_recompile)
        assert v_rec.status == VerdictStatus.REJECTED
        assert any("RUNTIME_JIT_RECOMPILATION" in r for r in v_rec.reasons)

        # 2b. Counter reset & missing telemetry both fail-stop in runner -> ReceiptV1 -> Verdict
        client = OpenAIEndpointClient(base, "qwen4")
        fp = EngineFingerprint(engine="xengine", version="1.7.7", model="qwen4")
        for bad_mode, expected_code in (("reset", "COUNTER_RESET"), ("missing", "TELEMETRY_UNAVAILABLE")):
            state["metrics_mode"] = bad_mode
            state["metrics_calls"] = 0
            rec_m, aborted = run_suite_with_gates(
                client,
                suite_spec,
                fp,
                run_id=f"r-{bad_mode}",
                gate_config=GateConfig(require_zero_recompilations=True),
                builder=CalibratedPromptBuilder(1.0),
            )
            assert aborted is False
            assert rec_m.gates.passed is False
            v_m = evaluate_verdict(rec_m)
            assert v_m.status == VerdictStatus.REJECTED
            assert any(expected_code in r for r in v_m.reasons)

        # 3. Failing kv_checksum_parity (GDN state corruption) -> REJECTED
        state["metrics_mode"] = "stable"
        state["metrics_calls"] = 0
        state["kv_checksums"] = {**ref_checksums, "layer1.gdn_conv_state": "sha256:corrupted"}
        r_kv_path = tmp_path / "rec_kv_bad.json"
        res_kv = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--kv-checksum-ref", str(ref_file),
                "--save-receipt", str(r_kv_path),
            ],
        )
        assert res_kv.exit_code == 1
        rec_kv = load_receipt(r_kv_path)
        assert rec_kv.gates.passed is False
        assert "kv_checksum_parity" in rec_kv.gates.failed_case_ids
        v_kv = evaluate_verdict(rec_kv)
        assert v_kv.status == VerdictStatus.REJECTED
        assert any("KV_CHECKSUM_MISMATCH" in r for r in v_kv.reasons)

        # 4. Failing /health_generate (HTTP 503) -> abort & REJECTED
        state["kv_checksums"] = dict(ref_checksums)
        state["health_gen_mode"] = "503"
        r_h503_path = tmp_path / "rec_h503.json"
        res_h503 = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--health-generate-probe",
                "--allow-unsupported-health-generate",
                "--save-receipt", str(r_h503_path),
            ],
        )
        assert res_h503.exit_code == 1
        rec_h503 = load_receipt(r_h503_path)
        assert rec_h503.gates.passed is False
        v_h503 = evaluate_verdict(rec_h503)
        assert v_h503.status == VerdictStatus.REJECTED
        assert any("HEALTH_GENERATE_FAILED" in r for r in v_h503.reasons)

        # 5. Legacy engine HTTP 404 on /health_generate: fails when required, tolerated with flag
        state["health_gen_mode"] = "404"
        r_h404_req = tmp_path / "rec_h404_req.json"
        res_h404_req = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--health-generate-probe",
                "--save-receipt", str(r_h404_req),
            ],
        )
        assert res_h404_req.exit_code == 1
        assert evaluate_verdict(load_receipt(r_h404_req)).status == VerdictStatus.REJECTED

        r_h404_tol = tmp_path / "rec_h404_tol.json"
        res_h404_tol = cli.invoke(
            app,
            [
                "run",
                "--endpoint", base,
                "--model", "qwen4",
                "--suite", str(suite_file),
                "--health-generate-probe",
                "--allow-unsupported-health-generate",
                "--save-receipt", str(r_h404_tol),
            ],
        )
        assert res_h404_tol.exit_code == 0, res_h404_tol.output
        rec_h404_tol = load_receipt(r_h404_tol)
        assert rec_h404_tol.gates.passed is True
        probe_case = next(c for c in rec_h404_tol.gates.cases if c.case_id == "health_generate_probe")
        assert probe_case.passed is True
        assert "HEALTH_GENERATE_UNSUPPORTED" in probe_case.reason
        assert evaluate_verdict(rec_h404_tol).status == VerdictStatus.ACCEPTED
    finally:
        srv.shutdown()


def test_finding_11_nebula_golden_timestamped_stream_fixture() -> None:
    """Finding #11: golden timestamped stream test matching Nebula gateway metrics.rs fixture.

    Mirrors Nebula ``GoodputSloConfig { max_ttft_secs: 1.0, max_tpot_secs: 0.05,
    max_sse_gap_secs: 0.25 }`` and 100 gaps (98x 20ms + 2x 800ms => p99=800ms, max=800ms),
    plus single-token, multi-token chunk, non-streaming, failed, and streaming SLO checks.
    """
    nebula_slo = SloSpec(
        ttft_ms=1000.0,
        tpot_ms=50.0,
        sse_gap_p99_ms=250.0,
        sse_gap_max_ms=250.0,
    )

    # 1. Exact Nebula 100-gap fixture: 98 fast (20ms) + 2 stalls (800ms) -> p99=800ms, max=800ms
    stalled_gaps = [20.0] * 98 + [800.0, 800.0]
    r_met = _mk_result(
        ok=True, ttft_ms=200.0, tpot_ms=20.0, wall_s=2.6, completion_tokens=120,
        sse_gap_ms=[20.0, 50.0], itl_ms=[20.0, 50.0],
    )
    r_miss_ttft = _mk_result(
        ok=True, ttft_ms=1500.0, tpot_ms=20.0, wall_s=3.1, completion_tokens=80,
        sse_gap_ms=[20.0, 50.0], itl_ms=[20.0, 50.0],
    )
    r_miss_tpot = _mk_result(
        ok=True, ttft_ms=200.0, tpot_ms=80.0, wall_s=6.6, completion_tokens=80,
        sse_gap_ms=[20.0, 50.0], itl_ms=[20.0, 50.0],
    )
    r_miss_sse = _mk_result(
        ok=True, ttft_ms=200.0, tpot_ms=20.0, wall_s=3.8, completion_tokens=101,
        sse_gap_ms=stalled_gaps, itl_ms=stalled_gaps,
    )
    r_failed = _mk_result(ok=False, ttft_ms=0.0, tpot_ms=0.0, wall_s=0.1, completion_tokens=0)

    gp_nebula = compute_goodput_summary(
        [r_met, r_miss_ttft, r_miss_tpot, r_miss_sse, r_failed],
        wall_s=5.0,
        slo=nebula_slo,
    )
    assert gp_nebula.total_requests == 5
    assert gp_nebula.slo_passing_requests == 1
    assert gp_nebula.slo_pass_rate == pytest.approx(0.2)
    assert gp_nebula.ttft_violations == 1
    assert gp_nebula.tpot_violations == 1
    assert gp_nebula.sse_gap_violations == 1

    # Scenario aggregation matches Nebula p99_sse_chunk_gap=0.80s (800ms) & max_sse_chunk_gap=0.80s
    spec_nebula = ScenarioSpec(
        scenario_id="nebula_golden",
        title="Nebula Golden",
        input_tokens=128,
        output_tokens=101,
        slo=nebula_slo,
    )
    m_stall = aggregate_scenario_metrics(spec_nebula, [r_miss_sse], wall_s=3.8)
    assert m_stall.sse_gap_p99_ms == pytest.approx(800.0)
    assert m_stall.sse_gap_max_ms == pytest.approx(800.0)
    assert r_miss_sse.sse_gap_max_ms == pytest.approx(800.0)

    # 2. Single-token, multi-token chunk, and non-streaming classifications
    # Single-token stream: 0 decode gaps -> tpot=0.0, sse_gap_ms=[] -> passes all SLOs
    r_single_tok = _mk_result(
        ok=True, ttft_ms=150.0, tpot_ms=0.0, wall_s=0.15, completion_tokens=1,
        sse_gap_ms=[], itl_ms=[],
    )
    assert r_single_tok.sse_gap_max_ms is None
    assert r_single_tok.e2el_ms == pytest.approx(150.0)

    # Multi-token chunk stream: 4 chunks x 4 tokens = 16 tokens; 80ms SSE gap -> 20ms token ITL
    multi_sse_gaps = [80.0, 80.0, 80.0]
    multi_itl = normalize_chunk_itl(multi_sse_gaps, chunk_count=4, completion_tokens=16)
    assert multi_itl == [20.0, 20.0, 20.0]
    r_multi_chunk = _mk_result(
        ok=True, ttft_ms=100.0, tpot_ms=16.0, wall_s=0.34, completion_tokens=16,
        sse_gap_ms=multi_sse_gaps, itl_ms=multi_itl,
    )
    assert r_multi_chunk.sse_gap_max_ms == pytest.approx(80.0)

    # Non-streaming response: under streaming-only nebula_slo (TTFT/TPOT/SSE gap, no E2EL),
    # non-streaming requests yield insufficient_evidence rather than falsely passing (R22).
    r_non_stream = _mk_result(
        ok=True, ttft_ms=400.0, tpot_ms=25.0, wall_s=0.40, completion_tokens=16,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=0, is_streaming=False,
    )

    gp_modes = compute_goodput_summary(
        [r_single_tok, r_multi_chunk, r_non_stream, r_failed],
        wall_s=2.0,
        slo=nebula_slo,
    )
    assert gp_modes.total_requests == 4
    assert gp_modes.slo_passing_requests == 2
    assert gp_modes.insufficient_evidence_requests == 1
    assert gp_modes.not_applicable_checks == 3  # tpot + sse_gap_p99 + sse_gap_max N/A on 1-token
    assert gp_modes.slo_pass_rate == pytest.approx(0.5)
    assert gp_modes.ttft_violations == 0
    assert gp_modes.tpot_violations == 0
    assert gp_modes.sse_gap_violations == 0

    # Max-only SSE gap spike (single 300ms stall among 200 fast 10ms frames):
    # P99 is still 10ms, while max_sse_gap is 300ms > 250ms -> caught by sse_gap_max_ms!
    spike_gaps = [10.0] * 199 + [300.0]
    r_spike = _mk_result(
        ok=True, ttft_ms=100.0, tpot_ms=11.5, wall_s=2.4, completion_tokens=201,
        sse_gap_ms=spike_gaps, itl_ms=spike_gaps,
    )
    gp_p99_only = compute_goodput_summary([r_spike], wall_s=2.4, slo=SloSpec(sse_gap_p99_ms=250.0))
    assert gp_p99_only.slo_passing_requests == 1
    gp_max_cap = compute_goodput_summary([r_spike], wall_s=2.4, slo=SloSpec(sse_gap_max_ms=250.0))
    assert gp_max_cap.slo_passing_requests == 0
    assert gp_max_cap.sse_gap_violations == 1


def test_finding_14_dual_concurrency_overlap_warn_vs_reject() -> None:
    """Finding #14: verify wall_mean divergence under both warn-only and strict reject modes."""
    # Same active_mean=1.5, but incumbent had huge idle gaps (wall_mean=0.27) vs candidate (wall_mean=1.5)
    inc = _mk_receipt(
        "inc",
        [
            _mk_scenario(
                "c8",
                tps=200.0,
                tpot=15.0,
                eff_conc_mean=1.5,
                eff_conc_wall_mean=3.0 / 11.0,
                stream_active_ratio=2.0 / 11.0,
                eff_conc_max=2,
            )
        ],
    )
    cand = _mk_receipt(
        "cand",
        [
            _mk_scenario(
                "c8",
                tps=220.0,
                tpot=15.0,
                eff_conc_mean=1.5,
                eff_conc_wall_mean=1.5,
                stream_active_ratio=1.0,
                eff_conc_max=2,
            )
        ],
    )

    # reject_concurrency_overlap_mismatch=False (default): ACCEPTED with warning & anomaly
    v_warn = evaluate_verdict(
        cand, incumbent=inc, policy=RegressionPolicy(reject_concurrency_overlap_mismatch=False)
    )
    assert v_warn.status == VerdictStatus.ACCEPTED
    assert v_warn.deltas[0].concurrency_overlap_mismatch is True
    assert v_warn.deltas[0].candidate_effective_concurrency_wall_mean == pytest.approx(1.5)
    assert v_warn.deltas[0].incumbent_effective_concurrency_wall_mean == pytest.approx(3.0 / 11.0)
    assert any("CONCURRENCY_OVERLAP_MISMATCH" in w for w in v_warn.warnings)

    # reject_concurrency_overlap_mismatch=True (strict mode): REJECTED
    v_strict = evaluate_verdict(
        cand, incumbent=inc, policy=RegressionPolicy(reject_concurrency_overlap_mismatch=True)
    )
    assert v_strict.status == VerdictStatus.REJECTED
    assert any("CONCURRENCY_OVERLAP_MISMATCH" in r for r in v_strict.reasons)


# ---------------------------------------------------------------------------
# 6. Issue #221 Round-2 Regression Suites: R15, R16, R17, R22
# ---------------------------------------------------------------------------


def _mk_strict_scenario(
    sid: str,
    *,
    tps: float = 200.0,
    num_requests: int = 8,
    completed_requests: int | None = None,
    wall_s: float = 10.0,
    slo: SloSpec | None = None,
    slo_passing_requests: int | None = None,
    goodput_qps: float | None = None,
    prompt_tokens: int = 1024,
    output_tokens: int = 256,
    concurrency: int = 8,
    prefix_hit_ratio: float = 0.0,
    weight: float = 1.0,
) -> ScenarioMetrics:
    eff_slo = slo or SloSpec(ttft_ms=1000.0)
    comp = completed_requests if completed_requests is not None else num_requests
    passing = slo_passing_requests if slo_passing_requests is not None else comp
    qps = (
        goodput_qps
        if goodput_qps is not None
        else (round(passing / wall_s, 4) if wall_s > 0.0 else 0.0)
    )
    gp = GoodputSummary(
        goodput_qps=qps,
        slo_pass_rate=round(passing / num_requests, 4) if num_requests > 0 else 0.0,
        total_requests=num_requests,
        slo_passing_requests=passing,
        slo_spec=eff_slo,
    )
    return _mk_scenario(
        sid,
        tps=tps,
        num_requests=num_requests,
        completed_requests=comp,
        wall_s=wall_s,
        goodput=gp,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        concurrency=concurrency,
        prefix_hit_ratio=prefix_hit_ratio,
        scenario_name=f"Scenario {sid}",
        weight=weight,
    )


def test_r15_scenario_set_sample_count_and_weight_integrity() -> None:
    """R15: missing, duplicate, undeclared scenarios, dropped samples, or weight drift -> REJECTED."""
    rf1 = "rf1:r15-integrity"
    slo = SloSpec(ttft_ms=1000.0)
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    trusted_suite = SuiteSpec(
        suite_id="base",
        gates=[GateCaseSpec(case_id="g1", kind="greedy_exact")],
        protocol_version="proto.v1",
        slo=slo,
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
                slo=slo,
            ),
            ScenarioSpec(
                scenario_id="s2",
                title="Scenario s2",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=2.0,
                slo=slo,
            ),
        ],
    )
    digest = trusted_suite.compute_digest()

    inc_s1 = _mk_strict_scenario("s1", tps=200.0, wall_s=10.0, slo=slo, weight=1.0)
    inc_s2 = _mk_strict_scenario("s2", tps=200.0, wall_s=10.0, slo=slo, weight=2.0)
    inc_agg = aggregate_goodput_summaries([inc_s1, inc_s2])
    pass_gates = [GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)]
    inc = _mk_receipt(
        "v1",
        [inc_s1, inc_s2],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=inc_agg,
        gate_cases=pass_gates,
    )

    # Control: identical [s1, s2] with matching counts, weights, and +10% gain -> ACCEPTED
    cand_s1 = _mk_strict_scenario("s1", tps=220.0, wall_s=9.0909, slo=slo, weight=1.0)
    cand_s2 = _mk_strict_scenario("s2", tps=220.0, wall_s=9.0909, slo=slo, weight=2.0)
    cand_ctrl = _mk_receipt(
        "v2-ctrl",
        [cand_s1, cand_s2],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1, cand_s2]),
        gate_cases=pass_gates,
    )
    v_ctrl = evaluate_verdict(
        cand_ctrl, incumbent=inc, policy=strict_pol, trusted_suite=trusted_suite
    )
    assert v_ctrl.status == VerdictStatus.ACCEPTED, v_ctrl.reasons

    # 1. Deleting s2 (even with receipt-level summary) -> MISSING_SCENARIO -> REJECTED
    cand_drop_s2 = _mk_receipt(
        "v2-drop",
        [cand_s1],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1]),
    )
    v_drop = evaluate_verdict(cand_drop_s2, incumbent=inc, policy=strict_pol)
    assert v_drop.status == VerdictStatus.REJECTED
    assert any("MISSING_SCENARIO" in r and "s2" in r for r in v_drop.reasons)
    assert any(a.code == "MISSING_SCENARIO" and a.scenario_id == "s2" for a in v_drop.telemetry_anomalies)

    # 2. Duplicating s1 ([s1, s1]) -> DUPLICATE_SCENARIO -> REJECTED
    cand_dup = _mk_receipt(
        "v2-dup",
        [cand_s1, cand_s1],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1, cand_s1]),
    )
    v_dup = evaluate_verdict(cand_dup, incumbent=inc, policy=strict_pol)
    assert v_dup.status == VerdictStatus.REJECTED
    assert any("DUPLICATE_SCENARIO" in r and "s1" in r for r in v_dup.reasons)

    # 3. Adding undeclared s3 in strict mode -> UNDECLARED_SCENARIO -> REJECTED
    cand_s3 = _mk_strict_scenario("s3", tps=220.0, wall_s=9.0909, slo=slo, weight=1.0)
    cand_extra = _mk_receipt(
        "v2-extra",
        [cand_s1, cand_s2, cand_s3],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1, cand_s2, cand_s3]),
    )
    v_extra = evaluate_verdict(
        cand_extra, incumbent=inc, policy=strict_pol, trusted_suite=trusted_suite
    )
    assert v_extra.status == VerdictStatus.REJECTED
    assert any("UNDECLARED_SCENARIO" in r and "s3" in r for r in v_extra.reasons)

    # 4. Dropping sample count (8 -> 4) -> SCENARIO_SAMPLE_COUNT_MISMATCH -> REJECTED
    cand_s2_small = _mk_strict_scenario(
        "s2", tps=220.0, num_requests=4, wall_s=4.5455, slo=slo, weight=2.0
    )
    cand_small = _mk_receipt(
        "v2-small",
        [cand_s1, cand_s2_small],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1, cand_s2_small]),
    )
    v_small = evaluate_verdict(
        cand_small, incumbent=inc, policy=strict_pol, trusted_suite=trusted_suite
    )
    assert v_small.status == VerdictStatus.REJECTED
    assert any("SCENARIO_SAMPLE_COUNT_MISMATCH" in r and "s2" in r for r in v_small.reasons)

    # 5. Changing scenario weight (2.0 -> 5.0) -> SCENARIO_WEIGHT_MISMATCH -> REJECTED
    cand_s2_weight = _mk_strict_scenario("s2", tps=220.0, wall_s=9.0909, slo=slo, weight=5.0)
    cand_weight = _mk_receipt(
        "v2-weight",
        [cand_s1, cand_s2_weight],
        suite_id="base",
        suite_digest=digest,
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([cand_s1, cand_s2_weight]),
    )
    v_weight = evaluate_verdict(
        cand_weight, incumbent=inc, policy=strict_pol, trusted_suite=trusted_suite
    )
    assert v_weight.status == VerdictStatus.REJECTED
    assert any("SCENARIO_WEIGHT_MISMATCH" in r and "s2" in r for r in v_weight.reasons)

    # Also rejecting tampered scenario_weights override against trusted_suite
    v_override_w = evaluate_verdict(
        cand_ctrl,
        incumbent=inc,
        policy=strict_pol,
        scenario_weights={"s1": 1.0, "s2": 9.0},
        trusted_suite=trusted_suite,
    )
    assert v_override_w.status == VerdictStatus.REJECTED
    assert any("SCENARIO_WEIGHT_MISMATCH" in r and "s2" in r for r in v_override_w.reasons)


def test_r16_cross_suite_protocol_identity_and_legacy_strict_mode() -> None:
    """R16: suite_id, protocol/digest/schema, workload contract, and legacy strict mode."""
    rf1 = "rf1:r16-suite"
    slo = SloSpec(ttft_ms=1000.0)
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    inc_sc = _mk_strict_scenario("s1", tps=200.0, wall_s=10.0, slo=slo)
    cand_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=9.0909, slo=slo)
    pass_gates = [GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)]

    inc_base = _mk_receipt(
        "v1",
        [inc_sc],
        suite_id="base",
        suite_digest="sha256:aaaa",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=inc_sc.goodput,
        gate_cases=pass_gates,
    )

    # Control: matching suite_id, digest, protocol, workload geometry -> ACCEPTED
    cand_same = _mk_receipt(
        "v2-same",
        [cand_sc],
        suite_id="base",
        suite_digest="sha256:aaaa",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=cand_sc.goodput,
        gate_cases=pass_gates,
    )
    v_same = evaluate_verdict(cand_same, incumbent=inc_base, policy=strict_pol)
    assert v_same.status == VerdictStatus.ACCEPTED, v_same.reasons

    # 1. Cross-suite comparison: suite_id "base" vs "other" -> SUITE_IDENTITY_MISMATCH -> REJECTED
    cand_other = _mk_receipt(
        "v2-other",
        [cand_sc],
        suite_id="other",
        suite_digest="sha256:aaaa",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=cand_sc.goodput,
    )
    v_other = evaluate_verdict(cand_other, incumbent=inc_base, policy=strict_pol)
    assert v_other.status == VerdictStatus.REJECTED
    assert any("SUITE_IDENTITY_MISMATCH" in r for r in v_other.reasons)
    assert any(a.code == "SUITE_IDENTITY_MISMATCH" for a in v_other.telemetry_anomalies)
    # Also caught directly by check_slo_contract_comparability
    assert any("suite_id mismatch" in m for m in check_slo_contract_comparability(cand_sc, inc_sc, cand_other, inc_base))

    # 2. Same suite_id with different protocol_version -> SUITE_IDENTITY_MISMATCH -> REJECTED
    cand_proto = cand_same.model_copy(update={"protocol_version": "proto.v2"})
    v_proto = evaluate_verdict(cand_proto, incumbent=inc_base, policy=strict_pol)
    assert v_proto.status == VerdictStatus.REJECTED
    assert any("SUITE_IDENTITY_MISMATCH" in r and "protocol_version" in r for r in v_proto.reasons)

    # 3. Same suite_id with different suite_digest -> SUITE_IDENTITY_MISMATCH -> REJECTED
    cand_digest = cand_same.model_copy(update={"suite_digest": "sha256:bbbb"})
    v_digest = evaluate_verdict(cand_digest, incumbent=inc_base, policy=strict_pol)
    assert v_digest.status == VerdictStatus.REJECTED
    assert any("SUITE_IDENTITY_MISMATCH" in r and "suite_digest" in r for r in v_digest.reasons)

    # 4. Same suite_id with different schema_version (via model_copy) -> SUITE_IDENTITY_MISMATCH -> REJECTED
    cand_schema = cand_same.model_copy(update={"schema_version": "evalith.receipt.v2"})
    v_schema = evaluate_verdict(cand_schema, incumbent=inc_base, policy=strict_pol)
    assert v_schema.status == VerdictStatus.REJECTED
    assert any("SUITE_IDENTITY_MISMATCH" in r and "schema_version" in r for r in v_schema.reasons)

    # 5. Same suite_id with different workload geometry -> SLO_CONTRACT_MISMATCH -> REJECTED
    cand_diff_geom_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=9.0909, slo=slo, prompt_tokens=2048)
    cand_diff_geom = _mk_receipt(
        "v2-geom",
        [cand_diff_geom_sc],
        suite_id="base",
        suite_digest="sha256:aaaa",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=cand_diff_geom_sc.goodput,
    )
    v_geom = evaluate_verdict(cand_diff_geom, incumbent=inc_base, policy=strict_pol)
    assert v_geom.status == VerdictStatus.REJECTED
    assert any("SLO_CONTRACT_MISMATCH" in r and "prompt_tokens" in r for r in v_geom.reasons)

    # 6. Legacy receipt lacking workload geometry deserializes cleanly, but fails under strict mode
    legacy_json = {
        "schema_version": "evalith.receipt.v1",
        "evalith_version": "0.4.0",
        "run_id": "legacy-r16",
        "suite_id": "base",
        "fingerprint": {
            "engine": "xengine",
            "version": "v1.0",
            "model": "Qwen/Qwen3-32B",
            "hardware": "sm120",
            "tp_size": 2,
            "render_fingerprint": rf1,
        },
        "gates": {"passed": True, "cases": [], "failed_case_ids": []},
        "scenarios": [
            {
                "scenario_id": "s1",
                "title": "Scenario s1",
                "num_requests": 8,
                "completed_requests": 8,
                "avg_input_tokens": 1024.0,
                "avg_cached_tokens": 0.0,
                "total_output_tokens": 2048,
                "ttft_mean_ms": 500.0,
                "ttft_p50_ms": 500.0,
                "ttft_p90_ms": 500.0,
                "ttft_p99_ms": 500.0,
                "tpot_mean_ms": 20.0,
                "tpot_p90_ms": 20.0,
                "tpot_p99_ms": 20.0,
                "itl_p99_ms": 35.0,
                "output_tps": 200.0,
                "wall_s": 10.0,
                "completion_rate": 1.0,
                "goodput": {
                    "goodput_qps": 0.8,
                    "slo_pass_rate": 1.0,
                    "total_requests": 8,
                    "slo_passing_requests": 8,
                    "slo_spec": {"ttft_ms": 1000.0},
                },
            }
        ],
        "goodput": {
            "goodput_qps": 0.8,
            "slo_pass_rate": 1.0,
            "total_requests": 8,
            "slo_passing_requests": 8,
            "slo_spec": {"ttft_ms": 1000.0},
        },
    }
    legacy_rec = ReceiptV1.model_validate(legacy_json)
    assert legacy_rec.suite_digest is None
    assert legacy_rec.protocol_version is None
    assert legacy_rec.scenarios[0].prompt_tokens is None
    # Under strict_evidence=True, missing workload geometry is rejected with INSUFFICIENT_SUITE_EVIDENCE
    v_legacy_strict = evaluate_verdict(cand_same, incumbent=legacy_rec, policy=strict_pol)
    assert v_legacy_strict.status == VerdictStatus.REJECTED
    assert any("INSUFFICIENT_SUITE_EVIDENCE" in r for r in v_legacy_strict.reasons)


def test_r17_goodput_wall_time_scenario_counts_and_receipt_aggregate_consistency() -> None:
    """R17: fabricated goodput_qps, bad wall_s, mismatched scenario/receipt counts -> REJECTED."""
    rf1 = "rf1:r17-wall"
    slo = SloSpec(ttft_ms=1000.0)
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    inc_sc = _mk_strict_scenario("s1", tps=200.0, wall_s=10.0, slo=slo)
    inc = _mk_receipt("v1", [inc_sc], suite_id="base", render_fingerprint=rf1, goodput=inc_sc.goodput)

    # 1. Exact R17 repro: 8 passing reqs, wall_s=9.309s (true QPS ~0.859), fabricated goodput_qps=1000.0
    cand_fake_qps_sc = _mk_strict_scenario(
        "s1", tps=220.0, wall_s=round(2048 / 220, 3), slo=slo, goodput_qps=1000.0
    )
    cand_fake_qps = _mk_receipt(
        "v2-fake-qps",
        [cand_fake_qps_sc],
        suite_id="base",
        render_fingerprint=rf1,
        goodput=cand_fake_qps_sc.goodput,
    )
    v_fake = evaluate_verdict(cand_fake_qps, incumbent=inc, policy=strict_pol)
    assert v_fake.status == VerdictStatus.REJECTED
    assert any("GOODPUT_WALL_TIME_MISMATCH" in r for r in v_fake.reasons)

    # 2. wall_s <= 0 -> GOODPUT_WALL_TIME_MISMATCH -> REJECTED
    cand_zero_wall_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=0.0, slo=slo, goodput_qps=0.8)
    cand_zero_wall = _mk_receipt(
        "v2-zero-wall",
        [cand_zero_wall_sc],
        suite_id="base",
        render_fingerprint=rf1,
        goodput=cand_zero_wall_sc.goodput,
    )
    v_zero_wall = evaluate_verdict(cand_zero_wall, incumbent=inc, policy=strict_pol)
    assert v_zero_wall.status == VerdictStatus.REJECTED
    assert any("GOODPUT_WALL_TIME_MISMATCH" in r for r in v_zero_wall.reasons)

    # 3. goodput.total_requests != scenario.num_requests -> GOODPUT_SCENARIO_COUNT_MISMATCH -> REJECTED
    gp_6 = GoodputSummary(
        goodput_qps=round(6 / 9.309, 4),
        slo_pass_rate=1.0,
        total_requests=6,
        slo_passing_requests=6,
        slo_spec=slo,
    )
    cand_cnt_mismatch_sc = _mk_scenario(
        "s1",
        tps=220.0,
        num_requests=8,
        completed_requests=8,
        wall_s=9.309,
        goodput=gp_6,
        prompt_tokens=1024,
        output_tokens=256,
        concurrency=8,
        prefix_hit_ratio=0.0,
        weight=1.0,
    )
    cand_cnt_mismatch = _mk_receipt(
        "v2-cnt", [cand_cnt_mismatch_sc], suite_id="base", render_fingerprint=rf1, goodput=gp_6
    )
    v_cnt = evaluate_verdict(cand_cnt_mismatch, incumbent=inc)
    assert v_cnt.status == VerdictStatus.REJECTED
    assert any("GOODPUT_SCENARIO_COUNT_MISMATCH" in r for r in v_cnt.reasons)

    # 4. goodput.slo_passing_requests > scenario.completed_requests -> GOODPUT_SCENARIO_COUNT_MISMATCH -> REJECTED
    gp_8_of_8 = GoodputSummary(
        goodput_qps=round(8 / 9.309, 4),
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=slo,
    )
    cand_more_pass_sc = _mk_scenario(
        "s1",
        tps=220.0,
        num_requests=8,
        completed_requests=6,
        wall_s=9.309,
        goodput=gp_8_of_8,
        prompt_tokens=1024,
        output_tokens=256,
        concurrency=8,
        prefix_hit_ratio=0.0,
        weight=1.0,
    )
    cand_more_pass = _mk_receipt(
        "v2-more-pass", [cand_more_pass_sc], suite_id="base", render_fingerprint=rf1, goodput=gp_8_of_8
    )
    v_more_pass = evaluate_verdict(cand_more_pass, incumbent=inc)
    assert v_more_pass.status == VerdictStatus.REJECTED
    assert any("GOODPUT_SCENARIO_COUNT_MISMATCH" in r for r in v_more_pass.reasons)

    # 5. Receipt-level goodput aggregate contradicts sum of scenario goodputs -> GOODPUT_RECEIPT_AGGREGATE_MISMATCH -> REJECTED
    inc_s1 = _mk_strict_scenario("s1", tps=200.0, wall_s=10.24, slo=slo)
    inc_s2 = _mk_strict_scenario("s2", tps=200.0, wall_s=10.24, slo=slo)
    pass_gates = [GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)]
    inc_pair = _mk_receipt(
        "v1-pair",
        [inc_s1, inc_s2],
        suite_id="base",
        suite_digest="sha256:r17-pair",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([inc_s1, inc_s2]),
        gate_cases=pass_gates,
    )
    c_s1 = _mk_strict_scenario("s1", tps=220.0, wall_s=9.3091, slo=slo)
    c_s2 = _mk_strict_scenario("s2", tps=220.0, wall_s=9.3091, slo=slo)

    # 5a. Inflated receipt goodput_qps
    bad_agg_qps = GoodputSummary(
        goodput_qps=99.0,
        slo_pass_rate=1.0,
        total_requests=16,
        slo_passing_requests=16,
        slo_spec=slo,
    )
    v_bad_agg_qps = evaluate_verdict(
        _mk_receipt(
            "v2-agg-qps",
            [c_s1, c_s2],
            suite_id="base",
            suite_digest="sha256:r17-pair",
            protocol_version="proto.v1",
            render_fingerprint=rf1,
            goodput=bad_agg_qps,
            gate_cases=pass_gates,
        ),
        incumbent=inc_pair,
        policy=strict_pol,
    )
    assert v_bad_agg_qps.status == VerdictStatus.REJECTED
    assert any("GOODPUT_RECEIPT_AGGREGATE_MISMATCH" in r for r in v_bad_agg_qps.reasons)

    # 5b. Wrong receipt total_requests/slo_passing_requests (8 instead of 16)
    bad_agg_cnt = GoodputSummary(
        goodput_qps=round(8 / 18.6182, 4),
        slo_pass_rate=1.0,
        total_requests=8,
        slo_passing_requests=8,
        slo_spec=slo,
    )
    v_bad_agg_cnt = evaluate_verdict(
        _mk_receipt(
            "v2-agg-cnt",
            [c_s1, c_s2],
            suite_id="base",
            suite_digest="sha256:r17-pair",
            protocol_version="proto.v1",
            render_fingerprint=rf1,
            goodput=bad_agg_cnt,
            gate_cases=pass_gates,
        ),
        incumbent=inc_pair,
        policy=strict_pol,
    )
    assert v_bad_agg_cnt.status == VerdictStatus.REJECTED
    assert any("GOODPUT_RECEIPT_AGGREGATE_MISMATCH" in r for r in v_bad_agg_cnt.reasons)

    # 6. Control: consistent QPS (within normal rounding), counts, and receipt aggregate -> ACCEPTED
    cand_good = _mk_receipt(
        "v2-good",
        [c_s1, c_s2],
        suite_id="base",
        suite_digest="sha256:r17-pair",
        protocol_version="proto.v1",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([c_s1, c_s2]),
        gate_cases=pass_gates,
    )
    v_good = evaluate_verdict(cand_good, incumbent=inc_pair, policy=strict_pol)
    assert v_good.status == VerdictStatus.ACCEPTED, v_good.reasons


def test_r22_unified_sse_gap_not_applicable_vs_insufficient_evidence_all_7_cases() -> None:
    """R22: exact 6-case / 7-scenario contract aligned 1:1 with Nebula (never default empty gaps to 0ms)."""
    sse_only_slo = SloSpec(sse_gap_p99_ms=20.0)
    ttft_and_sse_slo = SloSpec(ttft_ms=500.0, sse_gap_p99_ms=20.0)
    e2el_only_slo = SloSpec(e2el_ms=1000.0)

    # Case 1: Normal 101-frame stream (100 gaps) -> evaluated normally
    r_101_ok = _mk_result(
        ok=True, ttft_ms=100.0, tpot_ms=10.0, wall_s=1.1, completion_tokens=101,
        sse_gap_ms=[10.0] * 100, itl_ms=[10.0] * 100, sse_chunk_count=101,
    )
    gp_101_ok = compute_goodput_summary([r_101_ok], wall_s=1.1, slo=sse_only_slo)
    assert gp_101_ok.slo_passing_requests == 1
    assert gp_101_ok.slo_pass_rate == 1.0
    assert gp_101_ok.insufficient_evidence_requests == 0
    assert gp_101_ok.sse_gap_violations == 0

    r_101_bad = _mk_result(
        ok=True, ttft_ms=100.0, tpot_ms=12.0, wall_s=1.3, completion_tokens=101,
        sse_gap_ms=[10.0] * 98 + [80.0, 80.0], itl_ms=[10.0] * 98 + [80.0, 80.0], sse_chunk_count=101,
    )
    gp_101_bad = compute_goodput_summary([r_101_bad], wall_s=1.3, slo=sse_only_slo)
    assert gp_101_bad.slo_passing_requests == 0
    assert gp_101_bad.sse_gap_violations == 1
    assert gp_101_bad.insufficient_evidence_requests == 0

    # Case 2a: Single-token single-frame streaming with SSE-only SLO -> insufficient_evidence (NOT passing!)
    r_1tok = _mk_result(
        ok=True, ttft_ms=50.0, tpot_ms=0.0, wall_s=0.05, completion_tokens=1,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=1, is_streaming=True,
    )
    gp_1tok_sse = compute_goodput_summary([r_1tok], wall_s=0.05, slo=sse_only_slo)
    assert gp_1tok_sse.slo_passing_requests == 0
    assert gp_1tok_sse.slo_pass_rate == 0.0
    assert gp_1tok_sse.insufficient_evidence_requests == 1
    assert gp_1tok_sse.not_applicable_checks == 1
    assert gp_1tok_sse.sse_gap_violations == 0

    # Case 2b: Single-token single-frame streaming with TTFT + SSE SLO -> TTFT evaluated, SSE N/A
    gp_1tok_ttft_ok = compute_goodput_summary([r_1tok], wall_s=0.05, slo=ttft_and_sse_slo)
    assert gp_1tok_ttft_ok.slo_passing_requests == 1
    assert gp_1tok_ttft_ok.slo_pass_rate == 1.0
    assert gp_1tok_ttft_ok.insufficient_evidence_requests == 0
    assert gp_1tok_ttft_ok.not_applicable_checks == 1

    r_1tok_slow = _mk_result(
        ok=True, ttft_ms=800.0, tpot_ms=0.0, wall_s=0.8, completion_tokens=1,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=1, is_streaming=True,
    )
    gp_1tok_ttft_bad = compute_goodput_summary([r_1tok_slow], wall_s=0.8, slo=ttft_and_sse_slo)
    assert gp_1tok_ttft_bad.slo_passing_requests == 0
    assert gp_1tok_ttft_bad.ttft_violations == 1
    assert gp_1tok_ttft_bad.insufficient_evidence_requests == 0
    assert gp_1tok_ttft_bad.not_applicable_checks == 1

    # Case 3: Multi-token single SSE chunk (10 tokens, 1 chunk, no gaps) -> insufficient_evidence (NEVER pass!)
    r_10tok_single = _mk_result(
        ok=True, ttft_ms=50.0, tpot_ms=10.0, wall_s=0.14, completion_tokens=10,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=1, is_streaming=True,
    )
    for slo_cfg in (sse_only_slo, ttft_and_sse_slo, SloSpec(sse_gap_max_ms=20.0)):
        gp_10 = compute_goodput_summary([r_10tok_single], wall_s=0.14, slo=slo_cfg)
        assert gp_10.slo_passing_requests == 0
        assert gp_10.slo_pass_rate == 0.0
        assert gp_10.insufficient_evidence_requests == 1
        assert gp_10.sse_gap_violations == 0

    # Case 4: Non-streaming -> streaming SLOs yield insufficient_evidence; E2EL-only evaluates normally
    r_non_stream = _mk_result(
        ok=True, ttft_ms=400.0, tpot_ms=20.0, wall_s=0.40, completion_tokens=16,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=0, is_streaming=False,
    )
    gp_ns_stream = compute_goodput_summary([r_non_stream], wall_s=0.40, slo=ttft_and_sse_slo)
    assert gp_ns_stream.slo_passing_requests == 0
    assert gp_ns_stream.insufficient_evidence_requests == 1

    gp_ns_e2el = compute_goodput_summary([r_non_stream], wall_s=0.40, slo=e2el_only_slo)
    assert gp_ns_e2el.slo_passing_requests == 1
    assert gp_ns_e2el.insufficient_evidence_requests == 0

    gp_ns_mixed = compute_goodput_summary(
        [r_non_stream], wall_s=0.40, slo=SloSpec(ttft_ms=1000.0, e2el_ms=1000.0)
    )
    assert gp_ns_mixed.slo_passing_requests == 0
    assert gp_ns_mixed.insufficient_evidence_requests == 1

    # Case 5: Usage-only SSE frame / 0 completion tokens -> insufficient_evidence
    r_usage_only = _mk_result(
        ok=True, ttft_ms=10.0, tpot_ms=0.0, wall_s=0.01, completion_tokens=0,
        sse_gap_ms=[], itl_ms=[], sse_chunk_count=0, is_streaming=True, usage_only_chunks=1,
    )
    gp_usage_only = compute_goodput_summary([r_usage_only], wall_s=0.01, slo=ttft_and_sse_slo)
    assert gp_usage_only.slo_passing_requests == 0
    assert gp_usage_only.insufficient_evidence_requests == 1

    # Case 6: Missing usage -> insufficient_evidence
    r_miss_usage = _mk_result(
        ok=True, ttft_ms=50.0, tpot_ms=10.0, wall_s=0.2, completion_tokens=10,
        sse_gap_ms=[10.0] * 9, itl_ms=[10.0] * 9, sse_chunk_count=10, missing_usage=True,
    )
    gp_miss_usage = compute_goodput_summary([r_miss_usage], wall_s=0.2, slo=ttft_and_sse_slo)
    assert gp_miss_usage.slo_passing_requests == 0
    assert gp_miss_usage.insufficient_evidence_requests == 1

    # Case 7: Aborted / failed stream -> always failed (never passes, not insufficient_evidence)
    r_aborted = _mk_result(
        ok=True, ttft_ms=50.0, tpot_ms=10.0, wall_s=0.2, completion_tokens=5,
        sse_gap_ms=[10.0] * 4, itl_ms=[10.0] * 4, sse_chunk_count=5, stream_aborted=True,
    )
    r_failed = _mk_result(ok=False, ttft_ms=0.0, tpot_ms=0.0, wall_s=0.1, completion_tokens=0)
    gp_abort = compute_goodput_summary([r_aborted, r_failed], wall_s=0.3, slo=ttft_and_sse_slo)
    assert gp_abort.slo_passing_requests == 0
    assert gp_abort.insufficient_evidence_requests == 0

    # GoodputSummary validator enforces slo_passing + insufficient_evidence <= total_requests
    with pytest.raises(ValueError, match="CONTRADICTORY_GOODPUT_COUNTS"):
        GoodputSummary(
            goodput_qps=1.0,
            slo_pass_rate=0.6,
            total_requests=5,
            slo_passing_requests=3,
            insufficient_evidence_requests=3,
        )

    # Live mock-HTTP client verification for usage-only, missing usage, non-streaming, and aborted SSE
    mode = {"case": "usage_only"}

    class EdgeSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream", False):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                body = {
                    "choices": [{"message": {"content": "hello world"}}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 4},
                }
                self.wfile.write(json.dumps(body).encode())
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            c = mode["case"]
            if c == "usage_only":
                self.wfile.write(
                    f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 16, 'completion_tokens': 0}})}\n\n".encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
            elif c == "missing_usage":
                for i in range(3):
                    self.wfile.write(
                        f"data: {json.dumps({'choices': [{'delta': {'content': f't{i} '}}]})}\n\n".encode()
                    )
                self.wfile.write(b"data: [DONE]\n\n")
            elif c == "aborted_stream":
                self.wfile.write(
                    f"data: {json.dumps({'choices': [{'delta': {'content': 'partial '}}]})}\n\n".encode()
                )
                self.wfile.write(
                    f"data: {json.dumps({'choices': [{'delta': {'content': 'cut'}}]})}\n\n".encode()
                )
                # Intentionally omit data: [DONE] to simulate mid-stream abort!
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), EdgeSSEHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-m")

        # Non-streaming via client
        ns_res = client.chat_completion("hi", max_tokens=4, stream=False)
        assert ns_res.ok and ns_res.is_streaming is False and ns_res.sse_chunk_count == 0
        assert ns_res.missing_usage is False and ns_res.stream_aborted is False
        assert compute_goodput_summary([ns_res], wall_s=ns_res.wall_s, slo=ttft_and_sse_slo).insufficient_evidence_requests == 1
        assert compute_goodput_summary([ns_res], wall_s=ns_res.wall_s, slo=e2el_only_slo).slo_passing_requests == 1

        # Usage-only SSE frame via client (sse_chunk_count must stay 0!)
        mode["case"] = "usage_only"
        uo_res = client.chat_completion("hi", max_tokens=4, stream=True)
        assert uo_res.ok and uo_res.is_streaming is True
        assert uo_res.sse_chunk_count == 0 and uo_res.usage_only_chunks == 1
        assert compute_goodput_summary([uo_res], wall_s=uo_res.wall_s, slo=ttft_and_sse_slo).insufficient_evidence_requests == 1

        # Missing usage via client
        mode["case"] = "missing_usage"
        mu_res = client.chat_completion("hi", max_tokens=4, stream=True)
        assert mu_res.ok and mu_res.missing_usage is True and mu_res.sse_chunk_count == 3
        assert compute_goodput_summary([mu_res], wall_s=mu_res.wall_s, slo=ttft_and_sse_slo).insufficient_evidence_requests == 1

        # Aborted stream (no [DONE]) via client
        mode["case"] = "aborted_stream"
        ab_res = client.chat_completion("hi", max_tokens=4, stream=True)
        assert ab_res.ok is False and ab_res.stream_aborted is True and ab_res.stream_done is False
        ab_gp = compute_goodput_summary([ab_res], wall_s=ab_res.wall_s, slo=ttft_and_sse_slo)
        assert ab_gp.slo_passing_requests == 0 and ab_gp.insufficient_evidence_requests == 0
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# 7. Issue #221 Round-3 Regression Suites: 6-Stage Pipeline, R23, R24, R25, R29
# ---------------------------------------------------------------------------


def test_compare_six_stage_pipeline_explicit_and_ordered() -> None:
    """Verify evaluate_verdict is organized into the 6 explicit, auditable pipeline stages."""
    import evalith.compare as compare_mod

    for stage_name in (
        "_stage_receipt_validation",
        "_stage_evidence_consistency",
        "_stage_trusted_contract_validation",
        "_stage_correctness_gates",
        "_stage_performance_comparison",
        "_stage_admission_decision",
    ):
        assert callable(getattr(compare_mod, stage_name, None)), f"missing {stage_name}"


def test_r23_recompute_output_tps_and_completion_rate_both_sides() -> None:
    """R23: recompute output_tps, goodput_qps, and completion/error rate on BOTH sides before gain."""
    rf1 = "rf1:r23-recompute"
    slo = SloSpec(ttft_ms=1000.0)
    suite = SuiteSpec(
        suite_id="r23_suite",
        gates=[GateCaseSpec(case_id="g1", kind="greedy_exact")],
        protocol_version="proto.v2",
        slo=slo,
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
            )
        ],
    )
    digest = suite.compute_digest()
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    def _mk_r23_sc(
        *,
        tps: float = 200.0,
        wall_s: float = 10.24,
        total_output_tokens: int = 2048,
        num_requests: int = 8,
        completed_requests: int = 8,
        failed_requests: int | None = 0,
        completion_rate: float | None = None,
        error_rate: float | None = None,
    ) -> ScenarioMetrics:
        gp = GoodputSummary(
            goodput_qps=round(completed_requests / wall_s, 4) if wall_s > 0.0 else 0.0,
            slo_pass_rate=round(completed_requests / num_requests, 4) if num_requests > 0 else 0.0,
            total_requests=num_requests,
            slo_passing_requests=completed_requests,
            slo_spec=slo,
        )
        return _mk_scenario(
            "s1",
            tps=tps,
            wall_s=wall_s,
            total_output_tokens=total_output_tokens,
            num_requests=num_requests,
            completed_requests=completed_requests,
            failed_requests=failed_requests,
            completion_rate=completion_rate,
            error_rate=error_rate,
            goodput=gp,
            prompt_tokens=1024,
            output_tokens=256,
            concurrency=8,
            prefix_hit_ratio=0.0,
            scenario_name="Scenario s1",
            weight=1.0,
        )

    def _wrap(ver: str, sc: ScenarioMetrics) -> ReceiptV1:
        return _mk_receipt(
            ver,
            [sc],
            suite_id="r23_suite",
            suite_digest=digest,
            protocol_version="proto.v2",
            render_fingerprint=rf1,
            goodput=sc.goodput,
            gate_cases=[GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)],
        )

    inc_valid = _wrap("v1", _mk_r23_sc(tps=200.0, wall_s=10.24, total_output_tokens=2048))

    # A declared difference within validation tolerance must never earn a gain.
    for baseline, candidate in [(200.0, 202.0), (198.0, 202.0), (198.0, 200.0)]:
        old = _mk_r23_sc(tps=baseline)
        new = _mk_r23_sc(tps=candidate)
        assert old.goodput and new.goodput
        old.goodput.goodput_qps = 0.776
        new.goodput.goodput_qps = 0.787
        verdict = evaluate_verdict(
            _wrap("new", new), incumbent=_wrap("old", old), policy=strict_pol, trusted_suite=suite
        )
        assert verdict.status == VerdictStatus.REJECTED
        assert verdict.weighted_tps_gain_pct == verdict.weighted_goodput_gain_pct == 0.0
        delta = verdict.deltas[0]
        assert delta.candidate_tps == delta.incumbent_tps == 200.0
        assert delta.candidate_goodput_qps == delta.incumbent_goodput_qps == round(8 / 10.24, 4)

    # A summary at the threshold cannot mask counts just below it.
    counts = _mk_r23_sc(
        tps=220.0, wall_s=round(2048 / 220.0, 4), completed_requests=7,
        failed_requests=1, completion_rate=0.8755,
    )
    assert counts.goodput
    counts.goodput.slo_pass_rate = 0.8755
    count_policy = RegressionPolicy(
        strict_evidence=True, min_completion_rate=0.8755, min_slo_pass_rate=0.8755,
    )
    result = evaluate_verdict(
        _wrap("rates", counts), incumbent=inc_valid, policy=count_policy, trusted_suite=suite,
    )
    assert result.status == VerdictStatus.REJECTED
    assert result.deltas[0].candidate_slo_pass_rate == 0.875
    assert any("completion_rate=0.875" in reason for reason in result.reasons)
    assert any("SLO pass rate=0.875" in reason for reason in result.reasons)

    # 1. Exact R23 repro: inflated candidate output_tps (200 -> 2000) with unchanged tokens/wall -> REJECTED
    cand_inflated = _wrap("v2-inflated", _mk_r23_sc(tps=2000.0, wall_s=10.24, total_output_tokens=2048))
    v_inf = evaluate_verdict(cand_inflated, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
    assert v_inf.status == VerdictStatus.REJECTED
    assert any("OUTPUT_TPS_WALL_TIME_MISMATCH" in r and "candidate" in r for r in v_inf.reasons)
    assert any(a.code == "OUTPUT_TPS_WALL_TIME_MISMATCH" for a in v_inf.telemetry_anomalies)
    # Verified/recomputed gain must be 0.0% (NOT +900.00%!)
    assert v_inf.weighted_tps_gain_pct == 0.0

    # 2. Symmetric tamper: deflated incumbent output_tps (200 -> 20) with unchanged tokens/wall -> REJECTED
    inc_deflated = _wrap("v1-deflated", _mk_r23_sc(tps=20.0, wall_s=10.24, total_output_tokens=2048))
    cand_same = _wrap("v2-same", _mk_r23_sc(tps=200.0, wall_s=10.24, total_output_tokens=2048))
    v_def = evaluate_verdict(cand_same, incumbent=inc_deflated, policy=strict_pol, trusted_suite=suite)
    assert v_def.status == VerdictStatus.REJECTED
    assert any("OUTPUT_TPS_WALL_TIME_MISMATCH" in r and "incumbent" in r for r in v_def.reasons)
    assert v_def.weighted_tps_gain_pct == 0.0

    # 3. Non-positive wall_s (0.0 and -2.0) -> REJECTED
    for bad_wall in (0.0, -2.0):
        cand_bad_wall = _wrap("v2-badwall", _mk_r23_sc(tps=220.0, wall_s=bad_wall))
        v_bw = evaluate_verdict(cand_bad_wall, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
        assert v_bw.status == VerdictStatus.REJECTED
        assert any("OUTPUT_TPS_WALL_TIME_MISMATCH" in r for r in v_bw.reasons)

    # 4. Non-finite wall_s / output_tps (NaN / Inf) -> REJECTED with NON_FINITE_METRIC
    for bad_val in (float("nan"), float("inf")):
        bad_nan_sc = _mk_r23_sc(tps=220.0, wall_s=9.3091).model_copy(update={"output_tps": bad_val})
        v_nan = evaluate_verdict(
            _wrap("v2-nan", bad_nan_sc), incumbent=inc_valid, policy=strict_pol, trusted_suite=suite
        )
        assert v_nan.status == VerdictStatus.REJECTED
        assert any("NON_FINITE_METRIC" in r for r in v_nan.reasons)

        bad_wall_nf = _mk_r23_sc(tps=220.0, wall_s=9.3091).model_copy(update={"wall_s": bad_val})
        v_wnf = evaluate_verdict(
            _wrap("v2-wnf", bad_wall_nf), incumbent=inc_valid, policy=strict_pol, trusted_suite=suite
        )
        assert v_wnf.status == VerdictStatus.REJECTED
        assert any("NON_FINITE_METRIC" in r for r in v_wnf.reasons)

    # 5. Contradictory completion_rate, error_rate, and failed_requests -> REJECTED with COMPLETION_RATE_MISMATCH
    cand_bad_err = _wrap(
        "v2-err",
        _mk_r23_sc(
            tps=220.0,
            wall_s=round(2048 / 220.0, 4),
            num_requests=8,
            completed_requests=8,
            failed_requests=0,
            completion_rate=1.0,
            error_rate=0.5,
        ),
    )
    v_err = evaluate_verdict(cand_bad_err, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
    assert v_err.status == VerdictStatus.REJECTED
    assert any("COMPLETION_RATE_MISMATCH" in r for r in v_err.reasons)

    cand_bad_cr = _wrap(
        "v2-cr",
        _mk_r23_sc(
            tps=220.0,
            wall_s=round(2048 / 220.0, 4),
            num_requests=8,
            completed_requests=6,
            failed_requests=2,
            completion_rate=1.0,
            error_rate=0.0,
        ),
    )
    v_cr = evaluate_verdict(cand_bad_cr, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
    assert v_cr.status == VerdictStatus.REJECTED
    assert any("COMPLETION_RATE_MISMATCH" in r for r in v_cr.reasons)

    cand_bad_failed = _wrap(
        "v2-failcnt",
        _mk_r23_sc(
            tps=220.0,
            wall_s=round(2048 / 220.0, 4),
            num_requests=8,
            completed_requests=8,
            failed_requests=3,
            completion_rate=1.0,
            error_rate=0.0,
        ),
    )
    v_fc = evaluate_verdict(cand_bad_failed, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
    assert v_fc.status == VerdictStatus.REJECTED
    assert any("COMPLETION_RATE_MISMATCH" in r for r in v_fc.reasons)

    # 6. Runner consistency: aggregate_scenario_metrics produces matching tps, wall_s, goodput_qps, error_rate
    res_batch = [_mk_result(ok=True, ttft_ms=80.0, tpot_ms=10.0, wall_s=1.0, completion_tokens=256) for _ in range(8)]
    runner_sc = aggregate_scenario_metrics(suite.scenarios[0], res_batch, wall_s=9.309123, slo=slo)
    assert runner_sc.failed_requests == 0
    assert runner_sc.error_rate == 0.0
    assert runner_sc.completion_rate == 1.0
    assert runner_sc.output_tps == round(2048 / runner_sc.wall_s, 2)
    assert runner_sc.effective_slo == slo

    # 7. Valid control (200 -> 220 with matching wall_s) -> ACCEPTED
    cand_valid = _wrap(
        "v2-valid",
        _mk_r23_sc(tps=220.0, wall_s=round(2048 / 220.0, 4), total_output_tokens=2048, error_rate=0.0),
    )
    v_ok = evaluate_verdict(cand_valid, incumbent=inc_valid, policy=strict_pol, trusted_suite=suite)
    assert v_ok.status == VerdictStatus.ACCEPTED, v_ok.reasons
    assert v_ok.weighted_tps_gain_pct == 10.0


def test_r24_trusted_suite_enforces_effective_slo_contract_both_sides() -> None:
    """R24: trusted_suite enforces authoritative effective SLO on BOTH candidate & incumbent."""
    rf1 = "rf1:r24-slo"
    strict_slo = SloSpec(ttft_ms=1000.0)
    relaxed_slo = SloSpec(ttft_ms=5000.0)
    suite = SuiteSpec(
        suite_id="r24_suite",
        gates=[GateCaseSpec(case_id="g1", kind="greedy_exact")],
        protocol_version="proto.v2",
        slo=strict_slo,
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
            )
        ],
    )
    digest = suite.compute_digest()
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    def _mk_pair(slo_val: SloSpec | None) -> tuple[ReceiptV1, ReceiptV1]:
        inc_wall = 10.24
        cand_wall = round(2048 / 220.0, 4)
        inc_gp = (
            GoodputSummary(
                goodput_qps=round(8 / inc_wall, 4),
                slo_pass_rate=1.0,
                total_requests=8,
                slo_passing_requests=8,
                slo_spec=slo_val,
            )
            if slo_val is not None
            else None
        )
        cand_gp = (
            GoodputSummary(
                goodput_qps=round(8 / cand_wall, 4),
                slo_pass_rate=1.0,
                total_requests=8,
                slo_passing_requests=8,
                slo_spec=slo_val,
            )
            if slo_val is not None
            else None
        )
        inc_sc = _mk_scenario(
            "s1",
            tps=200.0,
            wall_s=inc_wall,
            total_output_tokens=2048,
            goodput=inc_gp,
            effective_slo=slo_val,
            prompt_tokens=1024,
            output_tokens=256,
            concurrency=8,
            prefix_hit_ratio=0.0,
            scenario_name="Scenario s1",
            weight=1.0,
        )
        cand_sc = _mk_scenario(
            "s1",
            tps=220.0,
            wall_s=cand_wall,
            total_output_tokens=2048,
            goodput=cand_gp,
            effective_slo=slo_val,
            prompt_tokens=1024,
            output_tokens=256,
            concurrency=8,
            prefix_hit_ratio=0.0,
            scenario_name="Scenario s1",
            weight=1.0,
        )
        pass_gates = [GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)]
        inc_r = _mk_receipt(
            "v1", [inc_sc], suite_id="r24_suite", suite_digest=digest, protocol_version="proto.v2",
            render_fingerprint=rf1, goodput=inc_gp, gate_cases=pass_gates,
        )
        cand_r = _mk_receipt(
            "v2", [cand_sc], suite_id="r24_suite", suite_digest=digest, protocol_version="proto.v2",
            render_fingerprint=rf1, goodput=cand_gp, gate_cases=pass_gates,
        )
        return inc_r, cand_r

    # 1. Exact R24 repro: BOTH sides relax 1000ms -> 5000ms with matching digest -> REJECTED!
    inc_relaxed, cand_relaxed = _mk_pair(relaxed_slo)
    v_relaxed = evaluate_verdict(
        cand_relaxed, incumbent=inc_relaxed, policy=strict_pol, trusted_suite=suite
    )
    assert v_relaxed.status == VerdictStatus.REJECTED
    assert any("TRUSTED_SLO_CONTRACT_VIOLATION" in r and "candidate" in r for r in v_relaxed.reasons)
    assert any("TRUSTED_SLO_CONTRACT_VIOLATION" in r and "incumbent" in r for r in v_relaxed.reasons)
    assert any(a.code == "TRUSTED_SLO_CONTRACT_VIOLATION" for a in v_relaxed.telemetry_anomalies)

    # 2. Both sides drop required ttft_ms (keep only tpot_ms) -> REJECTED!
    inc_drop, cand_drop = _mk_pair(SloSpec(tpot_ms=25.0))
    v_drop = evaluate_verdict(cand_drop, incumbent=inc_drop, policy=strict_pol, trusted_suite=suite)
    assert v_drop.status == VerdictStatus.REJECTED
    assert any("TRUSTED_SLO_CONTRACT_VIOLATION" in r for r in v_drop.reasons)

    # 3. Legitimate explicit effective_slo_override=5000ms passed to judge -> ACCEPTED!
    v_override = evaluate_verdict(
        cand_relaxed,
        incumbent=inc_relaxed,
        policy=strict_pol,
        trusted_suite=suite,
        effective_slo_override=relaxed_slo,
    )
    assert v_override.status == VerdictStatus.ACCEPTED, v_override.reasons

    # 4. Matching 1000ms control -> ACCEPTED!
    inc_ok, cand_ok = _mk_pair(strict_slo)
    v_ok = evaluate_verdict(cand_ok, incumbent=inc_ok, policy=strict_pol, trusted_suite=suite)
    assert v_ok.status == VerdictStatus.ACCEPTED, v_ok.reasons

    # 5. Runner records effective_slo + slo_override auditability while keeping base suite_digest
    class _FastHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("X-Render-Fingerprint", rf1)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream", False):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "choices": [{"message": {"content": "1591"}}],
                            "usage": {"prompt_tokens": 64, "completion_tokens": 4},
                        }
                    ).encode()
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n')
            self.wfile.write(
                b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],"usage":{"prompt_tokens":64,"completion_tokens":2}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")

    mini_suite = SuiteSpec(
        suite_id="r24_runner",
        protocol_version="proto.v2",
        slo=strict_slo,
        gates=[
            GateCaseSpec(
                case_id="math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
            )
        ],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="S1",
                input_tokens=32,
                output_tokens=2,
                concurrency=1,
                num_requests=1,
            )
        ],
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FastHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "m")
        fp = EngineFingerprint(engine="xengine", version="v1", model="m", hardware="h")
        rec_ovr, aborted = run_suite_with_gates(
            client,
            mini_suite,
            fp,
            run_id="r24-ovr",
            slo_override=relaxed_slo,
            builder=CalibratedPromptBuilder(1.0),
        )
        assert not aborted
        assert rec_ovr.suite_digest == mini_suite.compute_digest()
        assert rec_ovr.slo_override == relaxed_slo
        assert rec_ovr.scenarios[0].effective_slo == relaxed_slo
        assert rec_ovr.scenarios[0].slo_override_applied is True
        assert rec_ovr.scenarios[0].goodput is not None
        assert rec_ovr.scenarios[0].goodput.slo_spec == relaxed_slo
    finally:
        srv.shutdown()


def test_r25_strict_suite_identity_and_cli_funnel_trusted_suite_wiring(tmp_path: Path) -> None:
    """R25: strict mode rejects both-sides missing suite identity; CLI & Funnel wire trusted_suite."""
    from evalith.funnel import run_multi_fidelity_funnel

    rf1 = "rf1:r25-id"
    slo = SloSpec(ttft_ms=1000.0)
    suite = SuiteSpec(
        suite_id="r25_suite",
        protocol_version="proto.v2",
        slo=slo,
        gates=[
            GateCaseSpec(
                case_id="math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
            )
        ],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
            )
        ],
    )
    digest = suite.compute_digest()
    strict_pol = RegressionPolicy(strict_evidence=True, min_slo_pass_rate=0.99)

    inc_sc = _mk_strict_scenario("s1", tps=200.0, wall_s=10.24, slo=slo)
    cand_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=round(2048 / 220.0, 4), slo=slo)

    # 1. Exact R25 repro: BOTH sides missing suite_digest & protocol_version -> REJECTED (with & without trusted_suite)
    inc_none = _mk_receipt(
        "v1", [inc_sc], suite_id="r25_suite", suite_digest=None, protocol_version=None,
        render_fingerprint=rf1, goodput=inc_sc.goodput,
    )
    cand_none = _mk_receipt(
        "v2", [cand_sc], suite_id="r25_suite", suite_digest=None, protocol_version=None,
        render_fingerprint=rf1, goodput=cand_sc.goodput,
    )
    v_both_none_no_suite = evaluate_verdict(cand_none, incumbent=inc_none, policy=strict_pol)
    assert v_both_none_no_suite.status == VerdictStatus.REJECTED
    assert any("MISSING_SUITE_IDENTITY_EVIDENCE" in r for r in v_both_none_no_suite.reasons)

    v_both_none_with_suite = evaluate_verdict(
        cand_none, incumbent=inc_none, policy=strict_pol, trusted_suite=suite
    )
    assert v_both_none_with_suite.status == VerdictStatus.REJECTED
    assert any("MISSING_SUITE_IDENTITY_EVIDENCE" in r for r in v_both_none_with_suite.reasons)

    # 2. One-side missing identity -> REJECTED
    math_pass = [GateCaseResult(case_id="math", kind="greedy_exact", passed=True)]
    inc_full = _mk_receipt(
        "v1", [inc_sc], suite_id="r25_suite", suite_digest=digest, protocol_version="proto.v2",
        render_fingerprint=rf1, goodput=inc_sc.goodput, gate_cases=math_pass,
    )
    cand_full = _mk_receipt(
        "v2", [cand_sc], suite_id="r25_suite", suite_digest=digest, protocol_version="proto.v2",
        render_fingerprint=rf1, goodput=cand_sc.goodput, gate_cases=math_pass,
    )
    v_one_side = evaluate_verdict(
        cand_none, incumbent=inc_full, policy=strict_pol, trusted_suite=suite
    )
    assert v_one_side.status == VerdictStatus.REJECTED
    assert any("MISSING_SUITE_IDENTITY_EVIDENCE" in r for r in v_one_side.reasons)

    # 3. require_trusted_suite=True without trusted_suite -> REJECTED
    v_req_suite = evaluate_verdict(
        cand_full,
        incumbent=inc_full,
        policy=RegressionPolicy(strict_evidence=True, require_trusted_suite=True),
    )
    assert v_req_suite.status == VerdictStatus.REJECTED
    assert any("MISSING_SUITE_IDENTITY_EVIDENCE" in r for r in v_req_suite.reasons)

    # 4. Full match -> ACCEPTED; digest/protocol mismatch -> REJECTED
    v_match = evaluate_verdict(cand_full, incumbent=inc_full, policy=strict_pol, trusted_suite=suite)
    assert v_match.status == VerdictStatus.ACCEPTED, v_match.reasons

    cand_bad_digest = cand_full.model_copy(update={"suite_digest": "sha256:tampered"})
    v_bad_digest = evaluate_verdict(
        cand_bad_digest, incumbent=inc_full, policy=strict_pol, trusted_suite=suite
    )
    assert v_bad_digest.status == VerdictStatus.REJECTED
    assert any("SUITE_IDENTITY_MISMATCH" in r for r in v_bad_digest.reasons)

    # 5. Non-strict legacy comparison remains backward compatible
    v_legacy_ok = evaluate_verdict(cand_none, incumbent=inc_none, policy=RegressionPolicy())
    assert v_legacy_ok.status == VerdictStatus.ACCEPTED

    # 6. CLI `evalith compare --suite <yaml/json> --strict-evidence` wires trusted_suite
    suite_file = tmp_path / "r25_suite.json"
    suite_file.write_text(suite.model_dump_json(indent=2), encoding="utf-8")
    inc_p = tmp_path / "inc.json"
    cand_p = tmp_path / "cand.json"
    cand_none_p = tmp_path / "cand_none.json"
    inc_none_p = tmp_path / "inc_none.json"
    save_receipt(inc_full, inc_p)
    save_receipt(cand_full, cand_p)
    save_receipt(cand_none, cand_none_p)
    save_receipt(inc_none, inc_none_p)

    cli = CliRunner()
    res_ok = cli.invoke(
        app,
        ["compare", str(cand_p), "--incumbent", str(inc_p), "--suite", str(suite_file), "--strict-evidence"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "ACCEPTED" in res_ok.output

    # CLI rejects both-sides missing identity under --strict-evidence
    res_miss = cli.invoke(
        app,
        ["compare", str(cand_none_p), "--incumbent", str(inc_none_p), "--suite", str(suite_file), "--strict-evidence"],
    )
    assert res_miss.exit_code == 1, res_miss.output
    assert "MISSING_SUITE_IDENTITY_EVIDENCE" in res_miss.output

    # CLI catches BOTH sides relaxing SLO 1000ms -> 5000ms via --suite
    relaxed_slo = SloSpec(ttft_ms=5000.0)
    inc_rel_sc = _mk_strict_scenario("s1", tps=200.0, wall_s=10.24, slo=relaxed_slo)
    cand_rel_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=round(2048 / 220.0, 4), slo=relaxed_slo)
    inc_rel_p = tmp_path / "inc_rel.json"
    cand_rel_p = tmp_path / "cand_rel.json"
    save_receipt(
        _mk_receipt("v1", [inc_rel_sc], suite_id="r25_suite", suite_digest=digest, protocol_version="proto.v2", render_fingerprint=rf1, goodput=inc_rel_sc.goodput),
        inc_rel_p,
    )
    save_receipt(
        _mk_receipt("v2", [cand_rel_sc], suite_id="r25_suite", suite_digest=digest, protocol_version="proto.v2", render_fingerprint=rf1, goodput=cand_rel_sc.goodput),
        cand_rel_p,
    )
    res_rel = cli.invoke(
        app,
        ["compare", str(cand_rel_p), "--incumbent", str(inc_rel_p), "--suite", str(suite_file), "--strict-evidence"],
    )
    assert res_rel.exit_code == 1, res_rel.output
    assert "TRUSTED_SLO_CONTRACT_VIOLATION" in res_rel.output

    # 7. CLI `evalith run` and Funnel wire trusted_suite
    class _RunHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("X-Render-Fingerprint", rf1)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not req.get("stream", False):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "choices": [{"message": {"content": "1591"}}],
                            "usage": {"prompt_tokens": 32, "completion_tokens": 4},
                        }
                    ).encode()
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"t1"}}]}\n\n')
            self.wfile.write(
                b'data: {"choices":[{"delta":{"content":"t2"},"finish_reason":"stop"}],"usage":{"prompt_tokens":32,"completion_tokens":2}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")

    mini_suite = SuiteSpec(
        suite_id="r25_mini",
        protocol_version="proto.v2",
        slo=SloSpec(ttft_ms=1000.0),
        gates=[
            GateCaseSpec(
                case_id="math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
            )
        ],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=32,
                output_tokens=2,
                concurrency=1,
                num_requests=1,
            ),
            ScenarioSpec(
                scenario_id="s2",
                title="Scenario s2",
                input_tokens=32,
                output_tokens=2,
                concurrency=1,
                num_requests=1,
            ),
        ],
    )
    mini_digest = mini_suite.compute_digest()
    mini_suite_p = tmp_path / "mini_suite.json"
    mini_suite_p.write_text(mini_suite.model_dump_json(indent=2), encoding="utf-8")

    # Incumbent with relaxed 5000ms SLO (violating mini_suite's 1000ms trusted SLO!)
    bad_inc_s1 = _mk_strict_scenario(
        "s1", tps=1.0, wall_s=2.0, num_requests=1, slo=SloSpec(ttft_ms=5000.0),
        prompt_tokens=32, output_tokens=2, concurrency=1,
    )
    bad_inc_s2 = _mk_strict_scenario(
        "s2", tps=1.0, wall_s=2.0, num_requests=1, slo=SloSpec(ttft_ms=5000.0),
        prompt_tokens=32, output_tokens=2, concurrency=1,
    )
    bad_inc = _mk_receipt(
        "v1-bad-slo",
        [bad_inc_s1, bad_inc_s2],
        suite_id="r25_mini",
        suite_digest=mini_digest,
        protocol_version="proto.v2",
        render_fingerprint=rf1,
        goodput=aggregate_goodput_summaries([bad_inc_s1, bad_inc_s2]),
    )
    bad_inc_p = tmp_path / "bad_inc.json"
    save_receipt(bad_inc, bad_inc_p)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RunHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        # `evalith run` passes trusted_suite=spec -> rejects bad_inc's relaxed SLO!
        res_run = cli.invoke(
            app,
            [
                "run",
                "--endpoint",
                url,
                "--model",
                "m",
                "--suite",
                str(mini_suite_p),
                "--incumbent",
                str(bad_inc_p),
                "--strict-evidence",
            ],
        )
        assert res_run.exit_code == 1, res_run.output
        assert "TRUSTED_SLO_CONTRACT_VIOLATION" in res_run.output

        # Funnel L1 probe passes trusted_suite=probe_suite -> rejects bad_inc at L1!
        client = OpenAIEndpointClient(url, "m")
        fp = EngineFingerprint(engine="xengine", version="v2", model="m", hardware="h", render_fingerprint=rf1)
        f_bad = run_multi_fidelity_funnel(
            client,
            mini_suite,
            fp,
            run_id="f-r25-bad",
            l1_probe_ids=["s1"],
            incumbent=bad_inc,
            policy=RegressionPolicy(strict_evidence=True),
        )
        assert f_bad.stopped_stage == "L1"
        assert f_bad.status == VerdictStatus.REJECTED
        assert any("TRUSTED_SLO_CONTRACT_VIOLATION" in r for r in f_bad.reasons)

        # Funnel with valid matching incumbent -> passes L1 and ACCEPTED at L2!
        good_inc_s1 = _mk_strict_scenario(
            "s1", tps=1.0, wall_s=2.0, num_requests=1, slo=SloSpec(ttft_ms=1000.0),
            prompt_tokens=32, output_tokens=2, concurrency=1,
        )
        good_inc_s2 = _mk_strict_scenario(
            "s2", tps=1.0, wall_s=2.0, num_requests=1, slo=SloSpec(ttft_ms=1000.0),
            prompt_tokens=32, output_tokens=2, concurrency=1,
        )
        good_inc = _mk_receipt(
            "v1-good",
            [good_inc_s1, good_inc_s2],
            suite_id="r25_mini",
            suite_digest=mini_digest,
            protocol_version="proto.v2",
            render_fingerprint=rf1,
            goodput=aggregate_goodput_summaries([good_inc_s1, good_inc_s2]),
            gate_cases=math_pass,
        )
        f_ok = run_multi_fidelity_funnel(
            client,
            mini_suite,
            fp,
            run_id="f-r25-ok",
            l1_probe_ids=["s1"],
            incumbent=good_inc,
            policy=RegressionPolicy(strict_evidence=True, min_weighted_tps_gain_pct=1.0),
        )
        assert f_ok.stopped_stage == "L2"
        assert f_ok.status == VerdictStatus.ACCEPTED, f_ok.reasons
        assert f_ok.l2_receipt is not None
        assert f_ok.l2_receipt.suite_digest == mini_digest
        assert f_ok.l2_receipt.protocol_version == "proto.v2"
    finally:
        srv.shutdown()


def test_r29_shared_sse_byte_streams_abort_and_missing_done() -> None:
    """R29: align OpenAI SSE abort finish_reasons and missing [DONE] byte-stream contract with Nebula."""
    slo = SloSpec(ttft_ms=1000.0)
    payload_box: dict[str, bytes] = {"body": b""}

    class RawSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload_box["body"])
            self.wfile.flush()

    def _sse_payload(finish_reason: str, *, include_done: bool) -> bytes:
        chunks = [
            f'data: {json.dumps({"choices": [{"delta": {"content": "hello "}}]})}\n\n',
            f'data: {json.dumps({"choices": [{"delta": {"content": "world"}, "finish_reason": finish_reason}], "usage": {"prompt_tokens": 12, "completion_tokens": 2}})}\n\n',
        ]
        if include_done:
            chunks.append("data: [DONE]\n\n")
        return "".join(chunks).encode("utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RawSSEHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-m")
        spec = ScenarioSpec(
            scenario_id="sse_r29", title="R29 SSE", input_tokens=16, output_tokens=2, concurrency=1, slo=slo
        )

        # 1. finish_reason="stop" + [DONE] -> ok=True, passes TTFT 1000ms SLO
        payload_box["body"] = _sse_payload("stop", include_done=True)
        res_ok = client.chat_completion("hi", max_tokens=4, stream=True)
        assert res_ok.ok is True
        assert res_ok.stream_aborted is False
        assert res_ok.stream_done is True
        assert res_ok.finish_reason == "stop"
        gp_ok = compute_goodput_summary([res_ok], wall_s=max(1e-4, res_ok.wall_s), slo=slo)
        assert gp_ok.slo_passing_requests == 1
        assert gp_ok.slo_pass_rate == 1.0

        # 2. All abort/error/cancel/failed/timeout finish_reasons + [DONE] -> ok=False, stream_aborted=True, fails Goodput!
        for bad_reason in ("abort", "aborted", "error", "cancelled", "canceled", "failed", "timeout"):
            payload_box["body"] = _sse_payload(bad_reason, include_done=True)
            res_abort = client.chat_completion("hi", max_tokens=4, stream=True)
            assert res_abort.ok is False, f"expected ok=False for finish_reason={bad_reason!r}"
            assert res_abort.stream_aborted is True, f"expected stream_aborted=True for {bad_reason!r}"
            assert res_abort.stream_done is True
            assert res_abort.finish_reason == bad_reason
            gp_abort = compute_goodput_summary([res_abort], wall_s=max(1e-4, res_abort.wall_s), slo=slo)
            assert gp_abort.slo_passing_requests == 0
            assert gp_abort.slo_pass_rate == 0.0
            sc_abort = aggregate_scenario_metrics(spec, [res_abort], wall_s=max(1e-4, res_abort.wall_s), slo=slo)
            assert sc_abort.completed_requests == 0
            assert sc_abort.failed_requests == 1
            assert sc_abort.completion_rate == 0.0
            assert sc_abort.error_rate == 1.0

        # 3. finish_reason="stop" + NO [DONE] -> ok=False, stream_aborted=True, fails Goodput on OpenAI SSE!
        payload_box["body"] = _sse_payload("stop", include_done=False)
        res_no_done = client.chat_completion("hi", max_tokens=4, stream=True)
        assert res_no_done.ok is False
        assert res_no_done.stream_aborted is True
        assert res_no_done.stream_done is False
        assert res_no_done.finish_reason == "stop"
        gp_no_done = compute_goodput_summary([res_no_done], wall_s=max(1e-4, res_no_done.wall_s), slo=slo)
        assert gp_no_done.slo_passing_requests == 0
        assert gp_no_done.slo_pass_rate == 0.0
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# 8. Issue #221 Round-4 Regression Suites: R30, R31, R33
# ---------------------------------------------------------------------------


def test_r30_output_token_ceiling_both_sides_runner_and_cli(tmp_path: Path) -> None:
    """R30: enforce physical output token ceiling against trusted scenario cap on BOTH sides."""
    rf1 = "rf1:r30-cap"
    slo = SloSpec(ttft_ms=1000.0)
    suite = SuiteSpec(
        suite_id="r30_suite",
        protocol_version="proto.v2",
        slo=slo,
        gates=[
            GateCaseSpec(
                case_id="g1",
                kind="greedy_exact",
                prompt="1+1?",
                expected_substring="2",
            )
        ],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
            )
        ],
    )
    digest = suite.compute_digest()
    suite_p = tmp_path / "r30_suite.json"
    suite_p.write_text(suite.model_dump_json(indent=2), encoding="utf-8")
    g1_pass = [GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)]
    strict_pol = RegressionPolicy(
        strict_evidence=True,
        require_trusted_suite=True,
        min_slo_pass_rate=0.99,
    )

    def _wrap(ver: str, sc: ScenarioMetrics) -> ReceiptV1:
        return _mk_receipt(
            ver,
            [sc],
            suite_id="r30_suite",
            suite_digest=digest,
            protocol_version="proto.v2",
            render_fingerprint=rf1,
            goodput=aggregate_goodput_summaries([sc]),
            gate_cases=g1_pass,
        )

    # Incumbent: 8 reqs x 256 = 2048 tokens in 10.24s -> 200.0 TPS
    inc_sc = aggregate_scenario_metrics(
        suite.scenarios[0],
        [_mk_result(completion_tokens=256, ttft_ms=100.0, tpot_ms=10.0) for _ in range(8)],
        wall_s=10.24,
        slo=slo,
    )
    assert inc_sc.total_output_tokens == 2048
    assert inc_sc.output_tps == 200.0
    assert inc_sc.output_cap_violations == 0
    inc_rec = _wrap("v1", inc_sc)

    # 2,048 tokens in 1.024 s reports 2,000 TPS despite nine-second requests.
    short = aggregate_scenario_metrics(
        suite.scenarios[0],
        [_mk_result(completion_tokens=256, wall_s=9.0) for _ in range(8)],
        wall_s=1.024, slo=slo,
    )
    assert short.timing_violations == 8
    for updates in (
        {"e2el_mean_ms": 9000.0}, {"e2el_p99_ms": 9000.0},
        {"e2el_mean_ms": None}, {"timing_violations": 1},
    ):
        sc = short.model_copy(update={
            "timing_violations": 0, "e2el_mean_ms": 900.0, "e2el_p99_ms": 950.0, **updates,
        })
        bad = _wrap("short", sc)
        for cand, inc in ((bad, inc_rec), (inc_rec, bad)):
            verdict = evaluate_verdict(cand, incumbent=inc, policy=strict_pol, trusted_suite=suite)
            assert verdict.status == VerdictStatus.REJECTED
            assert any("REQUEST_TIMING_MISMATCH" in r for r in verdict.reasons)
            assert verdict.weighted_tps_gain_pct is None
            assert verdict.weighted_goodput_gain_pct is None

    outside = aggregate_scenario_metrics(
        suite.scenarios[0], [_mk_result(first_token_ts=9.9, last_token_ts=10.1)],
        wall_s=1.0, scenario_start=10.0,
    )
    assert outside.timing_violations == 1

    # 1. Exact R30 repro: candidate claims 2560 tok/req (20480 total > 2048 legal cap) in 10.24s (2000 TPS)
    cand_overshoot_sc = aggregate_scenario_metrics(
        suite.scenarios[0],
        [_mk_result(completion_tokens=2560, ttft_ms=100.0, tpot_ms=10.0) for _ in range(8)],
        wall_s=10.24,
        slo=slo,
    )
    assert cand_overshoot_sc.total_output_tokens == 20480
    assert cand_overshoot_sc.output_cap_violations == 8
    cand_overshoot = _wrap("v2-overshoot", cand_overshoot_sc)

    v_cand_over = evaluate_verdict(
        cand_overshoot, incumbent=inc_rec, policy=strict_pol, trusted_suite=suite
    )
    assert v_cand_over.status == VerdictStatus.REJECTED
    assert v_cand_over.weighted_tps_gain_pct is None  # NEVER +900.00%!
    assert any("OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in r for r in v_cand_over.reasons)
    assert any(
        a.code == "OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" and a.source == "candidate"
        for a in v_cand_over.telemetry_anomalies
    )

    # Formal CLI --strict-evidence --require-trusted-suite rejects candidate overshoot!
    inc_p = tmp_path / "inc.json"
    cand_over_p = tmp_path / "cand_over.json"
    save_receipt(inc_rec, inc_p)
    save_receipt(cand_overshoot, cand_over_p)
    cli = CliRunner()
    res_over = cli.invoke(
        app,
        [
            "compare",
            str(cand_over_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_over.exit_code == 1, res_over.output
    assert "REJECTED" in res_over.output
    assert "OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in res_over.output
    assert "+900.00%" not in res_over.output

    # 2. Tampered receipt omitting output_cap_violations (None) with total_output_tokens=2049 > 2048 -> REJECTED!
    cand_tampered_sc = inc_sc.model_copy(
        update={
            "total_output_tokens": 2049,
            "output_tps": round(2049 / 10.24, 2),
            "output_cap_violations": None,
        }
    )
    v_tampered = evaluate_verdict(
        _wrap("v2-tampered", cand_tampered_sc),
        incumbent=inc_rec,
        policy=strict_pol,
        trusted_suite=suite,
    )
    assert v_tampered.status == VerdictStatus.REJECTED
    assert any("OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in r for r in v_tampered.reasons)

    # 3. Symmetric incumbent overshoot (incumbent claims 20480 > 2048) -> REJECTED!
    cand_legit_sc = aggregate_scenario_metrics(
        suite.scenarios[0],
        [_mk_result(completion_tokens=256, ttft_ms=100.0, tpot_ms=10.0) for _ in range(8)],
        wall_s=round(2048 / 220.0, 4),
        slo=slo,
    )
    cand_legit = _wrap("v2-legit", cand_legit_sc)
    inc_overshoot = _wrap("v1-overshoot", cand_overshoot_sc)
    v_inc_over = evaluate_verdict(
        cand_legit, incumbent=inc_overshoot, policy=strict_pol, trusted_suite=suite
    )
    assert v_inc_over.status == VerdictStatus.REJECTED
    assert any(
        "OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in r and "incumbent" in r
        for r in v_inc_over.reasons
    )
    assert any(
        a.code == "OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" and a.source == "incumbent"
        for a in v_inc_over.telemetry_anomalies
    )

    # 4. Per-request overshoot caught by runner even when aggregate is under cap (1x500 + 7x100 = 1200 <= 2048)!
    per_req_results = [
        _mk_result(completion_tokens=500, ttft_ms=100.0, tpot_ms=10.0),
        *[_mk_result(completion_tokens=100, ttft_ms=100.0, tpot_ms=10.0) for _ in range(7)],
    ]
    per_req_sc = aggregate_scenario_metrics(
        suite.scenarios[0], per_req_results, wall_s=round(1200 / 220.0, 4), slo=slo
    )
    assert per_req_sc.total_output_tokens == 1200
    assert per_req_sc.output_cap_violations == 1
    v_per_req = evaluate_verdict(
        _wrap("v2-per-req", per_req_sc),
        incumbent=inc_rec,
        policy=strict_pol,
        trusted_suite=suite,
    )
    assert v_per_req.status == VerdictStatus.REJECTED
    assert any("OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in r for r in v_per_req.reasons)

    # 5. completed_requests == 0 with total_output_tokens > 0 -> REJECTED!
    zero_comp_sc = _mk_scenario(
        "s1",
        tps=25.0,
        wall_s=10.24,
        total_output_tokens=256,
        num_requests=8,
        completed_requests=0,
        completion_rate=0.0,
        output_tokens=256,
        prompt_tokens=1024,
        concurrency=8,
        prefix_hit_ratio=0.0,
        weight=1.0,
    )
    v_zero_comp = evaluate_verdict(
        _wrap("v2-zero-comp", zero_comp_sc),
        incumbent=inc_rec,
        policy=RegressionPolicy(),
        trusted_suite=suite,
    )
    assert v_zero_comp.status == VerdictStatus.REJECTED
    assert any("OUTPUT_TOKENS_EXCEED_SCENARIO_CAP" in r for r in v_zero_comp.reasons)

    # 6. Valid control: 200 -> 220 TPS (2048 tokens, wall_s=2048/220) via formal CLI -> ACCEPTED!
    cand_legit_p = tmp_path / "cand_legit.json"
    save_receipt(cand_legit, cand_legit_p)
    res_ok = cli.invoke(
        app,
        [
            "compare",
            str(cand_legit_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "ACCEPTED" in res_ok.output
    assert "+10.00%" in res_ok.output


def test_r31_required_gate_completeness_contradictions_and_suite_digest_binding(
    tmp_path: Path,
) -> None:
    """R31: required gate completeness, duplicate/contradiction checks, and suite_digest binding."""
    rf1 = "rf1:r31-gates"
    slo = SloSpec(ttft_ms=1000.0)
    g1_spec = GateCaseSpec(
        case_id="g1", kind="greedy_exact", prompt="1+1?", expected_substring="2"
    )
    suite = SuiteSpec(
        suite_id="r31_suite",
        protocol_version="proto.v2",
        slo=slo,
        gates=[g1_spec],
        scenarios=[
            ScenarioSpec(
                scenario_id="s1",
                title="Scenario s1",
                input_tokens=1024,
                output_tokens=256,
                concurrency=8,
                num_requests=8,
                weight=1.0,
            )
        ],
    )
    digest = suite.compute_digest()

    # 1. SuiteSpec.compute_digest() MUST bind gates AND gate_config!
    assert digest != suite.model_copy(update={"gates": []}).compute_digest()
    assert digest != suite.model_copy(
        update={
            "gates": [g1_spec.model_copy(update={"expected_substring": "3"})],
        }
    ).compute_digest()
    suite_rt = suite.model_copy(
        update={
            "gate_config": GateConfig(
                health_generate_probe=True,
                require_zero_recompilations=True,
                kv_checksum_ref="kv_ref.json",
            )
        }
    )
    assert digest != suite_rt.compute_digest()
    assert suite_rt.required_gate_ids() == [
        "g1",
        "health_generate_probe",
        "zero_runtime_recompilations",
        "kv_checksum_parity",
    ]

    suite_p = tmp_path / "r31_suite.json"
    suite_p.write_text(suite.model_dump_json(indent=2), encoding="utf-8")
    inc_sc = _mk_strict_scenario("s1", tps=200.0, wall_s=10.24, slo=slo)
    cand_sc = _mk_strict_scenario("s1", tps=220.0, wall_s=round(2048 / 220.0, 4), slo=slo)
    g1_pass = GateCaseResult(case_id="g1", kind="greedy_exact", passed=True)
    g1_fail = GateCaseResult(case_id="g1", kind="greedy_exact", passed=False, reason="wrong")

    def _mk_r31(ver: str, sc: ScenarioMetrics, gates: GateSuiteResult) -> ReceiptV1:
        return ReceiptV1(
            run_id=f"run-{ver}",
            suite_id="r31_suite",
            suite_digest=digest,
            protocol_version="proto.v2",
            fingerprint=EngineFingerprint(
                engine="xengine",
                version=ver,
                model="Qwen/Qwen3-32B",
                hardware="sm120",
                tp_size=2,
                render_fingerprint=rf1,
            ),
            gates=gates,
            scenarios=[sc],
            goodput=aggregate_goodput_summaries([sc]),
        )

    inc_ok = _mk_r31("v1", inc_sc, GateSuiteResult(passed=True, cases=[g1_pass], failed_case_ids=[]))
    cand_ok = _mk_r31("v2", cand_sc, GateSuiteResult(passed=True, cases=[g1_pass], failed_case_ids=[]))
    inc_p = tmp_path / "inc_ok.json"
    cand_ok_p = tmp_path / "cand_ok.json"
    save_receipt(inc_ok, inc_p)
    save_receipt(cand_ok, cand_ok_p)

    cli = CliRunner()
    # 2. Control: g1 passed -> ACCEPTED via formal CLI --strict-evidence --require-trusted-suite
    res_ok = cli.invoke(
        app,
        [
            "compare",
            str(cand_ok_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "ACCEPTED" in res_ok.output
    assert "Gates**: PASS (1/1)" in res_ok.output

    strict_pol = RegressionPolicy(strict_evidence=True, require_trusted_suite=True)
    wrong = cand_ok.model_copy(update={"gates": GateSuiteResult(
        passed=True, cases=[g1_pass.model_copy(update={"kind": "health_generate_probe"})],
    )})
    for cand, inc in ((wrong, inc_ok), (cand_ok, wrong)):
        verdict = evaluate_verdict(cand, incumbent=inc, policy=strict_pol, trusted_suite=suite)
        assert verdict.status == VerdictStatus.REJECTED
        assert any("GATE_KIND_MISMATCH" in r for r in verdict.reasons)

    defaults = suite.model_copy(update={"gates": []})
    full = [GateCaseResult(case_id=g.case_id, kind=g.kind, passed=True)
            for g in defaults.effective_gates()]
    assert len(full) == 7
    explicit = defaults.model_copy(update={"gates": defaults.effective_gates()})
    assert defaults.compute_digest() == explicit.compute_digest()

    def with_defaults(receipt: ReceiptV1, cases: list[GateCaseResult]) -> ReceiptV1:
        return receipt.model_copy(update={
            "suite_digest": defaults.compute_digest(),
            "gates": GateSuiteResult(passed=True, cases=cases),
        })

    baseline = with_defaults(inc_ok, full)
    for cases, expected in ((full[:1], VerdictStatus.REJECTED), (full, VerdictStatus.ACCEPTED)):
        verdict = evaluate_verdict(
            with_defaults(cand_ok, cases), incumbent=baseline, policy=strict_pol,
            trusted_suite=defaults,
        )
        assert verdict.status == expected, verdict.reasons
        if cases != full:
            assert any("MISSING_REQUIRED_GATE" in r for r in verdict.reasons)

    # 3. R31(a): Missing g1 (cases=[], passed=True -> PASS 0/0) -> REJECTED!
    cand_empty = _mk_r31("v2-empty", cand_sc, GateSuiteResult(passed=True, cases=[], failed_case_ids=[]))
    cand_empty_p = tmp_path / "cand_empty.json"
    save_receipt(cand_empty, cand_empty_p)
    res_empty = cli.invoke(
        app,
        [
            "compare",
            str(cand_empty_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_empty.exit_code == 1, res_empty.output
    assert "REJECTED" in res_empty.output
    assert "MISSING_REQUIRED_GATE" in res_empty.output
    assert "EMPTY_GATE_EVIDENCE" in res_empty.output
    assert "Gates**: FAIL (0/0)" in res_empty.output

    # 4. R31(b): Contradictory cases=[], failed_case_ids=["g1"], passed=True -> REJECTED!
    cand_contra = _mk_r31(
        "v2-contra", cand_sc, GateSuiteResult(passed=True, cases=[], failed_case_ids=["g1"])
    )
    cand_contra_p = tmp_path / "cand_contra.json"
    save_receipt(cand_contra, cand_contra_p)
    res_contra = cli.invoke(
        app,
        [
            "compare",
            str(cand_contra_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_contra.exit_code == 1, res_contra.output
    assert "REJECTED" in res_contra.output
    assert "CONTRADICTORY_GATE_SUMMARY" in res_contra.output

    # 5. Contradictory failed_case_ids disagreeing with cases -> REJECTED!
    cand_contra2 = _mk_r31(
        "v2-contra2", cand_sc, GateSuiteResult(passed=True, cases=[g1_fail], failed_case_ids=[])
    )
    v_c2 = evaluate_verdict(cand_contra2, incumbent=inc_ok, policy=strict_pol, trusted_suite=suite)
    assert v_c2.status == VerdictStatus.REJECTED
    assert any("CONTRADICTORY_GATE_SUMMARY" in r for r in v_c2.reasons)

    cand_contra3 = _mk_r31(
        "v2-contra3", cand_sc, GateSuiteResult(passed=False, cases=[g1_pass], failed_case_ids=["g1"])
    )
    v_c3 = evaluate_verdict(cand_contra3, incumbent=inc_ok, policy=strict_pol, trusted_suite=suite)
    assert v_c3.status == VerdictStatus.REJECTED
    assert any("CONTRADICTORY_GATE_SUMMARY" in r for r in v_c3.reasons)

    # 6. Duplicate g1 in gates.cases -> DUPLICATE_GATE_RESULT -> REJECTED!
    cand_dup = _mk_r31(
        "v2-dup", cand_sc, GateSuiteResult(passed=True, cases=[g1_pass, g1_pass], failed_case_ids=[])
    )
    cand_dup_p = tmp_path / "cand_dup.json"
    save_receipt(cand_dup, cand_dup_p)
    res_dup = cli.invoke(
        app,
        [
            "compare",
            str(cand_dup_p),
            "--incumbent",
            str(inc_p),
            "--suite",
            str(suite_p),
            "--strict-evidence",
            "--require-trusted-suite",
        ],
    )
    assert res_dup.exit_code == 1, res_dup.output
    assert "REJECTED" in res_dup.output
    assert "DUPLICATE_GATE_RESULT" in res_dup.output

    # 7. Runtime gate_config gates required on trusted_suite -> missing fails, all present passes
    rt_digest = suite_rt.compute_digest()
    all_rt_cases = [
        g1_pass,
        GateCaseResult(case_id="health_generate_probe", kind="health_generate_probe", passed=True),
        GateCaseResult(
            case_id="zero_runtime_recompilations", kind="zero_runtime_recompilations", passed=True
        ),
        GateCaseResult(case_id="kv_checksum_parity", kind="kv_checksum_parity", passed=True),
    ]
    inc_rt = inc_ok.model_copy(
        update={
            "suite_digest": rt_digest,
            "gates": GateSuiteResult(passed=True, cases=all_rt_cases, failed_case_ids=[]),
        }
    )
    cand_rt_missing = cand_ok.model_copy(
        update={
            "suite_digest": rt_digest,
            "gates": GateSuiteResult(passed=True, cases=[g1_pass], failed_case_ids=[]),
        }
    )
    v_rt_miss = evaluate_verdict(
        cand_rt_missing, incumbent=inc_rt, policy=strict_pol, trusted_suite=suite_rt
    )
    assert v_rt_miss.status == VerdictStatus.REJECTED
    assert any(
        "MISSING_REQUIRED_GATE" in r and "zero_runtime_recompilations" in r
        for r in v_rt_miss.reasons
    )
    cand_rt_ok = cand_ok.model_copy(
        update={
            "suite_digest": rt_digest,
            "gates": GateSuiteResult(passed=True, cases=all_rt_cases, failed_case_ids=[]),
        }
    )
    v_rt_ok = evaluate_verdict(
        cand_rt_ok, incumbent=inc_rt, policy=strict_pol, trusted_suite=suite_rt
    )
    assert v_rt_ok.status == VerdictStatus.ACCEPTED, v_rt_ok.reasons

    # 8. Strict mode without trusted_suite still rejects empty gates (PASS 0/0)
    v_strict_empty = evaluate_verdict(
        cand_empty, incumbent=inc_ok, policy=RegressionPolicy(strict_evidence=True)
    )
    assert v_strict_empty.status == VerdictStatus.REJECTED
    assert any("EMPTY_GATE_EVIDENCE" in r for r in v_strict_empty.reasons)

    # 9. Non-strict legacy control (cases=[], passed=True, no trusted_suite) stays backward-compatible
    legacy_inc = _mk_r31("v1-leg", inc_sc, GateSuiteResult(passed=True, cases=[], failed_case_ids=[]))
    legacy_cand = _mk_r31("v2-leg", cand_sc, GateSuiteResult(passed=True, cases=[], failed_case_ids=[]))
    v_leg = evaluate_verdict(legacy_cand, incumbent=legacy_inc, policy=RegressionPolicy())
    assert v_leg.status == VerdictStatus.ACCEPTED


def test_r33_irreversible_sticky_multiframe_sse_abort_and_error_events() -> None:
    """R33: irreversible sticky multi-frame SSE abort & top-level error handling matching Nebula 1:1."""
    slo = SloSpec(ttft_ms=1000.0)
    payload_box: dict[str, bytes] = {"body": b""}

    class MultiFrameSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload_box["body"])
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MultiFrameSSEHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-m")

        # 1. stop -> [DONE] (benign null error & null finish_reason first) -> ok=True, 100%
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"hi "},"finish_reason":null}],"error":null}\n\n'
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        r1 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r1.ok is True and r1.stream_aborted is False and r1.finish_reason == "stop"
        assert compute_goodput_summary([r1], wall_s=max(1e-4, r1.wall_s), slo=slo).slo_pass_rate == 1.0

        # 2. abort -> [DONE] -> ok=False, 0%
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"hi "},"finish_reason":"abort"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
            b"data: [DONE]\n\n"
        )
        r2 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r2.ok is False and r2.stream_aborted is True and r2.finish_reason == "abort"
        assert compute_goodput_summary([r2], wall_s=max(1e-4, r2.wall_s), slo=slo).slo_pass_rate == 0.0

        # 3. stop -> EOF (no [DONE]) -> ok=False, 0%
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"hi "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
        )
        r3 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r3.ok is False and r3.stream_aborted is True and r3.stream_done is False
        assert compute_goodput_summary([r3], wall_s=max(1e-4, r3.wall_s), slo=slo).slo_pass_rate == 0.0

        # 4. R33 exact repro: abort -> stop -> [DONE] MUST remain aborted (irreversible sticky!)
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"hi "},"finish_reason":"abort"}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        r4 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r4.ok is False
        assert r4.stream_aborted is True
        assert r4.stream_done is True
        assert r4.finish_reason == "abort"
        assert "abort" in r4.error.lower()
        assert compute_goodput_summary([r4], wall_s=max(1e-4, r4.wall_s), slo=slo).slo_pass_rate == 0.0

        # 5. R33 exact repro: stop -> {"error": {"message": "oom"}} -> [DONE] MUST fail!
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"hi "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            b'data: {"error":{"message":"oom"}}\n\n'
            b"data: [DONE]\n\n"
        )
        r5 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r5.ok is False
        assert r5.stream_aborted is True
        assert r5.stream_done is True
        assert "oom" in r5.error.lower()
        assert compute_goodput_summary([r5], wall_s=max(1e-4, r5.wall_s), slo=slo).slo_pass_rate == 0.0

        # 6. SSE `event: error` frame followed by normal chunk & [DONE] MUST remain failed!
        payload_box["body"] = (
            b"event: error\n"
            b'data: {"message":"upstream cuda error"}\n\n'
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
            b"data: [DONE]\n\n"
        )
        r6 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r6.ok is False
        assert r6.stream_aborted is True
        assert "error" in r6.error.lower()
        assert compute_goodput_summary([r6], wall_s=max(1e-4, r6.wall_s), slo=slo).slo_pass_rate == 0.0

        # 7. JSON type="response.failed" & SSE event: response.incomplete -> ok=False
        for body in (
            (
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
                b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n'
                b"data: [DONE]\n\n"
            ),
            (
                b"event: response.incomplete\n"
                b'data: {"reason":"max_output_tokens"}\n\n'
                b"data: [DONE]\n\n"
            ),
        ):
            payload_box["body"] = body
            r_ev = client.chat_completion("hi", max_tokens=4, stream=True)
            assert r_ev.ok is False and r_ev.stream_aborted is True

        # 8. delta.stop_reason="cancelled" or secondary choice finish_reason="timeout" -> sticky abort!
        payload_box["body"] = (
            b'data: {"choices":[{"delta":{"content":"a","stop_reason":"cancelled"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        r8 = client.chat_completion("hi", max_tokens=4, stream=True)
        assert r8.ok is False and r8.stream_aborted is True and r8.finish_reason == "cancelled"
    finally:
        srv.shutdown()
