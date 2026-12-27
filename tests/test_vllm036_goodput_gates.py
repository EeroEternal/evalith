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
from evalith.compare import evaluate_verdict, load_receipt, render_markdown_report, save_receipt
from evalith.gates import (
    check_health_generate_probe,
    check_kv_checksum_parity,
    check_zero_runtime_recompilations,
)
from evalith.runner import (
    CalibratedPromptBuilder,
    aggregate_goodput_summaries,
    aggregate_scenario_metrics,
    compute_effective_concurrency,
    compute_goodput_summary,
    probe_render_fingerprint,
    run_suite_scenarios,
)
from evalith.schema import (
    EngineFingerprint,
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
    first_token_ts: float | None = None,
    last_token_ts: float | None = None,
) -> ChatCompletionResult:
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
        sse_chunk_count=len(sse_gap_ms) + 1 if sse_gap_ms is not None else 3,
        wall_s=wall_s,
        first_token_ts=first_token_ts,
        last_token_ts=last_token_ts,
    )


def _mk_scenario(
    sid: str = "s1",
    *,
    tps: float = 200.0,
    ttft: float = 500.0,
    tpot: float = 20.0,
    itl_p99: float = 35.0,
    sse_gap_p99: float | None = None,
    goodput: GoodputSummary | None = None,
    eff_conc_mean: float | None = None,
    eff_conc_max: int | None = None,
) -> ScenarioMetrics:
    return ScenarioMetrics(
        scenario_id=sid,
        title=f"Scenario {sid}",
        num_requests=8,
        completed_requests=8,
        avg_input_tokens=1024.0,
        avg_cached_tokens=0.0,
        total_output_tokens=2048,
        ttft_mean_ms=ttft,
        ttft_p50_ms=ttft,
        ttft_p90_ms=ttft,
        ttft_p99_ms=ttft,
        tpot_mean_ms=tpot,
        tpot_p90_ms=tpot,
        tpot_p99_ms=tpot,
        itl_p99_ms=itl_p99,
        output_tps=tps,
        wall_s=10.0,
        completion_rate=1.0,
        sse_gap_p99_ms=sse_gap_p99,
        goodput=goodput,
        effective_concurrency_mean=eff_conc_mean,
        effective_concurrency_max=eff_conc_max,
    )


def _mk_receipt(
    version: str,
    scenarios: list[ScenarioMetrics],
    *,
    render_fingerprint: str | None = None,
    goodput: GoodputSummary | None = None,
    gate_ok: bool = True,
) -> ReceiptV1:
    return ReceiptV1(
        run_id=f"run-{version}",
        suite_id="test_suite",
        fingerprint=EngineFingerprint(
            engine="xengine",
            version=version,
            model="Qwen/Qwen3-32B",
            hardware="sm120",
            tp_size=2,
            render_fingerprint=render_fingerprint,
        ),
        gates=GateSuiteResult(passed=gate_ok, failed_case_ids=[] if gate_ok else ["g1"]),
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
        slo_pass_rate=0.75,
        total_requests=10,
        slo_passing_requests=8,
        ttft_violations=2,
    )

    inc = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0, goodput=inc_gp)])
    cand_win = _mk_receipt("v2", [_mk_scenario("s1", tps=220.0, goodput=cand_gp_win)])
    v_win = evaluate_verdict(cand_win, incumbent=inc)
    assert v_win.status == VerdictStatus.ACCEPTED
    assert v_win.weighted_goodput_gain_pct == 20.0
    assert v_win.deltas[0].vs_incumbent_goodput_qps_pct == 20.0

    # Candidate improved raw TPS (+10%) but regressed joint SLO Goodput (-25%) -> REJECTED!
    cand_reg = _mk_receipt("v2-reg", [_mk_scenario("s1", tps=220.0, goodput=cand_gp_reg)])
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
    assert compute_effective_concurrency([]) == (None, None)

    # Fully overlapping 7 streams over [0, 10]
    mean_full, max_full = compute_effective_concurrency([(0.0, 10.0)] * 7)
    assert mean_full == 7.0 and max_full == 7

    # Strictly serial with idle gaps -> active overlap is 1.0, not diluted below 1.0
    mean_ser, max_ser = compute_effective_concurrency([(0.0, 2.0), (5.0, 7.0), (10.0, 12.0)])
    assert mean_ser == 1.0 and max_ser == 1

    # Boundary-touching half-open intervals [0, 5) and [5, 10) must NOT double-count at t=5
    mean_adj, max_adj = compute_effective_concurrency([(0.0, 5.0), (5.0, 10.0)])
    assert mean_adj == 1.0 and max_adj == 1

    # ZW810E #133 trap: same client concurrency c=8, staggered vs aligned decode overlap
    staggered = [(i * 0.7, i * 0.7 + 1.0) for i in range(8)]  # total=8.0s over 5.9s -> ~1.356
    aligned = [(i * 0.02, i * 0.02 + 1.0) for i in range(8)]  # total=8.0s over 1.14s -> ~7.018
    mean_stag, max_stag = compute_effective_concurrency(staggered)
    mean_alig, max_alig = compute_effective_concurrency(aligned)
    assert mean_stag is not None and 1.3 <= mean_stag <= 1.5 and max_stag == 2
    assert mean_alig is not None and 6.8 <= mean_alig <= 7.2 and max_alig == 8

    # Degenerate point intervals (1-token responses)
    assert compute_effective_concurrency([(1.0, 1.0), (2.0, 2.0)]) == (1.0, 1)
    assert compute_effective_concurrency([(1.0, 1.0), (1.0, 1.0)]) == (2.0, 2)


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

    # Missing on either side -> NOT treated as mismatch (never fabricated)
    inc_none = _mk_receipt("v1", [_mk_scenario("s1", tps=200.0)], render_fingerprint=None)
    v_none = evaluate_verdict(cand_same, incumbent=inc_none)
    assert v_none.status == VerdictStatus.ACCEPTED
    assert v_none.render_fingerprint_mismatch is False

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
