"""Tests for Evalith v0.2.0 second-order analytics, logprob drift probes, and L0->L1->L2 funnel."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from typer.testing import CliRunner

from evalith.analyze import analyze_ledger, load_ledger, render_analysis_markdown
from evalith.cli import app
from evalith.client import OpenAIEndpointClient
from evalith.funnel import bootstrap_gain_ci, run_multi_fidelity_funnel
from evalith.logprob_probe import (
    capture_logprob_fingerprint,
    compare_logprob_fingerprints,
    load_logprob_fingerprint,
    save_logprob_fingerprint,
)
from evalith.schema import (
    ColdJitFinding,
    EngineFingerprint,
    GateCaseSpec,
    GateSuiteResult,
    ReceiptV1,
    ScenarioMetrics,
    ScenarioSpec,
    SuiteSpec,
    VerdictStatus,
)


def _start_logprob_mock_server(*, drifted: bool = False, slow_tps: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = req["messages"][0]["content"]
            stream = bool(req.get("stream", False))
            want_lp = bool(req.get("logprobs", False))
            max_tokens = int(req.get("max_tokens", 16))

            if not stream:
                reply = "1591" if "37 * 43" in prompt else "Paris"
                if drifted:
                    lp_content = [
                        {
                            "token": "wrong",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "wrong", "logprob": -0.05},
                                {"token": "1591", "logprob": -4.5},
                            ],
                        },
                        {
                            "token": "tok",
                            "logprob": -0.1,
                            "top_logprobs": [
                                {"token": "tok", "logprob": -0.1},
                                {"token": "ok", "logprob": -3.8},
                            ],
                        },
                    ]
                else:
                    lp_content = [
                        {
                            "token": "1591",
                            "logprob": -0.02,
                            "top_logprobs": [
                                {"token": "1591", "logprob": -0.02},
                                {"token": "wrong", "logprob": -5.0},
                            ],
                        },
                        {
                            "token": "ok",
                            "logprob": -0.04,
                            "top_logprobs": [
                                {"token": "ok", "logprob": -0.04},
                                {"token": "tok", "logprob": -4.2},
                            ],
                        },
                    ]
                choice = {"message": {"content": reply, "reasoning_content": ""}}
                if want_lp:
                    choice["logprobs"] = {"content": lp_content}
                body = json.dumps(
                    {
                        "choices": [choice],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 8},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if slow_tps:
                import time

                time.sleep(0.05)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                f'data: {json.dumps({"choices": [{"delta": {"content": "hi"}}]})}\n\n'.encode("utf-8")
            )
            self.wfile.write(
                f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": max_tokens}})}\n\n'.encode(
                    "utf-8"
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def test_logprob_fingerprint_detects_clean_and_drifted_distributions(tmp_path: Path) -> None:
    srv_ref, url_ref = _start_logprob_mock_server(drifted=False)
    srv_bad, url_bad = _start_logprob_mock_server(drifted=True)
    try:
        ref_client = OpenAIEndpointClient(url_ref, "qwen4")
        bad_client = OpenAIEndpointClient(url_bad, "qwen4")

        ref_fp = capture_logprob_fingerprint(ref_client, engine="zstep", version="bf16")
        fp_path = tmp_path / "ref_lp.json"
        save_logprob_fingerprint(ref_fp, fp_path)
        reloaded = load_logprob_fingerprint(fp_path)

        same = compare_logprob_fingerprints(ref_fp, reloaded)
        assert same.passed
        assert same.exact_top1_match_rate == 1.0
        assert same.mean_js_divergence == 0.0

        bad_fp = capture_logprob_fingerprint(bad_client, engine="zstep", version="bad-fp8")
        drift = compare_logprob_fingerprints(bad_fp, reloaded)
        assert not drift.passed
        assert drift.exact_top1_match_rate == 0.0
        assert drift.mean_js_divergence > 0.2
    finally:
        srv_ref.shutdown()
        srv_bad.shutdown()


def test_multi_fidelity_funnel_early_stops_and_computes_bootstrap_ci() -> None:
    ci_pos = bootstrap_gain_ci([1.20, 1.22, 1.19, 1.21], [1.0, 1.0, 1.0, 1.0], min_significant_pct=5.0)
    assert ci_pos.statistically_significant
    assert ci_pos.ci95_low_pct > 15.0

    ci_noise = bootstrap_gain_ci([0.98, 1.02, 0.99, 1.01], [1.0, 1.0, 1.0, 1.0], min_significant_pct=1.0)
    assert not ci_noise.statistically_significant

    srv, url = _start_logprob_mock_server(drifted=False)
    try:
        client = OpenAIEndpointClient(url, "qwen4")
        suite = SuiteSpec(
            suite_id="mini",
            gates=[
                GateCaseSpec(
                    case_id="math",
                    kind="greedy_exact",
                    prompt="Compute 37 * 43",
                    expected_substring="1591",
                )
            ],
            scenarios=[
                ScenarioSpec(scenario_id="s1", title="S1", input_tokens=64, output_tokens=16, concurrency=1),
                ScenarioSpec(scenario_id="s2", title="S2", input_tokens=64, output_tokens=16, concurrency=2),
            ],
        )
        fp = EngineFingerprint(engine="zstep", version="cand", model="qwen4", hardware="ppu-zw810e", tp_size=2)

        # L0 early stop
        r_l0 = run_multi_fidelity_funnel(client, suite, fp, run_id="f0", l0_micro_cmd="exit 1")
        assert r_l0.stopped_stage == "L0"
        assert r_l0.early_stopped
        assert r_l0.status == VerdictStatus.REJECTED

        # L1 early stop when incumbent is faster than probe
        fast_inc = ReceiptV1(
            run_id="inc",
            suite_id="mini",
            fingerprint=fp,
            gates=GateSuiteResult(passed=True),
            scenarios=[
                ScenarioMetrics(
                    scenario_id="s1",
                    title="S1",
                    num_requests=1,
                    completed_requests=1,
                    avg_input_tokens=64.0,
                    avg_cached_tokens=0.0,
                    total_output_tokens=16,
                    ttft_mean_ms=0.01,
                    ttft_p50_ms=0.01,
                    ttft_p90_ms=0.01,
                    ttft_p99_ms=0.01,
                    tpot_mean_ms=0.01,
                    tpot_p90_ms=0.01,
                    tpot_p99_ms=0.01,
                    itl_p99_ms=0.01,
                    output_tps=999999.0,
                    wall_s=round(16 / 999999.0, 6),
                    completion_rate=1.0,
                )
            ],
        )
        r_l1 = run_multi_fidelity_funnel(
            client,
            suite,
            fp,
            run_id="f1",
            l0_micro_cmd="true",
            l1_probe_ids=["s1"],
            incumbent=fast_inc,
        )
        assert r_l1.stopped_stage == "L1"
        assert r_l1.early_stopped
        assert r_l1.status == VerdictStatus.REJECTED

        # Full L2 pass with 2 repeats + Bootstrap CI
        slow_s1 = fast_inc.scenarios[0].model_copy(
            update={
                "output_tps": 10.0,
                "wall_s": 1.6,
                "ttft_mean_ms": 5000.0,
                "tpot_mean_ms": 500.0,
            }
        )
        slow_s2 = slow_s1.model_copy(
            update={
                "scenario_id": "s2",
                "title": "S2",
                "num_requests": 2,
                "completed_requests": 2,
                "total_output_tokens": 32,
                "output_tps": 10.0,
                "wall_s": 3.2,
            }
        )
        slow_inc = fast_inc.model_copy(update={"scenarios": [slow_s1, slow_s2]})
        r_l2 = run_multi_fidelity_funnel(
            client,
            suite,
            fp,
            run_id="f2",
            l0_micro_cmd="true",
            l1_probe_ids=["s1"],
            incumbent=slow_inc,
            l2_repeats=2,
        )
        assert r_l2.stopped_stage == "L2"
        assert not r_l2.early_stopped
        assert r_l2.status == VerdictStatus.ACCEPTED
        assert r_l2.bootstrap_tps_ci is not None
        assert r_l2.bootstrap_tps_ci.statistically_significant
    finally:
        srv.shutdown()


def _mk_rec(
    run_id: str,
    ts: str,
    engine: str,
    version: str,
    tp: int,
    metrics: list[tuple[str, float, float]],
    *,
    failed_gates: list[str] | None = None,
    cold_jit_sid: str | None = None,
) -> ReceiptV1:
    return ReceiptV1(
        run_id=run_id,
        created_at_utc=ts,
        suite_id="qwen4_plan1_plan2",
        fingerprint=EngineFingerprint(
            engine=engine,
            version=version,
            model="Qwen/Qwen4-35B-A3B",
            hardware="ppu-zw810e",
            tp_size=tp,
        ),
        gates=GateSuiteResult(
            passed=not bool(failed_gates),
            failed_case_ids=failed_gates or [],
        ),
        scenarios=[
            ScenarioMetrics(
                scenario_id=sid,
                title=sid,
                num_requests=16,
                completed_requests=16,
                avg_input_tokens=8192.0,
                avg_cached_tokens=0.0,
                total_output_tokens=16384,
                ttft_mean_ms=ttft,
                ttft_p50_ms=ttft,
                ttft_p90_ms=ttft,
                ttft_p99_ms=ttft,
                tpot_mean_ms=15.0,
                tpot_p90_ms=15.0,
                tpot_p99_ms=15.0,
                itl_p99_ms=15.0,
                output_tps=tps,
                wall_s=30.0,
                completion_rate=1.0,
            )
            for sid, tps, ttft in metrics
        ],
        cold_jit_findings=(
            [
                ColdJitFinding(
                    scenario_id=cold_jit_sid,
                    cold_ttft_ms=8941.0,
                    warm_ttft_ms=5126.0,
                    ratio=1.74,
                    message="cold JIT",
                )
            ]
            if cold_jit_sid
            else []
        ),
    )


def test_second_order_analyze_ledger_and_cli(tmp_path: Path) -> None:
    # Reproduce real v1.6.3 -> v1.6.4 regression, TP=2 -> TP=4 cold-JIT scaling anomaly,
    # vLLM regime map, and Neumann repeated-needle failure cluster.
    records = [
        _mk_rec("r1", "2026-12-09T10:00:00Z", "zstep", "v1.6.3", 4, [("p1_32k_c16", 308.6, 23495.0), ("p1_8k_c31", 750.5, 9646.0)]),
        _mk_rec("r2", "2026-12-10T04:00:00Z", "zstep", "v1.6.4", 4, [("p1_32k_c16", 264.7, 28192.0), ("p1_8k_c31", 1052.1, 9230.0)]),
        _mk_rec("r3", "2026-12-10T06:00:00Z", "zstep", "v1.6.5-rc", 2, [("p1_32k_c16", 373.1, 16970.8), ("p1_8k_c31", 977.9, 8004.8)]),
        _mk_rec("r4", "2026-12-10T07:00:00Z", "zstep", "v1.6.5-rc", 4, [("p1_32k_c16", 557.4, 10394.5), ("p1_8k_c31", 1219.1, 8941.8)], cold_jit_sid="p1_8k_c31"),
        _mk_rec("r5", "2026-12-10T07:30:00Z", "vllm", "0.34.1", 4, [("p1_32k_c16", 406.3, 16114.0), ("p1_8k_c31", 1219.8, 7371.0)]),
        _mk_rec("r6", "2026-12-10T05:00:00Z", "zstep", "neumann-exp", 2, [], failed_gates=["needle_4k_repeated_cold"]),
    ]
    ledger_p = tmp_path / "ledger.jsonl"
    ledger_p.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    loaded = load_ledger(ledger_p)
    assert len(loaded) == 6

    report = analyze_ledger(loaded, target_engine="zstep", competitor_engine="vllm")
    assert any(r.scenario_id == "p1_32k_c16" and r.prev_version == "v1.6.3" and r.curr_version == "v1.6.4" for r in report.longitudinal_regressions)
    assert any(a.scenario_id == "p1_8k_c31" and a.low_tp == 2 and a.high_tp == 4 for a in report.scaling_anomalies)
    assert any(c.signature == "gate:needle_4k_repeated_cold" for c in report.failure_clusters)
    assert any(c.signature == "cold_jit:p1_8k_c31" for c in report.failure_clusters)
    # p1_8k_c31 is CONTESTED vs vLLM while p1_32k_c16 is DOMINANT -> p1_8k_c31 ranks higher ROI!
    assert report.top_roi_targets[0].scenario_id == "p1_8k_c31"

    md = render_analysis_markdown(report)
    assert "Longitudinal Version Regressions" in md
    assert "Cross-TP Scaling Anomalies" in md

    runner = CliRunner()
    out_md = tmp_path / "analysis.md"
    cli_res = runner.invoke(app, ["analyze", str(ledger_p), "--markdown-out", str(out_md)])
    assert cli_res.exit_code == 0, cli_res.output
    assert out_md.is_file()
