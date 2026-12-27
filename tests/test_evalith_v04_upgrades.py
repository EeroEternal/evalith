"""Tests for Evalith v0.4.0 upgrades: telemetry sanity guard, ITL p99 gating, dual APC, teacher-forced logprobs."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from typer.testing import CliRunner

from evalith.analyze import analyze_ledger, load_ledger, render_analysis_markdown
from evalith.cli import app
from evalith.client import OpenAIEndpointClient
from evalith.compare import detect_telemetry_anomalies, evaluate_verdict, render_markdown_report
from evalith.gates import _build_long_needle_prefix, _build_repeated_needle_prefix, run_gate_suite
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    PromptLogprobTrace,
    capture_teacher_forced_logprob_fingerprint,
    compare_logprob_fingerprints,
    save_logprob_fingerprint,
)
from evalith.schema import (
    EngineFingerprint,
    GateCaseSpec,
    GateSuiteResult,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    VerdictStatus,
)


def _mk_scenario(
    sid: str,
    *,
    tps: float = 300.0,
    ttft: float = 1000.0,
    tpot: float = 10.0,
    itl_p99: float = 30.0,
    wall_s: float | None = None,
    num_req: int = 8,
    total_out: int = 4096,
) -> ScenarioMetrics:
    resolved_wall_s = wall_s if wall_s is not None else round(total_out / tps, 4)
    return ScenarioMetrics(
        scenario_id=sid,
        title=sid,
        num_requests=num_req,
        completed_requests=num_req,
        avg_input_tokens=2048.0,
        avg_cached_tokens=0.0,
        total_output_tokens=total_out,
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
        completion_rate=1.0,
    )


def _mk_receipt(engine: str, version: str, scenarios: list[ScenarioMetrics]) -> ReceiptV1:
    return ReceiptV1(
        run_id=f"{engine}-{version}",
        suite_id="qwen4_plan1_plan2",
        fingerprint=EngineFingerprint(
            engine=engine,
            version=version,
            model="Qwen/Qwen4-35B-A3B",
            hardware="ppu-zw810e",
            tp_size=2,
        ),
        gates=GateSuiteResult(passed=True),
        scenarios=scenarios,
    )


def test_telemetry_sanity_guard_and_itl_p99_gating() -> None:
    # 1. Broken candidate telemetry (tpot=0.0 over 3.5s) must be rejected.
    bad_cand = _mk_receipt(
        "zstep",
        "cand-bad-sse",
        [_mk_scenario("p2_2k_c1", tps=150.0, ttft=3517.0, tpot=0.0, itl_p99=0.0, wall_s=3.52, num_req=1, total_out=512)],
    )
    anoms = detect_telemetry_anomalies(bad_cand.scenarios)
    assert len(anoms) == 1 and anoms[0].code == "TPOT_NEAR_ZERO"
    v_bad = evaluate_verdict(bad_cand)
    assert v_bad.status == VerdictStatus.REJECTED
    assert any("telemetry anomaly" in r.lower() for r in v_bad.reasons)

    # 2. Competitor telemetry anomaly suppresses bogus TTFT% while preserving TPS%.
    good_cand = _mk_receipt(
        "zstep",
        "v1.6.5",
        [_mk_scenario("p2_2k_c1", tps=169.3, ttft=160.2, tpot=5.60, itl_p99=12.6, wall_s=3.02, num_req=1, total_out=512)],
    )
    bad_comp = _mk_receipt(
        "vllm",
        "0.34.1",
        [_mk_scenario("p2_2k_c1", tps=145.5, ttft=3517.0, tpot=0.0, itl_p99=0.0, wall_s=3.52, num_req=1, total_out=512)],
    )
    v_comp = evaluate_verdict(good_cand, competitor=bad_comp)
    assert v_comp.status == VerdictStatus.ACCEPTED
    assert len(v_comp.telemetry_anomalies) == 1
    assert v_comp.telemetry_anomalies[0].source == "competitor"
    assert v_comp.deltas[0].vs_competitor_ttft_pct is None
    assert v_comp.deltas[0].vs_competitor_tps_pct is not None and v_comp.deltas[0].vs_competitor_tps_pct > 15.0
    md = render_markdown_report(good_cand, v_comp, competitor=bad_comp)
    assert "Telemetry Anomalies" in md
    assert "ITL p99" in md

    # 3. ITL p99 relative regression gate rejects big decode stall (>=50ms floor) but ignores tiny jitter (<50ms).
    inc = _mk_receipt("zstep", "v1.6.4", [_mk_scenario("p1_32k_c16", tps=350.0, ttft=18000.0, tpot=24.0, itl_p99=400.0)])
    cand_stall = _mk_receipt("zstep", "v1.6.5-stall", [_mk_scenario("p1_32k_c16", tps=380.0, ttft=17500.0, tpot=23.5, itl_p99=950.0)])
    v_stall = evaluate_verdict(cand_stall, incumbent=inc)
    assert v_stall.status == VerdictStatus.REJECTED
    assert any("ITL p99 regressed" in r for r in v_stall.reasons)

    # Tiny jitter below 50ms noise floor (12ms -> 18ms, +50%) must NOT reject.
    inc_fast = _mk_receipt("zstep", "v1.6.4", [_mk_scenario("p2_c1", tps=180.0, ttft=160.0, tpot=5.0, itl_p99=12.0)])
    cand_fast = _mk_receipt("zstep", "v1.6.5", [_mk_scenario("p2_c1", tps=200.0, ttft=155.0, tpot=4.8, itl_p99=18.0)])
    assert evaluate_verdict(cand_fast, incumbent=inc_fast).status == VerdictStatus.ACCEPTED

    # Hard absolute ITL p99 cap rejects even without incumbent.
    v_cap = evaluate_verdict(cand_stall, policy=RegressionPolicy(max_itl_p99_absolute_ms=500.0))
    assert v_cap.status == VerdictStatus.REJECTED
    assert any("exceeds cap" in r for r in v_cap.reasons)


def test_analyze_surfaces_real_baseline_stalls_and_vllm_telemetry_anomalies() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    tp2_dir = repo_root / "baselines" / "ppu-zw810e" / "qwen4-35b-a3b" / "tp2"
    receipts = load_ledger(tp2_dir)
    report = analyze_ledger(receipts, target_engine="zstep", competitor_engine="vllm")
    assert any(a.code == "TPOT_NEAR_ZERO" for a in report.telemetry_anomalies)
    assert any(s.scenario_id == "p1_32k_0pct_c16" and s.severity == "CRITICAL" for s in report.decode_stall_alerts)
    md = render_analysis_markdown(report)
    assert "High-Tail Decode Stall Alerts" in md
    assert "1018.5 ms" in md


def test_neutral_needle_prompts_and_dual_apc_telemetry() -> None:
    rep_prefix = _build_repeated_needle_prefix(1000, "739184")
    long_prefix = _build_long_needle_prefix(4000, "842917")
    for forbidden in ("SECRET CODE", "CRITICAL OVERRIDE", "CONFIDENTIAL TOKEN", "reactor"):
        assert forbidden not in rep_prefix
        assert forbidden not in long_prefix

    # Mock server that simulates real APC latency speedup (0.40s -> 0.08s) without reporting cached_tokens.
    seen: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = req["messages"][0]["content"]
            key = prompt[:200]
            if key in seen:
                time.sleep(0.06)
            else:
                seen.add(key)
                time.sleep(0.35)
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "739184", "reasoning_content": ""}}],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "mock-vllm")
        specs = [
            GateCaseSpec(
                case_id="rep_cold",
                kind="needle_repeated_cold",
                target_tokens=640,
                expected_substring="739184",
            ),
            GateCaseSpec(
                case_id="rep_warm",
                kind="needle_repeated_warm_apc",
                target_tokens=640,
                expected_substring="739184",
                min_cached_tokens=512,
            ),
        ]
        # Strict mode rejects with explicit APC_TELEMETRY_UNREPORTED diagnostic.
        seen.clear()
        strict_res = run_gate_suite(client, specs, allow_inferred_apc=False)
        assert not strict_res.passed
        assert strict_res.cases[1].apc_telemetry_status == "inferred_speedup"
        assert "APC_TELEMETRY_UNREPORTED" in strict_res.cases[1].reason

        # Opt-in competitor mode accepts verified warm/cold speedup.
        seen.clear()
        inferred_res = run_gate_suite(client, specs, allow_inferred_apc=True)
        assert inferred_res.passed
        assert inferred_res.cases[1].apc_telemetry_status == "inferred_speedup"
    finally:
        srv.shutdown()


def test_cascading_drift_detection_and_teacher_forced_logprob_replay(tmp_path: Path) -> None:
    # Free-running trace with one tiny fork at step 1 causing cascading suffix KL explosion.
    ref_fp = LogprobFingerprintV1(
        model="qwen4",
        engine="vllm",
        version="bf16",
        traces=[
            PromptLogprobTrace(
                prompt_id="arith",
                prompt_text="Compute 37 * 43",
                tokens=["A", "B", "C", "D"],
                top_logprobs=[
                    {"A": -0.01, "X": -5.0},
                    {"B": -0.68, "B2": -0.71},
                    {"C": -0.01, "Z": -5.0},
                    {"D": -0.01, "W": -5.0},
                ],
            )
        ],
    )
    forked_fp = LogprobFingerprintV1(
        model="qwen4",
        engine="zstep",
        version="bf16",
        traces=[
            PromptLogprobTrace(
                prompt_id="arith",
                prompt_text="Compute 37 * 43",
                tokens=["A", "B2", "Q", "R"],
                top_logprobs=[
                    {"A": -0.01, "X": -5.0},
                    {"B2": -0.68, "B": -0.71},
                    {"Q": -0.01, "U": -5.0},
                    {"R": -0.01, "V": -5.0},
                ],
            )
        ],
    )
    drift = compare_logprob_fingerprints(forked_fp, ref_fp)
    assert not drift.passed
    assert drift.cascading_drift_detected
    assert drift.prefix_aligned_tokens == 2
    assert drift.prefix_max_token_kl < 0.05
    assert "teacher-forced" in drift.reason

    # Offline CLI comparison works without --endpoint.
    cand_p = tmp_path / "cand_lp.json"
    ref_p = tmp_path / "ref_lp.json"
    save_logprob_fingerprint(forked_fp, cand_p)
    save_logprob_fingerprint(ref_fp, ref_p)
    cli_res = CliRunner().invoke(app, ["logprob-probe", "--candidate", str(cand_p), "--reference", str(ref_p)])
    assert cli_res.exit_code == 1
    assert "cascading_drift_detected" in cli_res.output

    # Online teacher-forced replay sends continue_final_message=True and recovers exact match.
    recorded_payloads: list[dict] = []
    step_lookup = {
        "": ("A", {"A": -0.01, "X": -5.0}),
        "A": ("B", {"B": -0.68, "B2": -0.71}),
        "AB": ("C", {"C": -0.01, "Z": -5.0}),
        "ABC": ("D", {"D": -0.01, "W": -5.0}),
    }

    class TFHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded_payloads.append(req)
            msgs = req["messages"]
            prefix = msgs[1]["content"] if len(msgs) > 1 else ""
            tok, lp_map = step_lookup[prefix]
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": tok},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": tok,
                                        "logprob": lp_map[tok],
                                        "top_logprobs": [
                                            {"token": k, "logprob": v} for k, v in lp_map.items()
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 1},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), TFHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = OpenAIEndpointClient(f"http://127.0.0.1:{srv.server_address[1]}", "qwen4")
        tf_fp = capture_teacher_forced_logprob_fingerprint(client, ref_fp, engine="zstep", version="bf16")
        assert tf_fp.mode == "teacher_forced"
        assert len(recorded_payloads) == 4
        assert recorded_payloads[1].get("continue_final_message") is True
        assert recorded_payloads[1]["messages"][1]["content"] == "A"
        tf_drift = compare_logprob_fingerprints(tf_fp, ref_fp)
        assert tf_drift.passed
        assert tf_drift.mode == "teacher_forced"
        assert not tf_drift.cascading_drift_detected
        assert tf_drift.exact_top1_match_rate == 1.0
    finally:
        srv.shutdown()
