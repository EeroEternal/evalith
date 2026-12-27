"""Unit and mock-HTTP integration tests for Evalith core (gates, runner, compare, privacy)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evalith.client import OpenAIEndpointClient
from evalith.compare import evaluate_verdict, load_receipt, render_markdown_report, save_receipt
from evalith.gates import run_gate_suite
from evalith.privacy import find_privacy_violations, sanitize_receipt, sanitize_text
from evalith.runner import CalibratedPromptBuilder, run_suite_scenarios
from evalith.schema import (
    EngineFingerprint,
    GateCaseSpec,
    GateSuiteResult,
    ReceiptV1,
    RegressionPolicy,
    ScenarioMetrics,
    ScenarioSpec,
    SuiteSpec,
    VerdictStatus,
)


class _MockOpenAIState:
    def __init__(self, *, fail_needle: bool = False, slow_first_batch: bool = False) -> None:
        self.fail_needle = fail_needle
        self.slow_first_batch = slow_first_batch
        self.seen_prefixes: set[str] = set()
        self.call_count = 0
        self.lock = threading.Lock()


def _start_mock_server(state: _MockOpenAIState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = req["messages"][0]["content"]
            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_tokens", 16))
            words = prompt.split()
            in_toks = max(16, int(len(words) * 1.1) + 24)
            prefix_key = " ".join(words[:40])

            with state.lock:
                state.call_count += 1
                idx = state.call_count
                cached = int(in_toks * 0.85) if prefix_key in state.seen_prefixes else 0
                state.seen_prefixes.add(prefix_key)

            if state.slow_first_batch and idx <= 2:
                time.sleep(0.08)
            else:
                time.sleep(0.005)

            reply = "ok"
            if "37 * 43" in prompt:
                reply = "1591"
            elif "capital of France" in prompt:
                reply = "Paris"
            elif "739184" in prompt:
                reply = "!!!!!" if state.fail_needle else "Passcode is 739184."
            elif "842917" in prompt:
                reply = "Key is 842917."
            elif "519283" in prompt:
                reply = "Cipher is 519283."

            if not stream:
                body = json.dumps(
                    {
                        "choices": [{"message": {"content": reply, "reasoning_content": ""}}],
                        "usage": {
                            "prompt_tokens": in_toks,
                            "completion_tokens": min(max_tokens, 8),
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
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
            n_out = min(max_tokens, 4)
            for i in range(n_out):
                chunk = {
                    "choices": [{"delta": {"content": f"t{i} "}}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            usage_chunk = {
                "choices": [],
                "usage": {
                    "prompt_tokens": in_toks,
                    "completion_tokens": max_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}"


def test_gates_pass_and_fail_stop_on_repeated_needle() -> None:
    srv, url = _start_mock_server(_MockOpenAIState(fail_needle=False))
    try:
        client = OpenAIEndpointClient(url, "mock-qwen4")
        assert client.check_health()
        specs = [
            GateCaseSpec(
                case_id="math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
            ),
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
                min_cached_tokens=100,
            ),
            GateCaseSpec(
                case_id="misalign",
                kind="misaligned_concurrent_apc",
                target_tokens=1200,
                expected_substring="519283",
                min_cached_tokens=100,
            ),
        ]
        res = run_gate_suite(client, specs)
        assert res.passed, res.cases
        assert len(res.cases) == 4
    finally:
        srv.shutdown()

    srv_bad, url_bad = _start_mock_server(_MockOpenAIState(fail_needle=True))
    try:
        client_bad = OpenAIEndpointClient(url_bad, "mock-qwen4")
        specs = [
            GateCaseSpec(
                case_id="rep_cold",
                kind="needle_repeated_cold",
                target_tokens=640,
                expected_substring="739184",
            ),
            GateCaseSpec(
                case_id="math",
                kind="greedy_exact",
                prompt="Compute 37 * 43",
                expected_substring="1591",
            ),
        ]
        res_bad = run_gate_suite(client_bad, specs, fail_fast=True)
        assert not res_bad.passed
        assert res_bad.failed_case_ids == ["rep_cold"]
        assert len(res_bad.cases) == 1
    finally:
        srv_bad.shutdown()


def test_runner_concurrency_rps_prefix_and_cold_jit() -> None:
    srv, url = _start_mock_server(_MockOpenAIState(slow_first_batch=True))
    try:
        client = OpenAIEndpointClient(url, "mock-qwen4")
        suite = SuiteSpec(
            suite_id="mock_suite",
            cold_jit_ratio_threshold=1.5,
            scenarios=[
                ScenarioSpec(
                    scenario_id="c2_jit",
                    title="Mock C2",
                    input_tokens=128,
                    output_tokens=16,
                    concurrency=2,
                    cold_jit_check=True,
                ),
                ScenarioSpec(
                    scenario_id="pfx_90",
                    title="Mock 90% APC",
                    input_tokens=512,
                    output_tokens=16,
                    prefix_hit_ratio=0.9,
                    concurrency=2,
                ),
                ScenarioSpec(
                    scenario_id="rps_fast",
                    title="Mock RPS",
                    input_tokens=64,
                    output_tokens=8,
                    concurrency=4,
                    num_requests=4,
                    arrival_rate_rps=40.0,
                ),
            ],
        )
        builder = CalibratedPromptBuilder.calibrate(client, sample_words=200)
        assert 0.5 <= builder.tokens_per_word <= 2.0
        metrics, jit = run_suite_scenarios(client, suite, run_nonce="test01", builder=builder)
        assert len(metrics) == 3
        assert metrics[0].completion_rate == 1.0
        assert metrics[1].avg_cached_tokens > 0
        assert metrics[2].num_requests == 4
        assert len(jit) == 1 and jit[0].scenario_id == "c2_jit"
    finally:
        srv.shutdown()


def _make_receipt(version: str, tps: float, ttft: float, tpot: float, *, gate_ok: bool = True) -> ReceiptV1:
    return ReceiptV1(
        run_id=f"run-{version}",
        suite_id="qwen4_plan1_plan2",
        fingerprint=EngineFingerprint(
            engine="zstep",
            version=version,
            model="Qwen/Qwen4-35B-A3B",
            hardware="ppu-zw810e",
            tp_size=2,
        ),
        gates=GateSuiteResult(
            passed=gate_ok,
            failed_case_ids=[] if gate_ok else ["needle_4k_repeated_cold"],
        ),
        scenarios=[
            ScenarioMetrics(
                scenario_id="p1_32k_0pct_c16",
                title="Plan1 32K / 0% / C16",
                num_requests=16,
                completed_requests=16,
                avg_input_tokens=32648.0,
                avg_cached_tokens=0.0,
                total_output_tokens=16384,
                ttft_mean_ms=ttft,
                ttft_p50_ms=ttft,
                ttft_p90_ms=ttft,
                ttft_p99_ms=ttft,
                tpot_mean_ms=tpot,
                tpot_p90_ms=tpot,
                tpot_p99_ms=tpot,
                itl_p99_ms=tpot,
                output_tps=tps,
                wall_s=round(16384 / tps, 4),
                completion_rate=1.0,
            )
        ],
    )


def test_verdict_accept_reject_and_privacy_scrub(tmp_path: Path) -> None:
    inc = _make_receipt("v1.6.4", tps=204.5, ttft=37833.0, tpot=39.91)
    cand_win = _make_receipt("v1.6.5", tps=373.1, ttft=16970.8, tpot=25.39)
    comp = _make_receipt("vllm-0.34", tps=316.3, ttft=20892.0, tpot=27.06)

    v_ok = evaluate_verdict(cand_win, incumbent=inc, competitor=comp)
    assert v_ok.status == VerdictStatus.ACCEPTED
    assert v_ok.weighted_tps_gain_pct is not None and v_ok.weighted_tps_gain_pct > 80.0

    # Gate failure must force REJECTED even if TPS is faster.
    cand_bad_gate = _make_receipt("bad-gate", tps=500.0, ttft=10000.0, tpot=15.0, gate_ok=False)
    v_gate = evaluate_verdict(cand_bad_gate, incumbent=inc)
    assert v_gate.status == VerdictStatus.REJECTED

    # Regression beyond threshold must force REJECTED.
    cand_reg = _make_receipt("regressed", tps=180.0, ttft=40000.0, tpot=42.0)
    v_reg = evaluate_verdict(cand_reg, incumbent=inc, policy=RegressionPolicy(max_tps_regression_pct=3.0))
    assert v_reg.status == VerdictStatus.REJECTED

    # Privacy scrubber redacts RFC1918 IP, internal registry, and host path.
    dirty = cand_win.model_copy(
        update={
            "notes": "ran on 10.255.0.42 with sshpass -p FakePass /data/models/ModelX and example.cr.aliyuncs.com/ns/img"
        }
    )
    assert len(find_privacy_violations(dirty.model_dump_json())) >= 4
    clean = sanitize_receipt(dirty)
    assert find_privacy_violations(clean.model_dump_json()) == []

    rec_path = tmp_path / "cand.json"
    ledger_path = tmp_path / "ledger.jsonl"
    save_receipt(dirty, rec_path, ledger_path=ledger_path)
    reloaded = load_receipt(rec_path)
    assert find_privacy_violations(reloaded.model_dump_json()) == []
    assert len(ledger_path.read_text(encoding="utf-8").splitlines()) == 1

    md = render_markdown_report(clean, v_ok, incumbent=inc, competitor=comp)
    assert "ACCEPTED" in md
    assert find_privacy_violations(sanitize_text(md)) == []
