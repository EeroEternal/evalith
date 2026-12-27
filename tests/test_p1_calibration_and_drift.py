"""Tests for Evalith P1: c=1 vs c=N noise calibration, bit-exact scheduling gate, and baseline drift."""

from __future__ import annotations

import math
from typing import Any

from evalith.compare import detect_receipt_baseline_drift, detect_systematic_baseline_drift
from evalith.logprob_probe import (
    LogprobFingerprintV1,
    PromptLogprobTrace,
    calibrate_incumbent_noise_floor,
    compare_logprob_fingerprints,
    compute_noise_calibration,
    is_control_plane_only_change,
)
from evalith.schema import (
    EngineFingerprint,
    GateSuiteResult,
    ReceiptV1,
    ScenarioMetrics,
)


def _fp(
    tokens: list[str],
    top_lps: list[dict[str, float]],
    *,
    mode: str = "teacher_forced",
    noise_calibration=None,
) -> LogprobFingerprintV1:
    return LogprobFingerprintV1(
        mode=mode,
        model="Qwen/Qwen4-35B-A3B",
        engine="zstep",
        version="test",
        traces=[
            PromptLogprobTrace(
                prompt_id="arith",
                prompt_text="Compute 37 * 43 + 19.",
                tokens=tokens,
                top_logprobs=top_lps,
            )
        ],
        noise_calibration=noise_calibration,
    )


def _receipt(run_id: str, tps_short: float, tps_long: float) -> ReceiptV1:
    return ReceiptV1(
        run_id=run_id,
        suite_id="test_suite",
        fingerprint=EngineFingerprint(
            engine="zstep",
            version=run_id,
            model="Qwen/Qwen4-35B-A3B",
            hardware="sm120-6000d",
            tp_size=1,
        ),
        gates=GateSuiteResult(passed=True),
        scenarios=[
            ScenarioMetrics(
                scenario_id="s_short",
                title="Short",
                num_requests=8,
                completed_requests=8,
                avg_input_tokens=512.0,
                avg_cached_tokens=0.0,
                total_output_tokens=1024,
                ttft_mean_ms=80.0,
                ttft_p50_ms=80.0,
                ttft_p90_ms=90.0,
                ttft_p99_ms=95.0,
                tpot_mean_ms=5.0,
                tpot_p90_ms=6.0,
                tpot_p99_ms=7.0,
                itl_p99_ms=12.0,
                output_tps=tps_short,
                wall_s=1024 / tps_short,
                completion_rate=1.0,
            ),
            ScenarioMetrics(
                scenario_id="s_long",
                title="Long",
                num_requests=4,
                completed_requests=4,
                avg_input_tokens=8192.0,
                avg_cached_tokens=0.0,
                total_output_tokens=512,
                ttft_mean_ms=400.0,
                ttft_p50_ms=400.0,
                ttft_p90_ms=420.0,
                ttft_p99_ms=430.0,
                tpot_mean_ms=8.0,
                tpot_p90_ms=9.0,
                tpot_p99_ms=10.0,
                itl_p99_ms=18.0,
                output_tps=tps_long,
                wall_s=512 / tps_long,
                completion_rate=1.0,
            ),
        ],
    )


def test_noise_calibration_adapts_bounds_for_quantized_vs_bf16() -> None:
    ref_c1 = _fp(
        ["1", "6", "1", "0"],
        [
            {"1": math.log(0.90), "2": math.log(0.10)},
            {"6": math.log(0.88), "5": math.log(0.12)},
            {"1": math.log(0.92), "0": math.log(0.08)},
            {"0": math.log(0.85), "9": math.log(0.15)},
        ],
    )
    # Identical c=6 (deterministic BF16) keeps canonical safety floors.
    cal_det = compute_noise_calibration(ref_c1, ref_c1, calibration_concurrency=6)
    assert cal_det.baseline_mean_prob_diff == 0.0
    assert cal_det.tol_mean_prob_diff == 0.025
    assert cal_det.tol_p95_prob_diff == 0.095
    assert cal_det.tol_weighted_kl == 0.025

    # Higher batch reduction noise (e.g., MXFP4 c=6): ~0.03 prob shift on incumbent itself.
    noisy_c6 = _fp(
        ["1", "6", "1", "0"],
        [
            {"1": math.log(0.87), "2": math.log(0.13)},
            {"6": math.log(0.85), "5": math.log(0.15)},
            {"1": math.log(0.89), "0": math.log(0.11)},
            {"0": math.log(0.82), "9": math.log(0.18)},
        ],
    )
    cal_q = compute_noise_calibration(ref_c1, noisy_c6, calibration_concurrency=6)
    assert cal_q.baseline_mean_prob_diff > 0.025
    assert cal_q.tol_mean_prob_diff > 0.08
    assert cal_q.tol_weighted_kl > 0.05

    ref_with_cal = ref_c1.model_copy(update={"noise_calibration": cal_q})

    # Candidate within calibrated hardware noise band passes.
    cand_ok = _fp(
        ["1", "6", "1", "0"],
        [
            {"1": math.log(0.86), "2": math.log(0.14)},
            {"6": math.log(0.84), "5": math.log(0.16)},
            {"1": math.log(0.88), "0": math.log(0.12)},
            {"0": math.log(0.81), "9": math.log(0.19)},
        ],
    )
    res_ok = compare_logprob_fingerprints(cand_ok, ref_with_cal)
    assert res_ok.passed
    assert res_ok.calibration is not None

    # Candidate with true numerical degradation fails calibrated gate.
    cand_bad = _fp(
        ["1", "6", "1", "0"],
        [
            {"1": math.log(0.60), "2": math.log(0.40)},
            {"6": math.log(0.55), "5": math.log(0.45)},
            {"1": math.log(0.62), "0": math.log(0.38)},
            {"0": math.log(0.50), "9": math.log(0.50)},
        ],
    )
    res_bad = compare_logprob_fingerprints(cand_bad, ref_with_cal)
    assert not res_bad.passed
    assert "mean_prob_diff" in res_bad.reason or "mean_weighted_kl" in res_bad.reason


def test_control_plane_edits_enforce_strict_bit_exact_gate() -> None:
    assert is_control_plane_only_change(["crates/zs-scheduler/src/serve_loop.rs"])
    assert is_control_plane_only_change(
        ["crates/xe-kv/src/prefix_cache.rs", "worker/xengine_worker/runtime_loop.py"]
    )
    assert not is_control_plane_only_change(["worker/zstep_worker/models/qwen4_sm120.py"])
    assert not is_control_plane_only_change(
        ["crates/zs-scheduler/src/serve_loop.rs", "worker/zstep_worker/kernels_sm120/qwen4_ops.py"]
    )
    assert not is_control_plane_only_change([])

    ref = _fp(
        ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
        [{"A": -0.05, "X": -3.0}] * 9 + [{"J": -0.68, "X": -0.71}],
    )
    # 9/10 tokens match with a tiny ULP near-tie flip at pos 9 (KL < 0.01): passes kernel gate,
    # MUST FAIL control-plane bit-exact gate!
    flipped = _fp(
        ["A", "B", "C", "D", "E", "F", "G", "H", "I", "X"],
        [{"A": -0.05, "X": -3.0}] * 9 + [{"X": -0.68, "J": -0.71}],
    )
    relaxed = compare_logprob_fingerprints(
        flipped, ref, changed_files=["worker/zstep_worker/models/qwen4_sm120.py"]
    )
    assert not relaxed.require_bit_exact
    assert relaxed.passed

    strict = compare_logprob_fingerprints(
        flipped, ref, changed_files=["crates/zs-scheduler/src/serve_loop.rs"]
    )
    assert strict.require_bit_exact
    assert not strict.bit_exact_matched
    assert not strict.passed
    assert "bit_exact_required_for_control_plane_edit" in strict.reason
    assert "pos=9" in strict.reason

    exact = compare_logprob_fingerprints(
        ref, ref, changed_files=["crates/zs-scheduler/src/serve_loop.rs"]
    )
    assert exact.require_bit_exact
    assert exact.bit_exact_matched
    assert exact.passed


def test_detect_systematic_baseline_drift_and_receipt_wrapper() -> None:
    # 4 tightly clustered rejected runs (-2.5% to -3.2%) below an optimistic outlier baseline (1000.0).
    drifted_hist = [
        {"round": 1, "verdict": "reject", "measured_primary": 972.0},
        {"round": 2, "verdict": "reject", "measured_primary": 969.0},
        {"round": 3, "verdict": "reject", "measured_primary": 975.0},
        {"round": 4, "verdict": "reject", "measured_primary": 970.5},
    ]
    res = detect_systematic_baseline_drift(drifted_hist, accepted_val=1000.0, direction="max")
    assert res.drift_suspected
    assert res.recommended_action == "recalibrate_incumbent"
    assert res.sample_count == 4
    assert res.cluster_spread_pct <= 2.2

    # High-variance bad patches must NOT falsely trigger baseline recalibration.
    noisy_hist = [
        {"round": 1, "verdict": "reject", "measured_primary": 992.0},
        {"round": 2, "verdict": "reject", "measured_primary": 945.0},
        {"round": 3, "verdict": "reject", "measured_primary": 985.0},
        {"round": 4, "verdict": "reject", "measured_primary": 950.0},
    ]
    res_noisy = detect_systematic_baseline_drift(noisy_hist, accepted_val=1000.0, direction="max")
    assert not res_noisy.drift_suspected
    assert res_noisy.recommended_action == "none"

    # Latency (direction="min") drift: incumbent=10.0ms, 4 rejected runs clustered at ~10.3ms.
    lat_hist = [
        {"round": i, "verdict": "REJECTED", "measured_primary": v}
        for i, v in enumerate([10.30, 10.34, 10.28, 10.32], start=1)
    ]
    res_lat = detect_systematic_baseline_drift(lat_hist, accepted_val=10.0, direction="min")
    assert res_lat.drift_suspected
    assert res_lat.direction == "min"

    # Receipt-level wrapper detects drift directly from ReceiptV1 objects.
    inc = _receipt("inc", 1000.0, 500.0)
    rejs = [
        _receipt("r1", 970.0, 485.0),
        _receipt("r2", 973.0, 486.0),
        _receipt("r3", 968.0, 484.0),
        _receipt("r4", 971.0, 485.5),
    ]
    # A stale summary must not hide a drift in measured throughput.
    for receipt in rejs:
        for scenario in receipt.scenarios:
            scenario.output_tps = 1000.0
    rec_res = detect_receipt_baseline_drift(inc, rejs)
    assert rec_res.drift_suspected
    assert rec_res.recommended_action == "recalibrate_incumbent"


def test_calibrate_incumbent_noise_floor_executes_c1_and_cn() -> None:
    class _FakeResp:
        def __init__(self, tok: str, lp: dict[str, float]) -> None:
            self.ok = True
            self.error = ""
            self.tokens = [tok]
            self.token_logprobs = [lp]

    class _FakeClient:
        model = "Qwen/Qwen4-35B-A3B"

        def __init__(self) -> None:
            self.calls = 0

        def chat_completion_messages(self, messages: Any, **kwargs: Any) -> _FakeResp:
            del messages, kwargs
            self.calls += 1
            # Slight deterministic shift in second half (c=N pass) to simulate batch noise.
            if self.calls <= 2:
                return _FakeResp("1", {"1": math.log(0.90), "2": math.log(0.10)})
            return _FakeResp("1", {"1": math.log(0.88), "2": math.log(0.12)})

    ref = _fp(["1", "1"], [{"1": math.log(0.90), "2": math.log(0.10)}] * 2)
    client = _FakeClient()
    cal = calibrate_incumbent_noise_floor(
        client,
        ref,
        engine="zstep",
        version="v1.6.14",
        calibration_concurrency=4,
        max_steps=2,
    )
    assert client.calls == 4
    assert cal.calibration_concurrency == 4
    assert cal.baseline_mean_prob_diff > 0.015
    assert cal.tol_mean_prob_diff >= 0.025
