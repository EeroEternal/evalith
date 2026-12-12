"""High-sensitivity token logprob distribution fingerprinting, noise calibration, and drift detection."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evalith.client import OpenAIEndpointClient
from evalith.schema import LogprobDriftResult, NoiseCalibrationV1

DEFAULT_LOGPROB_PROMPTS: tuple[tuple[str, str], ...] = (
    ("arith", "Compute 37 * 43 + 19 step by step and give the final integer."),
    ("code", "Write a Python function `def fib(n: int) -> int` using iteration only."),
    ("factual", "List the five largest planets in the Solar System in descending order of diameter."),
    ("logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Explain briefly."),
)

_DEFAULT_PROMPT_MAP: dict[str, str] = dict(DEFAULT_LOGPROB_PROMPTS)

# Control-plane / scheduling paths where edits must preserve bit-exact greedy outputs
# (zero numerical ULP or quantization drift is permitted).
_CONTROL_PLANE_PREFIXES: tuple[str, ...] = (
    "crates/zs-scheduler/",
    "crates/zs-server/",
    "crates/zs-kv/",
    "crates/zs-shm/",
    "crates/zs-wire/",
    "crates/zs-tokenizer/",
    "crates/xe-scheduler/",
    "crates/xe-server/",
    "crates/xe-kv/",
    "crates/xe-shm/",
    "crates/xe-wire/",
    "crates/xe-tokenizer/",
)

_CONTROL_PLANE_BASENAMES: frozenset[str] = frozenset(
    {
        "runtime_loop.py",
        "runahead.py",
        "shm_bridge.py",
        "ep_placement.py",
        "env_config.py",
        "step_trace.py",
        "exec_audit.py",
        "policy_artifact.py",
        "numa_pin.py",
        "hot_reload.py",
    }
)


def is_control_plane_only_change(changed_files: Sequence[str]) -> bool:
    """Return True when every edited file belongs to host/scheduler/control-plane layers.

    Edits limited to scheduling, KV routing, HTTP serving, or SHM dispatch must not perturb
    floating-point kernel math and therefore require strict bit-exact greedy token parity.
    """
    normalized = [
        str(p).strip().replace("\\", "/").lstrip("./")
        for p in changed_files
        if str(p).strip()
    ]
    if not normalized:
        return False
    for path in normalized:
        if any(path.startswith(prefix) for prefix in _CONTROL_PLANE_PREFIXES):
            continue
        name = Path(path).name
        if name in _CONTROL_PLANE_BASENAMES and "/kernels" not in path and "/models/" not in path:
            continue
        return False
    return True


class PromptLogprobTrace(BaseModel):
    prompt_id: str
    prompt_text: str = ""
    tokens: list[str] = Field(default_factory=list)
    top_logprobs: list[dict[str, float]] = Field(default_factory=list)


class LogprobFingerprintV1(BaseModel):
    """Frozen token-level logprob distribution snapshot for candidate vs incumbent audit."""

    schema_version: Literal["evalith.logprob.v1"] = "evalith.logprob.v1"
    mode: Literal["free_running", "teacher_forced"] = "free_running"
    model: str
    engine: str = "unknown"
    version: str = "unknown"
    traces: list[PromptLogprobTrace] = Field(default_factory=list)
    noise_calibration: NoiseCalibrationV1 | None = None


def capture_logprob_fingerprint(
    client: OpenAIEndpointClient,
    *,
    engine: str = "unknown",
    version: str = "unknown",
    prompts: tuple[tuple[str, str], ...] = DEFAULT_LOGPROB_PROMPTS,
    max_tokens: int = 32,
    top_logprobs: int = 5,
) -> LogprobFingerprintV1:
    """Collect greedy top-K logprob traces across canonical probes (free-running)."""
    traces: list[PromptLogprobTrace] = []
    for pid, text in prompts:
        res = client.chat_completion(
            text,
            max_tokens=max_tokens,
            temperature=0.0,
            stream=False,
            logprobs=True,
            top_logprobs=top_logprobs,
        )
        if not res.ok:
            raise RuntimeError(f"Logprob probe {pid!r} failed: {res.error}")
        traces.append(
            PromptLogprobTrace(
                prompt_id=pid,
                prompt_text=text,
                tokens=list(res.tokens),
                top_logprobs=list(res.token_logprobs),
            )
        )
    return LogprobFingerprintV1(
        mode="free_running",
        model=client.model,
        engine=engine,
        version=version,
        traces=traces,
    )


def _capture_single_teacher_forced_trace(
    client: OpenAIEndpointClient,
    r_trace: PromptLogprobTrace,
    *,
    max_steps: int,
    top_logprobs: int,
) -> PromptLogprobTrace:
    prompt_text = r_trace.prompt_text or _DEFAULT_PROMPT_MAP.get(r_trace.prompt_id, "")
    if not prompt_text:
        raise ValueError(
            f"Reference trace {r_trace.prompt_id!r} lacks prompt_text and is not a built-in probe."
        )
    steps = min(max_steps, len(r_trace.tokens))
    cand_tokens: list[str] = []
    cand_lps: list[dict[str, float]] = []
    for idx in range(steps):
        prefix = "".join(r_trace.tokens[:idx])
        if idx == 0:
            res = client.chat_completion_messages(
                [{"role": "user", "content": prompt_text}],
                max_tokens=1,
                temperature=0.0,
                stream=False,
                logprobs=True,
                top_logprobs=top_logprobs,
            )
        else:
            res = client.chat_completion_messages(
                [
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": prefix},
                ],
                max_tokens=1,
                temperature=0.0,
                stream=False,
                logprobs=True,
                top_logprobs=top_logprobs,
                continue_final_message=True,
                add_generation_prompt=False,
            )
        if not res.ok:
            raise RuntimeError(
                f"Teacher-forced probe {r_trace.prompt_id!r} step {idx} failed: {res.error}"
            )
        if not res.token_logprobs:
            break
        cand_tokens.append(res.tokens[0] if res.tokens else "")
        cand_lps.append(res.token_logprobs[0])
    return PromptLogprobTrace(
        prompt_id=r_trace.prompt_id,
        prompt_text=prompt_text,
        tokens=cand_tokens,
        top_logprobs=cand_lps,
    )


def capture_teacher_forced_logprob_fingerprint(
    client: OpenAIEndpointClient,
    reference: LogprobFingerprintV1,
    *,
    engine: str = "unknown",
    version: str = "unknown",
    max_steps: int = 32,
    top_logprobs: int = 5,
    concurrency: int = 1,
) -> LogprobFingerprintV1:
    """Replay reference prefixes step-by-step (teacher-forced) to eliminate cascading suffix drift.

    When ``concurrency > 1``, dispatches prompt traces concurrently so batch-induced floating-point
    reduction noise can be measured for c=1 vs c=N self-calibration.
    """
    workers = max(1, int(concurrency))
    if workers == 1 or len(reference.traces) <= 1:
        traces = [
            _capture_single_teacher_forced_trace(
                client, r_trace, max_steps=max_steps, top_logprobs=top_logprobs
            )
            for r_trace in reference.traces
        ]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(reference.traces))) as pool:
            futures = [
                pool.submit(
                    _capture_single_teacher_forced_trace,
                    client,
                    r_trace,
                    max_steps=max_steps,
                    top_logprobs=top_logprobs,
                )
                for r_trace in reference.traces
            ]
            traces = [f.result() for f in futures]
    return LogprobFingerprintV1(
        mode="teacher_forced",
        model=client.model,
        engine=engine,
        version=version,
        traces=traces,
    )


def save_logprob_fingerprint(fp: LogprobFingerprintV1, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(fp.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_logprob_fingerprint(path: Path) -> LogprobFingerprintV1:
    return LogprobFingerprintV1.model_validate_json(path.read_text(encoding="utf-8"))


def _normalized_probs(logp_map: dict[str, float], keys: set[str], floor_lp: float = -20.0) -> dict[str, float]:
    raw = {k: math.exp(max(logp_map.get(k, floor_lp), floor_lp)) for k in keys}
    tot = sum(raw.values())
    if tot <= 0.0:
        u = 1.0 / max(len(keys), 1)
        return {k: u for k in keys}
    return {k: v / tot for k, v in raw.items()}


def _token_kl_and_js(
    cand_lp: dict[str, float],
    ref_lp: dict[str, float],
    *,
    ref_token: str = "",
) -> tuple[float, float, float, float, float]:
    """Return ``(kl_pq, js, mean_abs_lp_diff, top_prob_diff, weighted_kl)`` for one position."""
    keys = set(cand_lp.keys()) | set(ref_lp.keys())
    if not keys:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    p = _normalized_probs(cand_lp, keys)
    q = _normalized_probs(ref_lp, keys)
    eps = 1e-12
    kl_pq = sum(p[k] * math.log(max(p[k], eps) / max(q[k], eps)) for k in keys)
    m = {k: 0.5 * (p[k] + q[k]) for k in keys}
    js = 0.5 * sum(p[k] * math.log(max(p[k], eps) / max(m[k], eps)) for k in keys) + 0.5 * sum(
        q[k] * math.log(max(q[k], eps) / max(m[k], eps)) for k in keys
    )
    shared = set(cand_lp.keys()) & set(ref_lp.keys())
    abs_diff = (
        sum(abs(cand_lp[k] - ref_lp[k]) for k in shared) / len(shared) if shared else 20.0
    )

    anchor = ref_token if (ref_token and ref_token in ref_lp) else max(ref_lp, key=ref_lp.__getitem__)
    r_lp = max(-30.0, min(0.0, float(ref_lp[anchor])))
    c_lp = max(-30.0, min(0.0, float(cand_lp.get(anchor, -20.0))))
    p_ref = math.exp(r_lp)
    p_cand = math.exp(c_lp)
    prob_diff = abs(p_ref - p_cand)
    weighted_kl = p_ref * abs(r_lp - c_lp)
    return max(0.0, kl_pq), max(0.0, js), abs_diff, prob_diff, weighted_kl


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * pct))
    return ordered[idx]


def compute_noise_calibration(
    ref_c1: LogprobFingerprintV1,
    probe_cn: LogprobFingerprintV1,
    *,
    calibration_concurrency: int = 6,
) -> NoiseCalibrationV1:
    """Derive adaptive drift tolerances from c=1 vs c=N inherent reduction noise on the incumbent.

    Uses ``max(floor, 2.5 * baseline_noise + margin)`` across probability L1 diff, p95 prob diff,
    weighted KL, JS divergence, and peak token KL so BF16/FP8/MXFP4 and heterogeneous accelerators
    automatically calibrate their own lossless tolerance band.
    """
    ref_map = {t.prompt_id: t for t in ref_c1.traces}
    prob_diffs: list[float] = []
    w_kl_vals: list[float] = []
    js_vals: list[float] = []
    kl_vals: list[float] = []

    for c_trace in probe_cn.traces:
        r_trace = ref_map.get(c_trace.prompt_id)
        if r_trace is None:
            continue
        n = min(len(c_trace.top_logprobs), len(r_trace.top_logprobs))
        for i in range(n):
            r_tok = r_trace.tokens[i] if i < len(r_trace.tokens) else ""
            kl, js, _, p_diff, w_kl = _token_kl_and_js(
                c_trace.top_logprobs[i], r_trace.top_logprobs[i], ref_token=r_tok
            )
            kl_vals.append(kl)
            js_vals.append(js)
            prob_diffs.append(p_diff)
            w_kl_vals.append(w_kl)

    if not prob_diffs:
        return NoiseCalibrationV1(calibration_concurrency=max(2, int(calibration_concurrency)))

    cal_mean_p = sum(prob_diffs) / len(prob_diffs)
    cal_p95_p = _percentile(prob_diffs, 0.95)
    cal_w_kl = sum(w_kl_vals) / len(w_kl_vals)
    cal_mean_js = sum(js_vals) / len(js_vals)
    cal_peak_kl = max(kl_vals)

    return NoiseCalibrationV1(
        calibration_concurrency=max(2, int(calibration_concurrency)),
        baseline_mean_prob_diff=round(cal_mean_p, 6),
        baseline_p95_prob_diff=round(cal_p95_p, 6),
        baseline_weighted_kl=round(cal_w_kl, 6),
        baseline_mean_js=round(cal_mean_js, 6),
        baseline_max_token_kl=round(cal_peak_kl, 5),
        tol_mean_prob_diff=round(max(0.025, cal_mean_p * 2.5 + 0.010), 4),
        tol_p95_prob_diff=round(max(0.095, cal_p95_p * 2.5 + 0.025), 4),
        tol_weighted_kl=round(max(0.025, cal_w_kl * 2.5 + 0.010), 4),
        tol_mean_js=round(max(0.02, cal_mean_js * 2.5 + 0.005), 5),
        tol_max_token_kl=round(max(0.25, cal_peak_kl * 2.5 + 0.05), 4),
    )


def calibrate_incumbent_noise_floor(
    client: OpenAIEndpointClient,
    reference: LogprobFingerprintV1,
    *,
    engine: str = "unknown",
    version: str = "unknown",
    calibration_concurrency: int = 6,
    max_steps: int = 32,
    top_logprobs: int = 5,
) -> NoiseCalibrationV1:
    """Measure c=1 vs c=N teacher-forced logprob noise on the incumbent endpoint."""
    conc = max(2, int(calibration_concurrency))
    tf_c1 = capture_teacher_forced_logprob_fingerprint(
        client,
        reference,
        engine=engine,
        version=version,
        max_steps=max_steps,
        top_logprobs=top_logprobs,
        concurrency=1,
    )
    tf_cn = capture_teacher_forced_logprob_fingerprint(
        client,
        reference,
        engine=engine,
        version=version,
        max_steps=max_steps,
        top_logprobs=top_logprobs,
        concurrency=conc,
    )
    return compute_noise_calibration(tf_c1, tf_cn, calibration_concurrency=conc)


def compare_logprob_fingerprints(
    candidate: LogprobFingerprintV1,
    reference: LogprobFingerprintV1,
    *,
    max_mean_js: float = 0.02,
    max_token_kl: float = 0.25,
    min_top1_match_rate: float = 0.90,
    calibration: NoiseCalibrationV1 | None = None,
    require_bit_exact: bool = False,
    changed_files: Sequence[str] | None = None,
) -> LogprobDriftResult:
    """Compare candidate vs reference token logprob distributions under calibrated or bit-exact bounds."""
    mode: Literal["free_running", "teacher_forced"] = (
        "teacher_forced" if candidate.mode == "teacher_forced" else "free_running"
    )
    enforce_bit_exact = bool(require_bit_exact) or (
        changed_files is not None and is_control_plane_only_change(changed_files)
    )
    active_cal = calibration or reference.noise_calibration

    ref_map = {t.prompt_id: t for t in reference.traces}
    matched_prompts = 0
    total_toks = 0
    top1_matches = 0
    js_values: list[float] = []
    kl_values: list[float] = []
    lp_diffs: list[float] = []
    prob_diffs: list[float] = []
    weighted_kls: list[float] = []
    prefix_js_values: list[float] = []
    prefix_kl_values: list[float] = []
    first_mismatch: str | None = None

    for c_trace in candidate.traces:
        r_trace = ref_map.get(c_trace.prompt_id)
        if r_trace is None:
            continue
        matched_prompts += 1
        if first_mismatch is None and len(c_trace.tokens) != len(r_trace.tokens):
            first_mismatch = (
                f"prompt={c_trace.prompt_id!r} token length mismatch "
                f"({len(c_trace.tokens)} != {len(r_trace.tokens)})"
            )
        n = min(len(c_trace.top_logprobs), len(r_trace.top_logprobs))
        diverged = False
        for i in range(n):
            total_toks += 1
            c_tok = c_trace.tokens[i] if i < len(c_trace.tokens) else ""
            r_tok = r_trace.tokens[i] if i < len(r_trace.tokens) else ""
            tok_match = c_tok == r_tok
            if tok_match:
                top1_matches += 1
            elif first_mismatch is None:
                first_mismatch = (
                    f"prompt={c_trace.prompt_id!r} pos={i}: {c_tok!r} != {r_tok!r}"
                )
            kl, js, lpd, p_diff, w_kl = _token_kl_and_js(
                c_trace.top_logprobs[i], r_trace.top_logprobs[i], ref_token=r_tok
            )
            kl_values.append(kl)
            js_values.append(js)
            lp_diffs.append(lpd)
            prob_diffs.append(p_diff)
            weighted_kls.append(w_kl)
            if mode == "teacher_forced" or not diverged:
                prefix_kl_values.append(kl)
                prefix_js_values.append(js)
                if not tok_match:
                    diverged = True

    if total_toks == 0:
        return LogprobDriftResult(
            passed=False,
            mode=mode,
            num_prompts=matched_prompts,
            num_tokens_compared=0,
            exact_top1_match_rate=0.0,
            require_bit_exact=enforce_bit_exact,
            bit_exact_matched=False,
            calibration=active_cal,
            reason="No comparable logprob tokens returned (check server logprobs support).",
        )

    top1_rate = top1_matches / total_toks
    mean_js = sum(js_values) / total_toks
    peak_kl = max(kl_values)
    mean_lpd = sum(lp_diffs) / total_toks
    mean_p_diff = sum(prob_diffs) / total_toks
    p95_p_diff = _percentile(prob_diffs, 0.95)
    mean_w_kl = sum(weighted_kls) / total_toks
    bit_exact_ok = first_mismatch is None and top1_matches == total_toks

    prefix_n = len(prefix_kl_values)
    prefix_mean_js = (sum(prefix_js_values) / prefix_n) if prefix_n else 0.0
    prefix_max_kl = max(prefix_kl_values) if prefix_kl_values else 0.0
    cascading = (
        mode == "free_running"
        and prefix_n < total_toks
        and peak_kl > max(0.5, 5.0 * prefix_max_kl)
    )

    reasons: list[str] = []
    if enforce_bit_exact:
        if not bit_exact_ok:
            detail = first_mismatch or f"top1_match_rate={top1_rate:.4f} < 1.0"
            reasons.append(
                f"bit_exact_required_for_control_plane_edit failed ({detail})"
            )
    else:
        eff_max_js = active_cal.tol_mean_js if active_cal is not None else max_mean_js
        eff_max_kl = active_cal.tol_max_token_kl if active_cal is not None else max_token_kl
        if top1_rate < min_top1_match_rate:
            reasons.append(f"top1_match_rate={top1_rate:.3f} < {min_top1_match_rate:.3f}")
        if mean_js > eff_max_js:
            reasons.append(f"mean_js_divergence={mean_js:.5f} > {eff_max_js:.5f}")
        if peak_kl > eff_max_kl:
            reasons.append(f"max_token_kl={peak_kl:.4f} > {eff_max_kl:.4f}")
        if active_cal is not None:
            if mean_p_diff > active_cal.tol_mean_prob_diff:
                reasons.append(
                    f"mean_prob_diff={mean_p_diff:.4f} > calibrated tol {active_cal.tol_mean_prob_diff:.4f}"
                )
            if p95_p_diff > active_cal.tol_p95_prob_diff:
                reasons.append(
                    f"p95_prob_diff={p95_p_diff:.4f} > calibrated tol {active_cal.tol_p95_prob_diff:.4f}"
                )
            if mean_w_kl > active_cal.tol_weighted_kl:
                reasons.append(
                    f"mean_weighted_kl={mean_w_kl:.4f} > calibrated tol {active_cal.tol_weighted_kl:.4f}"
                )
        if cascading:
            reasons.append(
                f"cascading_drift_detected (identical-prefix tokens={prefix_n}/{total_toks}, "
                f"prefix_mean_js={prefix_mean_js:.5f}, prefix_max_kl={prefix_max_kl:.4f}; "
                "re-run with --teacher-forced for exact step-wise audit)"
            )

    return LogprobDriftResult(
        passed=len(reasons) == 0,
        mode=mode,
        num_prompts=matched_prompts,
        num_tokens_compared=total_toks,
        exact_top1_match_rate=round(top1_rate, 4),
        mean_js_divergence=round(mean_js, 6),
        max_token_kl=round(peak_kl, 5),
        mean_abs_logprob_diff=round(mean_lpd, 5),
        mean_prob_diff=round(mean_p_diff, 5),
        p95_prob_diff=round(p95_p_diff, 5),
        mean_weighted_kl=round(mean_w_kl, 5),
        prefix_aligned_tokens=prefix_n,
        prefix_mean_js_divergence=round(prefix_mean_js, 6),
        prefix_max_token_kl=round(prefix_max_kl, 5),
        cascading_drift_detected=cascading,
        require_bit_exact=enforce_bit_exact,
        bit_exact_matched=bit_exact_ok,
        calibration=active_cal,
        reason="; ".join(reasons),
    )
