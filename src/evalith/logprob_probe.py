"""High-sensitivity token logprob distribution fingerprinting and drift detection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evalith.client import OpenAIEndpointClient
from evalith.schema import LogprobDriftResult

DEFAULT_LOGPROB_PROMPTS: tuple[tuple[str, str], ...] = (
    ("arith", "Compute 37 * 43 + 19 step by step and give the final integer."),
    ("code", "Write a Python function `def fib(n: int) -> int` using iteration only."),
    ("factual", "List the five largest planets in the Solar System in descending order of diameter."),
    ("logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Explain briefly."),
)

_DEFAULT_PROMPT_MAP: dict[str, str] = dict(DEFAULT_LOGPROB_PROMPTS)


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


def capture_teacher_forced_logprob_fingerprint(
    client: OpenAIEndpointClient,
    reference: LogprobFingerprintV1,
    *,
    engine: str = "unknown",
    version: str = "unknown",
    max_steps: int = 32,
    top_logprobs: int = 5,
) -> LogprobFingerprintV1:
    """Replay reference prefixes step-by-step (teacher-forced) to eliminate cascading suffix drift."""
    traces: list[PromptLogprobTrace] = []
    for r_trace in reference.traces:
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
        traces.append(
            PromptLogprobTrace(
                prompt_id=r_trace.prompt_id,
                prompt_text=prompt_text,
                tokens=cand_tokens,
                top_logprobs=cand_lps,
            )
        )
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


def _token_kl_and_js(cand_lp: dict[str, float], ref_lp: dict[str, float]) -> tuple[float, float, float]:
    keys = set(cand_lp.keys()) | set(ref_lp.keys())
    if not keys:
        return 0.0, 0.0, 0.0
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
    return max(0.0, kl_pq), max(0.0, js), abs_diff


def compare_logprob_fingerprints(
    candidate: LogprobFingerprintV1,
    reference: LogprobFingerprintV1,
    *,
    max_mean_js: float = 0.02,
    max_token_kl: float = 0.25,
    min_top1_match_rate: float = 0.90,
) -> LogprobDriftResult:
    """Compare candidate vs reference token logprob distributions under strict drift bounds."""
    mode: Literal["free_running", "teacher_forced"] = (
        "teacher_forced" if candidate.mode == "teacher_forced" else "free_running"
    )
    ref_map = {t.prompt_id: t for t in reference.traces}
    matched_prompts = 0
    total_toks = 0
    top1_matches = 0
    js_values: list[float] = []
    kl_values: list[float] = []
    lp_diffs: list[float] = []
    prefix_js_values: list[float] = []
    prefix_kl_values: list[float] = []

    for c_trace in candidate.traces:
        r_trace = ref_map.get(c_trace.prompt_id)
        if r_trace is None:
            continue
        matched_prompts += 1
        n = min(len(c_trace.top_logprobs), len(r_trace.top_logprobs))
        diverged = False
        for i in range(n):
            total_toks += 1
            c_tok = c_trace.tokens[i] if i < len(c_trace.tokens) else ""
            r_tok = r_trace.tokens[i] if i < len(r_trace.tokens) else ""
            tok_match = c_tok == r_tok
            if tok_match:
                top1_matches += 1
            kl, js, lpd = _token_kl_and_js(c_trace.top_logprobs[i], r_trace.top_logprobs[i])
            kl_values.append(kl)
            js_values.append(js)
            lp_diffs.append(lpd)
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
            reason="No comparable logprob tokens returned (check server logprobs support).",
        )

    top1_rate = top1_matches / total_toks
    mean_js = sum(js_values) / total_toks
    peak_kl = max(kl_values)
    mean_lpd = sum(lp_diffs) / total_toks

    prefix_n = len(prefix_kl_values)
    prefix_mean_js = (sum(prefix_js_values) / prefix_n) if prefix_n else 0.0
    prefix_max_kl = max(prefix_kl_values) if prefix_kl_values else 0.0
    cascading = (
        mode == "free_running"
        and prefix_n < total_toks
        and peak_kl > max(0.5, 5.0 * prefix_max_kl)
    )

    reasons: list[str] = []
    if top1_rate < min_top1_match_rate:
        reasons.append(f"top1_match_rate={top1_rate:.3f} < {min_top1_match_rate:.3f}")
    if mean_js > max_mean_js:
        reasons.append(f"mean_js_divergence={mean_js:.5f} > {max_mean_js:.5f}")
    if peak_kl > max_token_kl:
        reasons.append(f"max_token_kl={peak_kl:.4f} > {max_token_kl:.4f}")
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
        prefix_aligned_tokens=prefix_n,
        prefix_mean_js_divergence=round(prefix_mean_js, 6),
        prefix_max_token_kl=round(prefix_max_kl, 5),
        cascading_drift_detected=cascading,
        reason="; ".join(reasons),
    )
