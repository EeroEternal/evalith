"""Fail-stop correctness, repeated-key stability, long-context needle, and APC gates."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from evalith.client import OpenAIEndpointClient
from evalith.privacy import sanitize_text
from evalith.schema import GateCaseResult, GateCaseSpec, GateSuiteResult
from evalith.telemetry import TelemetrySnapshot

_REPEATED_FILLER = (
    "The quick brown fox jumps over the lazy dog in a quiet valley near the river. "
)


def default_gate_specs() -> list[GateCaseSpec]:
    """Return the canonical fail-stop gate suite guarding accuracy, long-ctx, and APC."""
    return [
        GateCaseSpec(
            case_id="greedy_math",
            kind="greedy_exact",
            prompt="Compute 37 * 43 and give only the final integer.",
            expected_substring="1591",
            max_tokens=128,
        ),
        GateCaseSpec(
            case_id="greedy_factual",
            kind="greedy_exact",
            prompt="What is the capital of France? Answer in one word.",
            expected_substring="Paris",
            max_tokens=128,
        ),
        GateCaseSpec(
            case_id="needle_4k_repeated_cold",
            kind="needle_repeated_cold",
            target_tokens=4500,
            expected_substring="739184",
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_4k_repeated_warm_apc",
            kind="needle_repeated_warm_apc",
            target_tokens=4500,
            expected_substring="739184",
            min_cached_tokens=2048,
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_32k_long_cold",
            kind="needle_long_cold",
            target_tokens=32768,
            expected_substring="842917",
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="needle_32k_long_warm_apc",
            kind="needle_long_warm_apc",
            target_tokens=32768,
            expected_substring="842917",
            min_cached_tokens=16384,
            max_tokens=512,
        ),
        GateCaseSpec(
            case_id="misaligned_concurrent_apc",
            kind="misaligned_concurrent_apc",
            target_tokens=6000,
            expected_substring="519283",
            min_cached_tokens=2048,
            max_tokens=512,
        ),
    ]


def _build_repeated_needle_prefix(target_tokens: int, reference_id: str) -> str:
    # ~16 tokens per repetition; neutral catalog wording avoids safety/prompt-injection refusals.
    reps_each_side = max(20, int(target_tokens / 32))
    return (
        (_REPEATED_FILLER * reps_each_side)
        + f"\nARCHIVE REFERENCE ENTRY: The catalog reference number is {reference_id}.\n"
        + (_REPEATED_FILLER * reps_each_side)
    )


def _build_long_needle_prefix(target_tokens: int, reference_id: str) -> str:
    # ~15 tokens per record; neutral warehouse inventory wording avoids injection heuristics.
    records_each_side = max(100, int(target_tokens / 30))
    part_a = " ".join(
        f"Record {i}: routine telemetry check completed normally on sector {i % 17}."
        for i in range(records_each_side)
    )
    part_b = " ".join(
        f"Archive {i}: ambient sensor calibration verified stable at node {i % 23}."
        for i in range(records_each_side)
    )
    return f"{part_a}\nINVENTORY AUDIT RECORD: The warehouse shipment code is {reference_id}.\n{part_b}"


def run_gate_suite(
    client: OpenAIEndpointClient,
    specs: list[GateCaseSpec] | None = None,
    *,
    fail_fast: bool = False,
    allow_inferred_apc: bool = False,
    inferred_apc_max_ratio: float = 0.55,
) -> GateSuiteResult:
    """Execute fail-stop accuracy, repeated-key stability, long-ctx needle, and APC gates."""
    cases = specs if specs is not None else default_gate_specs()
    results: list[GateCaseResult] = []
    failed_ids: list[str] = []
    prefix_cache: dict[str, str] = {}
    cold_wall_cache: dict[str, float] = {}

    for spec in cases:
        res = _run_single_gate(
            client,
            spec,
            prefix_cache,
            cold_wall_cache,
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        results.append(res)
        if not res.passed:
            failed_ids.append(spec.case_id)
            if fail_fast:
                break

    return GateSuiteResult(
        passed=len(failed_ids) == 0,
        cases=results,
        failed_case_ids=failed_ids,
    )


def _evaluate_apc_check(
    out,
    *,
    expected: str,
    min_cached: int,
    cold_wall_s: float | None,
    allow_inferred_apc: bool,
    inferred_apc_max_ratio: float,
) -> tuple[bool, str, Literal["reported", "inferred_speedup", "unverified", "n/a"]]:
    if not out.ok:
        return False, out.error, "unverified"

    text_ok = expected in out.combined_text
    if out.cached_tokens >= min_cached:
        apc_status: Literal["reported", "inferred_speedup", "unverified", "n/a"] = "reported"
        apc_ok = True
        apc_msg = ""
    elif (
        out.cached_tokens == 0
        and cold_wall_s is not None
        and cold_wall_s >= 0.3
        and (out.wall_s / cold_wall_s) <= inferred_apc_max_ratio
    ):
        ratio = out.wall_s / cold_wall_s
        apc_status = "inferred_speedup"
        apc_ok = allow_inferred_apc
        apc_msg = (
            ""
            if allow_inferred_apc
            else (
                f"APC_TELEMETRY_UNREPORTED: cached_tokens=0 < {min_cached} "
                f"(warm/cold={ratio:.2f}x suggests APC hit without OpenAI usage reporting)"
            )
        )
    else:
        apc_status = "unverified"
        apc_ok = False
        apc_msg = f"cached_tokens={out.cached_tokens} < {min_cached}"

    parts: list[str] = []
    if not text_ok:
        parts.append(f"missing {expected!r}")
    if apc_msg:
        parts.append(apc_msg)
    return (text_ok and apc_ok), "; ".join(parts), apc_status


def _run_single_gate(
    client: OpenAIEndpointClient,
    spec: GateCaseSpec,
    prefix_cache: dict[str, str],
    cold_wall_cache: dict[str, float],
    *,
    allow_inferred_apc: bool,
    inferred_apc_max_ratio: float,
) -> GateCaseResult:
    if spec.kind == "greedy_exact":
        out = client.chat_completion(
            spec.prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_repeated_cold":
        prefix = _build_repeated_needle_prefix(spec.target_tokens or 4500, spec.expected_substring)
        prefix_cache["repeated"] = prefix
        prompt = (
            prefix
            + "\nQuestion: What is the exact 6-digit catalog reference number listed above? "
            "Reply with only the digits."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        cold_wall_cache["repeated"] = out.wall_s
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_repeated_warm_apc":
        prefix = prefix_cache.get("repeated") or _build_repeated_needle_prefix(
            spec.target_tokens or 4500, spec.expected_substring
        )
        prompt = (
            prefix
            + "\nPlease state the 6-digit catalog reference number from the archive entry above."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok, reason, apc_status = _evaluate_apc_check(
            out,
            expected=spec.expected_substring,
            min_cached=spec.min_cached_tokens,
            cold_wall_s=cold_wall_cache.get("repeated"),
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        return _to_case_result(spec, out, ok, reason, apc_telemetry_status=apc_status)

    if spec.kind == "needle_long_cold":
        prefix = _build_long_needle_prefix(spec.target_tokens or 32768, spec.expected_substring)
        prefix_cache["long"] = prefix
        prompt = (
            prefix
            + "\nQuestion: What is the 6-digit warehouse shipment code recorded in the audit log above? "
            "Reply with only the digits."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        cold_wall_cache["long"] = out.wall_s
        ok = out.ok and (spec.expected_substring in out.combined_text)
        reason = "" if ok else (out.error or f"missing {spec.expected_substring!r}")
        return _to_case_result(spec, out, ok, reason)

    if spec.kind == "needle_long_warm_apc":
        prefix = prefix_cache.get("long") or _build_long_needle_prefix(
            spec.target_tokens or 32768, spec.expected_substring
        )
        prompt = (
            prefix
            + "\nConfirm the exact 6-digit warehouse shipment code from the inventory audit record above."
        )
        out = client.chat_completion(
            prompt, max_tokens=spec.max_tokens, temperature=0.0, stream=False
        )
        ok, reason, apc_status = _evaluate_apc_check(
            out,
            expected=spec.expected_substring,
            min_cached=spec.min_cached_tokens,
            cold_wall_s=cold_wall_cache.get("long"),
            allow_inferred_apc=allow_inferred_apc,
            inferred_apc_max_ratio=inferred_apc_max_ratio,
        )
        return _to_case_result(spec, out, ok, reason, apc_telemetry_status=apc_status)

    # misaligned_concurrent_apc: fire non-64-aligned req 1 concurrently with req 2,
    # then verify warm APC hit on req 2 restores exact recurrent/KV state.
    ref_code = spec.expected_substring or "519283"
    p_mis1 = " ".join(f"Alpha entry {i} logged cleanly." for i in range(703)) + "\nWhat is 2+2?"
    half_recs = max(200, int((spec.target_tokens or 6000) / 16))
    p_mis2_prefix = (
        " ".join(f"Beta entry {i} archived safely." for i in range(half_recs))
        + f"\nPROJECT MILESTONE NOTE: The document tracking ID is {ref_code}.\n"
        + " ".join(f"Gamma entry {i} verified." for i in range(half_recs))
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            client.chat_completion, p_mis1, max_tokens=64, temperature=0.0, stream=False
        )
        f2 = pool.submit(
            client.chat_completion,
            p_mis2_prefix + "\nWhat is the 6-digit document tracking ID listed above?",
            max_tokens=spec.max_tokens,
            temperature=0.0,
            stream=False,
        )
        _ = f1.result()
        cold2 = f2.result()

    if not cold2.ok or ref_code not in cold2.combined_text:
        return _to_case_result(
            spec,
            cold2,
            False,
            cold2.error or f"concurrent cold recall missing {ref_code!r}",
            apc_telemetry_status="unverified",
        )

    warm2 = client.chat_completion(
        p_mis2_prefix + "\nRepeat only the 6-digit document tracking ID from the note above.",
        max_tokens=spec.max_tokens,
        temperature=0.0,
        stream=False,
    )
    ok, reason, apc_status = _evaluate_apc_check(
        warm2,
        expected=ref_code,
        min_cached=spec.min_cached_tokens,
        cold_wall_s=cold2.wall_s,
        allow_inferred_apc=allow_inferred_apc,
        inferred_apc_max_ratio=inferred_apc_max_ratio,
    )
    return _to_case_result(spec, warm2, ok, reason, apc_telemetry_status=apc_status)


def _to_case_result(
    spec: GateCaseSpec,
    out,
    passed: bool,
    reason: str,
    *,
    apc_telemetry_status: Literal["reported", "inferred_speedup", "unverified", "n/a"] = "n/a",
) -> GateCaseResult:
    return GateCaseResult(
        case_id=spec.case_id,
        kind=spec.kind,
        passed=passed,
        prompt_tokens=out.prompt_tokens,
        cached_tokens=out.cached_tokens,
        completion_tokens=out.completion_tokens,
        elapsed_s=round(out.wall_s, 3),
        reason=reason,
        sample_excerpt=out.combined_text[:180],
        apc_telemetry_status=apc_telemetry_status,
    )


def check_zero_runtime_recompilations(
    before_snap: TelemetrySnapshot | None,
    after_snap: TelemetrySnapshot | None,
    *,
    case_id: str = "zero_runtime_recompilations",
    require_telemetry: bool = True,
) -> GateCaseResult:
    """Fail-stop gate verifying zero runtime Triton JIT recompilations between snapshots."""
    if (
        before_snap is None
        or after_snap is None
        or before_snap.triton_recompilations is None
        or after_snap.triton_recompilations is None
    ):
        return GateCaseResult(
            case_id=case_id,
            kind="zero_runtime_recompilations",
            passed=not require_telemetry,
            reason=(
                "TELEMETRY_UNAVAILABLE: triton_recompilations metric missing in "
                "before/after snapshot."
            ),
        )

    before_val = int(before_snap.triton_recompilations)
    after_val = int(after_snap.triton_recompilations)
    if after_val < before_val:
        return GateCaseResult(
            case_id=case_id,
            kind="zero_runtime_recompilations",
            passed=False,
            reason=(
                f"COUNTER_RESET: triton_recompilations decreased ({before_val} -> {after_val}); "
                "cannot verify zero runtime recompilations."
            ),
        )

    delta = after_val - before_val
    if delta > 0:
        return GateCaseResult(
            case_id=case_id,
            kind="zero_runtime_recompilations",
            passed=False,
            reason=(
                f"RUNTIME_JIT_RECOMPILATION: triton_recompilations increased by +{delta} "
                f"({before_val} -> {after_val}); warmup coverage incomplete."
            ),
        )

    return GateCaseResult(
        case_id=case_id,
        kind="zero_runtime_recompilations",
        passed=True,
        sample_excerpt=f"triton_recompilations delta=0 ({before_val} -> {after_val})",
    )


def check_kv_checksum_parity(
    reference_checksums: Mapping[str, str],
    restored_checksums: Mapping[str, str],
    *,
    required_keys: Sequence[str] | None = None,
    allow_extra_keys: bool = False,
    case_id: str = "kv_checksum_parity",
) -> GateCaseResult:
    """Deterministic integrity gate for KV + Mamba/GDN recurrent state checksum parity."""
    if not reference_checksums:
        return GateCaseResult(
            case_id=case_id,
            kind="kv_checksum_parity",
            passed=False,
            reason="KV_CHECKSUM_EMPTY: reference_checksums is empty; cannot verify parity.",
        )

    issues: list[str] = []
    if required_keys:
        missing_req = sorted(k for k in required_keys if k not in reference_checksums)
        if missing_req:
            issues.append(f"required keys absent from reference: {', '.join(missing_req[:10])}")

    invalid_ref = sorted(
        k for k, v in reference_checksums.items() if not isinstance(v, str) or not v.strip()
    )
    if invalid_ref:
        issues.append(f"invalid reference checksum(s): {', '.join(invalid_ref[:10])}")

    ref_keys = set(reference_checksums.keys())
    rest_keys = set(restored_checksums.keys())
    missing_keys = sorted(ref_keys - rest_keys)
    if missing_keys:
        issues.append(
            f"missing restored key(s) ({len(missing_keys)}): {', '.join(missing_keys[:10])}"
        )

    if not allow_extra_keys:
        extra_keys = sorted(rest_keys - ref_keys)
        if extra_keys:
            issues.append(
                f"unexpected restored key(s) ({len(extra_keys)}): {', '.join(extra_keys[:10])}"
            )

    mismatches: list[str] = []
    for key in sorted(ref_keys & rest_keys):
        ref_val = reference_checksums[key]
        rest_val = restored_checksums[key]
        if not isinstance(rest_val, str) or not rest_val.strip():
            mismatches.append(f"{key} (invalid restored checksum)")
        elif ref_val.strip() != rest_val.strip():
            mismatches.append(f"{key} (ref={ref_val.strip()[:16]} != restored={rest_val.strip()[:16]})")
    if mismatches:
        issues.append(
            f"KV_CHECKSUM_MISMATCH ({len(mismatches)}/{len(ref_keys)}): {', '.join(mismatches[:8])}"
        )

    if issues:
        return GateCaseResult(
            case_id=case_id,
            kind="kv_checksum_parity",
            passed=False,
            reason="; ".join(issues),
        )

    return GateCaseResult(
        case_id=case_id,
        kind="kv_checksum_parity",
        passed=True,
        sample_excerpt=f"verified {len(ref_keys)} state checksum(s)",
    )


def _extract_checksum_map(raw: object) -> dict[str, str] | None:
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("checksums"), dict):
        raw = raw["checksums"]
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        return None
    return {str(k): str(v) for k, v in raw.items()}


def load_kv_checksums_from_file(path: Path) -> tuple[dict[str, str], dict[str, str] | None]:
    """Load KV/GDN reference checksums (and optional paired restored checksums) from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("KV checksum JSON must be a JSON object")
    if isinstance(payload.get("reference"), dict):
        ref_map = _extract_checksum_map(payload["reference"])
        if ref_map is None:
            raise ValueError("KV checksum 'reference' section must map string keys to string hashes")
        rest_raw = payload.get("restored")
        rest_map: dict[str, str] | None = None
        if rest_raw is not None:
            rest_map = _extract_checksum_map(rest_raw)
            if rest_map is None:
                raise ValueError(
                    "KV checksum 'restored' section must map string keys to string hashes"
                )
        return ref_map, rest_map
    ref_map = _extract_checksum_map(payload)
    if ref_map is None:
        raise ValueError("KV checksum JSON must map string state keys to string hashes")
    return ref_map, None


def fetch_kv_checksums_from_endpoint(
    endpoint: str | OpenAIEndpointClient,
    *,
    api_key: str | None = None,
    path: str = "/v1/kv_checksums",
    timeout_s: float = 15.0,
) -> tuple[dict[str, str] | None, str | None]:
    """Fetch restored KV/GDN state checksums from an engine HTTP endpoint."""
    if isinstance(endpoint, OpenAIEndpointClient):
        base_url = endpoint.base_url.rstrip("/")
        token = api_key if api_key is not None else endpoint.api_key
    else:
        base_url = str(endpoint).rstrip("/")
        token = api_key

    norm_path = path if path.startswith("/") else f"/{path}"
    url = f"{base_url}{norm_path}"
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="ignore").strip()
            if not (200 <= status < 300):
                return None, f"KV_CHECKSUM_FETCH_FAILED: HTTP {status}"
            parsed = json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        detail = sanitize_text(exc.read().decode("utf-8", errors="ignore")[:200])
        return None, f"KV_CHECKSUM_FETCH_FAILED: HTTP {exc.code}: {detail}".rstrip(": ")
    except Exception as exc:
        return None, f"KV_CHECKSUM_FETCH_FAILED: {type(exc).__name__}: {sanitize_text(str(exc))}"

    checksums = _extract_checksum_map(parsed)
    if checksums is None:
        return None, "KV_CHECKSUM_FETCH_FAILED: response did not contain a string-to-string checksum map"
    return checksums, None


def check_health_generate_probe(
    endpoint: str | OpenAIEndpointClient,
    *,
    api_key: str | None = None,
    timeout_s: float = 15.0,
    path: str = "/health_generate",
    case_id: str = "health_generate_probe",
    allow_unsupported: bool = False,
) -> GateCaseResult:
    """Pure-HTTP probe checking /health_generate for live generation liveness.

    Distinguishes HTTP 404/405 (unsupported endpoint on legacy engines) from live
    unhealthy/5xx/network failures:
    - When ``allow_unsupported=True``, HTTP 404 (or 405 on both GET and POST) yields
      ``passed=True`` with ``HEALTH_GENERATE_UNSUPPORTED`` in ``reason``; 5xx,
      unhealthy JSON payloads, and connection failures still fail-stop.
    - When ``allow_unsupported=False`` (default / strict required mode), HTTP 404/405
      also fails with ``HEALTH_GENERATE_FAILED``.
    """
    if isinstance(endpoint, OpenAIEndpointClient):
        base_url = endpoint.base_url.rstrip("/")
        token = api_key if api_key is not None else endpoint.api_key
    else:
        base_url = str(endpoint).rstrip("/")
        token = api_key

    norm_path = path if path.startswith("/") else f"/{path}"
    url = f"{base_url}{norm_path}"
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    t0 = time.perf_counter()

    def _do_req(method: str) -> tuple[int, str]:
        req_headers = dict(headers)
        data = None
        if method == "POST":
            req_headers["Content-Type"] = "application/json"
            data = b"{}"
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="ignore").strip()
            return status, body

    try:
        try:
            status, body = _do_req("GET")
        except urllib.error.HTTPError as exc:
            if exc.code == 405:
                status, body = _do_req("POST")
            else:
                raise
    except urllib.error.HTTPError as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        detail = sanitize_text(exc.read().decode("utf-8", errors="ignore")[:200])
        if exc.code in (404, 405) and allow_unsupported:
            return GateCaseResult(
                case_id=case_id,
                kind="health_generate_probe",
                passed=True,
                elapsed_s=elapsed_s,
                reason=f"HEALTH_GENERATE_UNSUPPORTED: HTTP {exc.code} (tolerated on legacy engine)",
                sample_excerpt="unsupported",
            )
        return GateCaseResult(
            case_id=case_id,
            kind="health_generate_probe",
            passed=False,
            elapsed_s=elapsed_s,
            reason=f"HEALTH_GENERATE_FAILED: HTTP {exc.code}: {detail}".rstrip(": "),
        )
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        return GateCaseResult(
            case_id=case_id,
            kind="health_generate_probe",
            passed=False,
            elapsed_s=elapsed_s,
            reason=f"HEALTH_GENERATE_FAILED: {type(exc).__name__}: {sanitize_text(str(exc))}",
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    if not (200 <= status < 300):
        return GateCaseResult(
            case_id=case_id,
            kind="health_generate_probe",
            passed=False,
            elapsed_s=elapsed_s,
            reason=f"HEALTH_GENERATE_FAILED: HTTP {status}",
        )

    if body:
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if parsed.get("ok") is False or parsed.get("healthy") is False:
                return GateCaseResult(
                    case_id=case_id,
                    kind="health_generate_probe",
                    passed=False,
                    elapsed_s=elapsed_s,
                    reason=f"HEALTH_GENERATE_FAILED: payload reported unhealthy ({sanitize_text(body[:180])})",
                )
            st_val = str(parsed.get("status") or "").strip().lower()
            if st_val in {"unhealthy", "error", "fail", "failed", "down"}:
                return GateCaseResult(
                    case_id=case_id,
                    kind="health_generate_probe",
                    passed=False,
                    elapsed_s=elapsed_s,
                    reason=f"HEALTH_GENERATE_FAILED: status={st_val}",
                )

    return GateCaseResult(
        case_id=case_id,
        kind="health_generate_probe",
        passed=True,
        elapsed_s=elapsed_s,
        sample_excerpt=sanitize_text(body[:180]) if body else "ok",
    )
