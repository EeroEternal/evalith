"""Optional HTTP telemetry adapters and phase counter-delta engine for Evalith endurance runs.

Core invariants:
- Pure Python stdlib HTTP only (zero Torch / CUDA / nvidia-ml dependencies).
- Missing telemetry is ALWAYS represented as ``None`` / ``"unavailable"``, NEVER ``0``.
- Monotonic counter decreases are detected and flagged as ``"counter_reset"`` with
  ``delta=None`` rather than silently clamped to zero.
- Eviction attribution requires direct counter evidence; latency or client-estimated
  recomputation alone can never establish eviction attribution.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

_PROM_LINE_RE = re.compile(
    r"^\s*([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?\s*$"
)

_DEFAULT_PROM_CANDIDATES: dict[str, tuple[str, ...]] = {
    "kv_evictions_total": (
        "zstep:prefix_cache_evictions_total",
        "xengine:prefix_cache_evictions_total",
        "vllm:prefix_cache_evictions_total",
        "sglang:prefix_cache_evictions_total",
        "apc_kv_evictions_total",
    ),
    "checkpoint_reclaims_total": (
        "zstep:apc_recurrent_internal_reclaims_total",
        "xengine:apc_recurrent_internal_reclaims_total",
        "apc_checkpoint_reclaims_total",
    ),
    "active_tail_evictions_total": (
        "zstep:apc_active_tail_evictions_total",
        "xengine:apc_active_tail_evictions_total",
        "apc_active_tail_evictions_total",
    ),
    "unhit_leaf_evictions_total": (
        "zstep:apc_evicted_unhit_leaves_total",
        "xengine:apc_evicted_unhit_leaves_total",
        "apc_evicted_unhit_leaves_total",
    ),
    "reused_leaf_evictions_total": (
        "zstep:apc_evicted_reused_leaves_total",
        "xengine:apc_evicted_reused_leaves_total",
        "apc_evicted_reused_leaves_total",
    ),
    "soft_pinned_evictions_total": (
        "zstep:apc_evicted_soft_pinned_total",
        "xengine:apc_evicted_soft_pinned_total",
        "apc_evicted_soft_pinned_total",
    ),
    "prefix_cache_queries_total": (
        "zstep:prefix_cache_queries_total",
        "xengine:prefix_cache_queries_total",
        "vllm:prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_queries_total",
    ),
    "prefix_cache_hits_total": (
        "zstep:prefix_cache_hits_total",
        "xengine:prefix_cache_hits_total",
        "vllm:prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits_total",
    ),
    "preemptions_total": (
        "zstep:num_preemptions_total",
        "xengine:num_preemptions_total",
        "vllm:num_preemptions_total",
    ),
    "checkpoints_used": (
        "zstep:apc_recurrent_checkpoints_used",
        "xengine:apc_recurrent_checkpoints_used",
        "apc_checkpoints_used",
    ),
    "checkpoints_capacity": (
        "zstep:apc_recurrent_checkpoints_capacity",
        "xengine:apc_recurrent_checkpoints_capacity",
        "apc_checkpoints_capacity",
    ),
    "kv_cache_usage_perc": (
        "zstep:kv_cache_usage_perc",
        "xengine:kv_cache_usage_perc",
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "sglang:token_usage",
        "sglang:full_token_usage",
    ),
    "gpu_memory_used_mb": (
        "zstep:gpu_memory_used_mb",
        "xengine:gpu_memory_used_mb",
        "evalith:gpu_memory_used_mb",
        "DCGM_FI_DEV_FB_USED",
    ),
    "gpu_memory_total_mb": (
        "zstep:gpu_memory_total_mb",
        "xengine:gpu_memory_total_mb",
        "evalith:gpu_memory_total_mb",
        "DCGM_FI_DEV_FB_TOTAL",
    ),
}

_INT_COUNTER_FIELDS: tuple[str, ...] = (
    "kv_evictions_total",
    "checkpoint_reclaims_total",
    "active_tail_evictions_total",
    "unhit_leaf_evictions_total",
    "reused_leaf_evictions_total",
    "soft_pinned_evictions_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
    "preemptions_total",
)


class TelemetrySnapshot(BaseModel):
    """Single point-in-time scrape from engine/GPU telemetry adapters."""

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    elapsed_s: float = 0.0
    phase: str = ""
    window_index: int | None = None
    available: bool = False
    source: str = "none"
    kv_evictions_total: int | None = None
    checkpoint_reclaims_total: int | None = None
    active_tail_evictions_total: int | None = None
    unhit_leaf_evictions_total: int | None = None
    reused_leaf_evictions_total: int | None = None
    soft_pinned_evictions_total: int | None = None
    prefix_cache_queries_total: int | None = None
    prefix_cache_hits_total: int | None = None
    preemptions_total: int | None = None
    checkpoints_used: int | None = None
    checkpoints_capacity: int | None = None
    kv_cache_usage_perc: float | None = None
    gpu_memory_used_mb: float | None = None
    gpu_memory_total_mb: float | None = None
    error: str | None = None


class CounterDelta(BaseModel):
    """Monotonic counter delta across a phase or window with reset detection."""

    status: Literal["available", "unavailable", "counter_reset"]
    before: int | None = None
    after: int | None = None
    delta: int | None = None
    reset_detected: bool = False
    note: str = ""


class EvictionAttribution(BaseModel):
    """Direct-evidence attribution for KV eviction and checkpoint reclaim pressure."""

    status: Literal["direct_evidence", "unexercised", "unavailable", "counter_reset"]
    kv_evictions_observed: bool = False
    checkpoint_reclaims_observed: bool = False
    active_tail_evictions_observed: bool = False
    evidence_sources: list[str] = Field(default_factory=list)
    note: str = ""


class PhaseTelemetryDelta(BaseModel):
    """Counter deltas and peak gauges captured across one phase."""

    phase: str
    telemetry_status: Literal["available", "partial", "unavailable", "counter_reset"]
    kv_evictions: CounterDelta
    checkpoint_reclaims: CounterDelta
    active_tail_evictions: CounterDelta
    unhit_leaf_evictions: CounterDelta | None = None
    reused_leaf_evictions: CounterDelta | None = None
    soft_pinned_evictions: CounterDelta | None = None
    prefix_cache_queries: CounterDelta
    prefix_cache_hits: CounterDelta
    preemptions: CounterDelta
    peak_checkpoints_used: int | None = None
    checkpoints_capacity: int | None = None
    peak_kv_cache_usage_perc: float | None = None
    peak_gpu_memory_used_mb: float | None = None
    gpu_memory_total_mb: float | None = None
    eviction_attribution: EvictionAttribution
    counter_resets: list[str] = Field(default_factory=list)


@runtime_checkable
class TelemetryAdapter(Protocol):
    """Interface for optional engine/GPU telemetry scrapers."""

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot: ...


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus exposition text into aggregated metric totals/maxes.

    For multi-label series (for example per-GPU DCGM metrics), sums series values
    for counters/memory metrics and keeps max for utilization/ratio gauges.
    """
    agg: dict[str, list[float]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, _labels, val_str = match.groups()
        try:
            value = float(val_str)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        agg.setdefault(name, []).append(value)

    parsed: dict[str, float] = {}
    for name, vals in agg.items():
        if name.endswith("_perc") or name.endswith("_ratio") or name.endswith("_usage"):
            parsed[name] = max(vals)
        else:
            parsed[name] = sum(vals)
    return parsed


def _pick_metric(
    parsed: dict[str, float],
    candidates: tuple[str, ...],
) -> float | None:
    for name in candidates:
        if name in parsed:
            return parsed[name]
    return None


def _to_nonneg_int(val: float | int | None) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return int(round(fval))


def _to_nonneg_float(val: float | int | None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return round(fval, 4)


class NullTelemetryAdapter:
    """Adapter used when no engine or GPU telemetry endpoint is configured."""

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            elapsed_s=round(elapsed_s, 3),
            phase=phase,
            window_index=window_index,
            available=False,
            source="none",
        )


class PrometheusMetricsAdapter:
    """Pure-HTTP Prometheus ``/metrics`` scraper supporting zstep, XEngine, vLLM, and DCGM."""

    def __init__(
        self,
        metrics_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 5.0,
        metric_overrides: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.metrics_url = metrics_url
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.candidates: dict[str, tuple[str, ...]] = dict(_DEFAULT_PROM_CANDIDATES)
        if metric_overrides:
            for key, names in metric_overrides.items():
                self.candidates[key] = tuple(names) + self.candidates.get(key, ())

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.metrics_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if not (200 <= status < 300):
                    return TelemetrySnapshot(
                        elapsed_s=round(elapsed_s, 3),
                        phase=phase,
                        window_index=window_index,
                        available=False,
                        source="prometheus",
                        error=f"HTTP {status}",
                    )
                text = resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:
            return TelemetrySnapshot(
                elapsed_s=round(elapsed_s, 3),
                phase=phase,
                window_index=window_index,
                available=False,
                source="prometheus",
                error=type(exc).__name__,
            )

        parsed = parse_prometheus_text(text)
        int_vals: dict[str, int | None] = {}
        float_vals: dict[str, float | None] = {}
        any_found = False
        for field_name, cand_names in self.candidates.items():
            raw = _pick_metric(parsed, cand_names)
            is_int = field_name in _INT_COUNTER_FIELDS or field_name in (
                "checkpoints_used",
                "checkpoints_capacity",
            )
            if raw is None:
                if is_int:
                    int_vals[field_name] = None
                else:
                    float_vals[field_name] = None
                continue
            any_found = True
            if is_int:
                int_vals[field_name] = _to_nonneg_int(raw)
            else:
                float_vals[field_name] = _to_nonneg_float(raw)

        return TelemetrySnapshot(
            elapsed_s=round(elapsed_s, 3),
            phase=phase,
            window_index=window_index,
            available=any_found,
            source="prometheus",
            kv_evictions_total=int_vals.get("kv_evictions_total"),
            checkpoint_reclaims_total=int_vals.get("checkpoint_reclaims_total"),
            active_tail_evictions_total=int_vals.get("active_tail_evictions_total"),
            unhit_leaf_evictions_total=int_vals.get("unhit_leaf_evictions_total"),
            reused_leaf_evictions_total=int_vals.get("reused_leaf_evictions_total"),
            soft_pinned_evictions_total=int_vals.get("soft_pinned_evictions_total"),
            prefix_cache_queries_total=int_vals.get("prefix_cache_queries_total"),
            prefix_cache_hits_total=int_vals.get("prefix_cache_hits_total"),
            preemptions_total=int_vals.get("preemptions_total"),
            checkpoints_used=int_vals.get("checkpoints_used"),
            checkpoints_capacity=int_vals.get("checkpoints_capacity"),
            kv_cache_usage_perc=float_vals.get("kv_cache_usage_perc"),
            gpu_memory_used_mb=float_vals.get("gpu_memory_used_mb"),
            gpu_memory_total_mb=float_vals.get("gpu_memory_total_mb"),
        )


class JsonTelemetryAdapter:
    """Pure-HTTP JSON telemetry adapter (e.g., sidecar GPU memory or custom engine exporter)."""

    def __init__(
        self,
        url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.timeout_s = timeout_s

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if not (200 <= status < 300):
                    return TelemetrySnapshot(
                        elapsed_s=round(elapsed_s, 3),
                        phase=phase,
                        window_index=window_index,
                        available=False,
                        source="json",
                        error=f"HTTP {status}",
                    )
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return TelemetrySnapshot(
                elapsed_s=round(elapsed_s, 3),
                phase=phase,
                window_index=window_index,
                available=False,
                source="json",
                error=type(exc).__name__,
            )

        if not isinstance(data, dict):
            return TelemetrySnapshot(
                elapsed_s=round(elapsed_s, 3),
                phase=phase,
                window_index=window_index,
                available=False,
                source="json",
                error="non_object_json",
            )

        kv_ev = _to_nonneg_int(data.get("kv_evictions_total"))
        cp_rec = _to_nonneg_int(data.get("checkpoint_reclaims_total"))
        tail_ev = _to_nonneg_int(data.get("active_tail_evictions_total"))
        unhit_ev = _to_nonneg_int(data.get("unhit_leaf_evictions_total"))
        reused_ev = _to_nonneg_int(data.get("reused_leaf_evictions_total"))
        soft_ev = _to_nonneg_int(data.get("soft_pinned_evictions_total"))
        pc_q = _to_nonneg_int(data.get("prefix_cache_queries_total"))
        pc_h = _to_nonneg_int(data.get("prefix_cache_hits_total"))
        preempt = _to_nonneg_int(data.get("preemptions_total"))
        cp_used = _to_nonneg_int(data.get("checkpoints_used"))
        cp_cap = _to_nonneg_int(data.get("checkpoints_capacity"))
        kv_perc = _to_nonneg_float(data.get("kv_cache_usage_perc"))
        gpu_used = _to_nonneg_float(data.get("gpu_memory_used_mb"))
        gpu_tot = _to_nonneg_float(data.get("gpu_memory_total_mb"))
        any_found = any(
            v is not None
            for v in (
                kv_ev, cp_rec, tail_ev, unhit_ev, reused_ev, soft_ev,
                pc_q, pc_h, preempt, cp_used, cp_cap, kv_perc, gpu_used, gpu_tot,
            )
        )
        return TelemetrySnapshot(
            elapsed_s=round(elapsed_s, 3),
            phase=phase,
            window_index=window_index,
            available=any_found,
            source="json",
            kv_evictions_total=kv_ev,
            checkpoint_reclaims_total=cp_rec,
            active_tail_evictions_total=tail_ev,
            unhit_leaf_evictions_total=unhit_ev,
            reused_leaf_evictions_total=reused_ev,
            soft_pinned_evictions_total=soft_ev,
            prefix_cache_queries_total=pc_q,
            prefix_cache_hits_total=pc_h,
            preemptions_total=preempt,
            checkpoints_used=cp_used,
            checkpoints_capacity=cp_cap,
            kv_cache_usage_perc=kv_perc,
            gpu_memory_used_mb=gpu_used,
            gpu_memory_total_mb=gpu_tot,
        )


class CompositeTelemetryAdapter:
    """Combines multiple adapters (e.g., engine Prometheus + GPU memory exporter)."""

    def __init__(self, adapters: list[TelemetryAdapter]) -> None:
        self.adapters = list(adapters)

    def collect(
        self,
        *,
        phase: str,
        elapsed_s: float,
        window_index: int | None = None,
    ) -> TelemetrySnapshot:
        if not self.adapters:
            return NullTelemetryAdapter().collect(
                phase=phase, elapsed_s=elapsed_s, window_index=window_index
            )
        available = False
        errors: list[str] = []
        int_merged: dict[str, int | None] = {}
        float_merged: dict[str, float | None] = {}
        int_keys = (*_INT_COUNTER_FIELDS, "checkpoints_used", "checkpoints_capacity")
        float_keys = ("kv_cache_usage_perc", "gpu_memory_used_mb", "gpu_memory_total_mb")
        for adapter in self.adapters:
            snap = adapter.collect(phase=phase, elapsed_s=elapsed_s, window_index=window_index)
            if snap.available:
                available = True
            if snap.error:
                errors.append(f"{snap.source}:{snap.error}")
            for key in int_keys:
                if int_merged.get(key) is None:
                    val = getattr(snap, key)
                    if val is not None:
                        int_merged[key] = int(val)
            for key in float_keys:
                if float_merged.get(key) is None:
                    val = getattr(snap, key)
                    if val is not None:
                        float_merged[key] = float(val)
        return TelemetrySnapshot(
            elapsed_s=round(elapsed_s, 3),
            phase=phase,
            window_index=window_index,
            available=available,
            source="composite",
            kv_evictions_total=int_merged.get("kv_evictions_total"),
            checkpoint_reclaims_total=int_merged.get("checkpoint_reclaims_total"),
            active_tail_evictions_total=int_merged.get("active_tail_evictions_total"),
            unhit_leaf_evictions_total=int_merged.get("unhit_leaf_evictions_total"),
            reused_leaf_evictions_total=int_merged.get("reused_leaf_evictions_total"),
            soft_pinned_evictions_total=int_merged.get("soft_pinned_evictions_total"),
            prefix_cache_queries_total=int_merged.get("prefix_cache_queries_total"),
            prefix_cache_hits_total=int_merged.get("prefix_cache_hits_total"),
            preemptions_total=int_merged.get("preemptions_total"),
            checkpoints_used=int_merged.get("checkpoints_used"),
            checkpoints_capacity=int_merged.get("checkpoints_capacity"),
            kv_cache_usage_perc=float_merged.get("kv_cache_usage_perc"),
            gpu_memory_used_mb=float_merged.get("gpu_memory_used_mb"),
            gpu_memory_total_mb=float_merged.get("gpu_memory_total_mb"),
            error="; ".join(errors) if (errors and not available) else None,
        )


def compute_counter_delta(
    samples: list[TelemetrySnapshot],
    field_name: str,
) -> CounterDelta:
    """Compute a monotonic counter delta across ordered snapshots, flagging any reset.

    If any consecutive pair of present readings decreases (``curr < prev``), the counter
    reset is recorded and ``delta`` is strictly ``None``.
    """
    present = [
        int(getattr(snap, field_name))
        for snap in samples
        if getattr(snap, field_name) is not None
    ]
    if len(present) < 2:
        return CounterDelta(
            status="unavailable",
            before=present[0] if present else None,
            after=None,
            delta=None,
            reset_detected=False,
            note=f"Counter {field_name} unavailable (fewer than 2 readings).",
        )

    for prev, curr in zip(present, present[1:], strict=False):
        if curr < prev:
            return CounterDelta(
                status="counter_reset",
                before=present[0],
                after=present[-1],
                delta=None,
                reset_detected=True,
                note=(
                    f"Monotonic counter {field_name} reset detected "
                    f"({prev} -> {curr}); delta withheld."
                ),
            )

    return CounterDelta(
        status="available",
        before=present[0],
        after=present[-1],
        delta=present[-1] - present[0],
        reset_detected=False,
    )


def compute_phase_telemetry_delta(
    phase: str,
    samples: list[TelemetrySnapshot],
) -> PhaseTelemetryDelta:
    """Aggregate counter deltas, peak gauges, and direct eviction attribution for a phase."""
    kv_ev = compute_counter_delta(samples, "kv_evictions_total")
    reclaim = compute_counter_delta(samples, "checkpoint_reclaims_total")
    active_tail = compute_counter_delta(samples, "active_tail_evictions_total")
    unhit_leaf = compute_counter_delta(samples, "unhit_leaf_evictions_total")
    reused_leaf = compute_counter_delta(samples, "reused_leaf_evictions_total")
    soft_pinned = compute_counter_delta(samples, "soft_pinned_evictions_total")
    queries = compute_counter_delta(samples, "prefix_cache_queries_total")
    hits = compute_counter_delta(samples, "prefix_cache_hits_total")
    preemptions = compute_counter_delta(samples, "preemptions_total")

    core_deltas = {
        "kv_evictions_total": kv_ev,
        "checkpoint_reclaims_total": reclaim,
        "active_tail_evictions_total": active_tail,
        "prefix_cache_queries_total": queries,
        "prefix_cache_hits_total": hits,
        "preemptions_total": preemptions,
    }
    all_deltas = {
        **core_deltas,
        "unhit_leaf_evictions_total": unhit_leaf,
        "reused_leaf_evictions_total": reused_leaf,
        "soft_pinned_evictions_total": soft_pinned,
    }
    counter_resets = [name for name, d in all_deltas.items() if d.reset_detected]

    eviction_deltas = (
        ("kv_evictions_total", kv_ev),
        ("checkpoint_reclaims_total", reclaim),
        ("active_tail_evictions_total", active_tail),
    )
    eviction_resets = [name for name, d in eviction_deltas if d.reset_detected]
    eviction_available = [(name, d) for name, d in eviction_deltas if d.status == "available"]

    kv_ev_obs = kv_ev.status == "available" and (kv_ev.delta or 0) > 0
    reclaim_obs = reclaim.status == "available" and (reclaim.delta or 0) > 0
    tail_ev_obs = active_tail.status == "available" and (active_tail.delta or 0) > 0
    evidence_sources = [
        name
        for name, d in eviction_deltas
        if d.status == "available" and (d.delta or 0) > 0
    ]

    if eviction_resets:
        attribution = EvictionAttribution(
            status="counter_reset",
            kv_evictions_observed=kv_ev_obs,
            checkpoint_reclaims_observed=reclaim_obs,
            active_tail_evictions_observed=tail_ev_obs,
            evidence_sources=evidence_sources,
            note=f"Counter reset invalidated eviction attribution: {', '.join(eviction_resets)}.",
        )
    elif evidence_sources:
        attribution = EvictionAttribution(
            status="direct_evidence",
            kv_evictions_observed=kv_ev_obs,
            checkpoint_reclaims_observed=reclaim_obs,
            active_tail_evictions_observed=tail_ev_obs,
            evidence_sources=evidence_sources,
            note=f"Direct engine counter evidence observed: {', '.join(evidence_sources)}.",
        )
    elif not eviction_available:
        attribution = EvictionAttribution(
            status="unavailable",
            note=(
                "Engine eviction/reclaim counters unavailable; "
                "cannot attribute recomputation to eviction."
            ),
        )
    else:
        attribution = EvictionAttribution(
            status="unexercised",
            note="Direct engine eviction/reclaim counters reported zero delta in this phase.",
        )

    cp_used_vals = [s.checkpoints_used for s in samples if s.checkpoints_used is not None]
    cp_cap_vals = [s.checkpoints_capacity for s in samples if s.checkpoints_capacity is not None]
    kv_perc_vals = [s.kv_cache_usage_perc for s in samples if s.kv_cache_usage_perc is not None]
    gpu_used_vals = [s.gpu_memory_used_mb for s in samples if s.gpu_memory_used_mb is not None]
    gpu_tot_vals = [s.gpu_memory_total_mb for s in samples if s.gpu_memory_total_mb is not None]

    any_avail = any(d.status == "available" for d in all_deltas.values()) or bool(
        cp_used_vals or kv_perc_vals or gpu_used_vals
    )
    all_avail = all(d.status == "available" for d in core_deltas.values())
    if counter_resets:
        telem_status: Literal["available", "partial", "unavailable", "counter_reset"] = (
            "counter_reset"
        )
    elif all_avail:
        telem_status = "available"
    elif any_avail:
        telem_status = "partial"
    else:
        telem_status = "unavailable"

    return PhaseTelemetryDelta(
        phase=phase,
        telemetry_status=telem_status,
        kv_evictions=kv_ev,
        checkpoint_reclaims=reclaim,
        active_tail_evictions=active_tail,
        unhit_leaf_evictions=unhit_leaf,
        reused_leaf_evictions=reused_leaf,
        soft_pinned_evictions=soft_pinned,
        prefix_cache_queries=queries,
        prefix_cache_hits=hits,
        preemptions=preemptions,
        peak_checkpoints_used=max(cp_used_vals) if cp_used_vals else None,
        checkpoints_capacity=max(cp_cap_vals) if cp_cap_vals else None,
        peak_kv_cache_usage_perc=round(max(kv_perc_vals), 4) if kv_perc_vals else None,
        peak_gpu_memory_used_mb=round(max(gpu_used_vals), 2) if gpu_used_vals else None,
        gpu_memory_total_mb=round(max(gpu_tot_vals), 2) if gpu_tot_vals else None,
        eviction_attribution=attribution,
        counter_resets=counter_resets,
    )
