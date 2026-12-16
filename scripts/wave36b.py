"""Run one isolated diagnostic cell or summarize a complete Wave 36B matrix."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evalith.endurance import (
    compute_report_integrity_sha256,
    load_endurance_report,
)

CELLS = {
    "5090-lru": ("RTX5090", "zstep", "lru"),
    "6000d-lru": ("RTX6000D", "zstep", "lru"),
    "6000d-2q": ("RTX6000D", "zstep", "2q"),
    "6000d-slru": ("RTX6000D", "zstep", "slru"),
    "6000d-xengine": ("RTX6000D", "xengine", None),
    "6000d-sglang": ("RTX6000D", "sglang", None),
}


def command(args):
    hardware, engine, policy = CELLS[args.cell]
    cmd = [
        sys.executable,
        "-m",
        "evalith",
        "endurance",
        "--profile",
        "agent_4x64k",
        "--series-mode",
        "tool_use",
        "--diagnostic",
        "--no-enable-thinking",
        "--cache-state",
        "clean_start",
        "--apc-mode",
        "required",
        "--max-model-len",
        "256000",
        "--kv-cache-capacity-tokens",
        "320000",
        "--duration-s",
        str(args.minutes * 60),
        "--seed",
        str(args.seed),
        "--engine",
        engine,
        "--hardware",
        hardware,
        "--tp-size",
        "8",
        "--output",
        str(args.directory / f"{args.cell}.json"),
    ]
    for key in (
        "endpoint",
        "model",
        "version",
        "metrics_url",
        "gpu_telemetry_url",
        "cold_control_endpoint",
        "tested_patch",
    ):
        if value := getattr(args, key):
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    if policy:
        cmd.extend(["--apc-eviction-policy", policy])
    return cmd


def summarize(directory):
    rows = {}
    workload = build = None
    for cell, expected in CELLS.items():
        report = load_endurance_report(directory / f"{cell}.json")
        fp = report.manifest.fingerprint
        series = report.series["tool_use"]
        if compute_report_integrity_sha256(report) != report.manifest.integrity_sha256:
            raise ValueError(f"{cell} report integrity mismatch")
        if (fp.hardware, fp.engine, fp.extra_flags.get("apc_eviction_policy")) != expected:
            raise ValueError(f"{cell} fingerprint mismatch")
        if not (
            report.passed
            and series.passed
            and series.duration_satisfied
            and not series.partial_run
            and fp.tp_size == 8
            and report.plan.profile_name == "agent_4x64k"
            and 1800 <= report.plan.endurance_duration_s <= 3600
        ):
            raise ValueError(f"{cell} incomplete or failed, retain raw diagnostics")
        key = (fp.model, report.plan, series.cold_control_input_mode, series.workload_spec_sha256)
        if workload is not None and workload != key:
            raise ValueError(f"{cell} workload mismatch")
        workload = key
        if fp.engine == "zstep":
            identity = (fp.version, fp.extra_flags.get("patch_sha256"))
            if build is not None and build != identity:
                raise ValueError(f"{cell} zstep build mismatch")
            build = identity
        rows[cell] = {
            "fingerprint": fp.model_dump(),
            "cycles": series.cycles_completed,
            "output_tps": (
                series.tokens.generated_tokens / series.measured_wall_s
                if series.measured_wall_s > 0 else None
            ),
            "warm_ttft_ms": series.overall_warm_ttft_ms.model_dump(),
            "cold_ttft_ms": series.overall_cold_ttft_ms.model_dump(),
            "tpot_ms": series.overall_tpot_ms.model_dump(),
            "task_s": series.overall_task_completion_s.model_dump(),
            "successful_tasks_per_hour": series.successful_tasks_per_hour,
            "goodput_per_hour": series.slo_goodput_tasks_per_hour,
            "recomputation": series.estimated_recomputation.model_dump(),
            "pressure": series.pressure_evidence.model_dump(),
            "drift": series.window_drift.model_dump(),
            "telemetry": {
                k: p.telemetry.model_dump() if p.telemetry else None
                for k, p in series.phases.items()
            },
        }
    return {"diagnostic_only": True, "cells": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("cell", choices=CELLS)
    run.add_argument("directory", type=Path)
    for option in ("endpoint", "model", "version", "metrics-url", "gpu-telemetry-url"):
        run.add_argument("--" + option, required=True)
    run.add_argument("--cold-control-endpoint")
    run.add_argument("--tested-patch", type=Path)
    run.add_argument("--minutes", type=int, choices=(30, 60), default=30)
    run.add_argument("--seed", type=int, default=42)
    sub.add_parser("summary").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "summary":
        print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    sys.exit(subprocess.call(command(args)))


if __name__ == "__main__":
    main()
