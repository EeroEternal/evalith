"""Command-line interface for Evalith."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from evalith import __version__
from evalith.agent_trace import run_agent_trace_suite
from evalith.analyze import analyze_ledger, load_ledger, render_analysis_markdown
from evalith.client import OpenAIEndpointClient
from evalith.compare import (
    detect_receipt_baseline_drift,
    evaluate_verdict,
    load_receipt,
    render_markdown_report,
    save_receipt,
)
from evalith.deploy import RemoteDockerSandbox, RemoteHostConfig
from evalith.endurance import (
    EndurancePlan,
    builtin_endurance_profile,
    endurance_report_to_receipt,
    load_endurance_report,
    run_endurance_benchmark,
    save_endurance_report,
)
from evalith.endurance_compare import (
    EnduranceComparisonPolicy,
    PairedEnduranceRun,
    certify_endurance_runs,
    compare_endurance_runs,
    render_endurance_comparison_markdown,
)
from evalith.funnel import run_multi_fidelity_funnel
from evalith.gates import run_gate_suite
from evalith.gdrive_sync import GDriveArchiveSync
from evalith.infra_cli import app as infra_app
from evalith.logprob_probe import (
    calibrate_incumbent_noise_floor,
    capture_logprob_fingerprint,
    capture_teacher_forced_logprob_fingerprint,
    compare_logprob_fingerprints,
    load_logprob_fingerprint,
    save_logprob_fingerprint,
)
from evalith.long_agent import LongAgentPlan, run_long_agent
from evalith.privacy import find_privacy_violations, sanitize_text
from evalith.runner import (
    probe_render_fingerprint,
    run_suite_with_gates,
)
from evalith.schema import (
    AgentTraceSloSpec,
    EngineFingerprint,
    GateConfig,
    GateSuiteResult,
    ReceiptV1,
    RegressionPolicy,
    SloSpec,
    VerdictStatus,
)
from evalith.suites import list_builtin_suites, load_deploy_profile, load_suite
from evalith.telemetry import (
    CompositeTelemetryAdapter,
    JsonTelemetryAdapter,
    NullTelemetryAdapter,
    PrometheusMetricsAdapter,
    TelemetryAdapter,
)

app = typer.Typer(
    name="evalith",
    help="Engine-agnostic LLM inference gain evaluator and fail-stop correctness judge.",
    no_args_is_help=True,
)
app.add_typer(infra_app, name="infra")
console = Console()


@app.command("package-replay")
def package_replay_cmd(
    observations: Path, workload: Path, tokenizer: Path, candidate: Path, output: Path
) -> None:
    """Hash measured inputs and write a new replay sidecar, including failed runs."""
    from evalith.replay import package_replay

    receipt = package_replay(observations, workload, tokenizer, candidate)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, sort_keys=True) + "\n")


@app.command("suites")
def suites_cmd() -> None:
    """List built-in declarative benchmark & gate suites."""
    table = Table(title="Built-in Evalith Suites")
    table.add_column("Suite ID", style="cyan")
    table.add_column("Gates", justify="right")
    table.add_column("Scenarios", justify="right")
    table.add_column("Description")
    for sid in list_builtin_suites():
        spec = load_suite(sid)
        table.add_row(sid, str(len(spec.gates)), str(len(spec.scenarios)), spec.description)
    console.print(table)


@app.command("greedy-probe")
def greedy_probe_cmd(
    endpoint: str,
    model: str,
    prompt: str,
    repeats: int = 3,
    max_tokens: int = 128,
    tools: bool = False,
    compare_serial: bool = False,
    reference: Annotated[Path | None, typer.Option(exists=True, dir_okay=False, readable=True)] = None,
    companion: Annotated[list[str] | None, typer.Option(help="Concurrent prompt, repeatable")] = None,
    api_key: Annotated[str | None, typer.Option(envvar="EVALITH_API_KEY")] = None,
) -> None:
    """Compare repeated streamed replies and optionally exercise a two-turn tool call."""
    from evalith.greedy_probe import batch_divergence, repeat_probe, tool_roundtrip
    from evalith.greedy_reference import StableRun, compare_reference, workload_sha256

    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    if compare_serial and not companion:
        raise typer.BadParameter("--compare-serial requires at least one --companion")
    prompts = (prompt, *(companion or ()))
    workload = workload_sha256(model, prompts, max_tokens, repeats)
    if reference is not None:
        reference_bytes = reference.read_bytes()
        try:
            previous = json.loads(reference_bytes)
            if not all(section["passed"] is True for section in previous.values()):
                raise ValueError("Reference contains a failed check")
            baseline = StableRun.model_validate(previous["greedy"])
        except (ValueError, TypeError, KeyError, AttributeError):
            raise typer.BadParameter("Invalid or incomplete greedy reference") from None
        if (
            baseline.workload_sha256 != workload
            or baseline.concurrency != len(prompts)
            or baseline.repeats != repeats
            or any(row.output_tokens > max_tokens for row in baseline.samples)
        ):
            raise typer.BadParameter("Greedy workload differs from reference")
    probe_result = repeat_probe(
        client, prompt, repeats=repeats, max_tokens=max_tokens, companions=tuple(companion or ())
    )
    probe_result.update(workload_sha256=workload, repeats=repeats)
    report = {"greedy": probe_result}
    if reference is not None:
        comparison = (
            compare_reference(baseline, StableRun.model_validate(probe_result))
            if probe_result["passed"]
            else {"passed": False, "reason": "candidate_failed"}
        )
        comparison["reference_sha256"] = hashlib.sha256(reference_bytes).hexdigest()
        report["reference"] = comparison
    if compare_serial:
        report["batch_divergence"] = batch_divergence(
            client, prompt, companions=tuple(companion or ()), repeats=repeats, max_tokens=max_tokens
        )
    if tools:
        report["tools"] = tool_roundtrip(client)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))
    if not all(probe["passed"] for probe in report.values()):
        raise typer.Exit(code=1)


@app.command("gate")
def gate_cmd(
    endpoint: str = typer.Option(..., "--endpoint", help="OpenAI-compatible base URL."),
    model: str = typer.Option(..., "--model", help="Served model name."),
    suite: str = typer.Option("qwen4_plan1_plan2", "--suite", help="Suite ID or YAML/JSON path."),
    api_key: str | None = typer.Option(None, "--api-key", envvar="EVALITH_API_KEY"),
    fail_fast: bool = typer.Option(False, "--fail-fast", help="Stop on first failed gate."),
    allow_inferred_apc: bool = typer.Option(
        False,
        "--allow-inferred-apc",
        help="Accept warm/cold speedup <= 0.55x when an engine omits OpenAI cached_tokens telemetry.",
    ),
) -> None:
    """Run fail-stop correctness, repeated-key needle, long-context, and APC gates only."""
    spec = load_suite(suite)
    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    if not client.check_health():
        console.print(f"[red]Endpoint unhealthy or unreachable: {endpoint}[/red]")
        raise typer.Exit(code=2)

    res = run_gate_suite(
        client,
        spec.gates or None,
        fail_fast=fail_fast,
        allow_inferred_apc=allow_inferred_apc,
    )
    _print_gate_table(res)
    if not res.passed:
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    endpoint: str = typer.Option(..., "--endpoint", help="OpenAI-compatible base URL."),
    model: str = typer.Option(..., "--model", help="Served model name."),
    suite: str = typer.Option("qwen4_plan1_plan2", "--suite", help="Suite ID or YAML/JSON path."),
    engine: str = typer.Option("zstep", "--engine", help="Engine label (zstep, xengine, vllm)."),
    version: str = typer.Option("dev", "--version", help="Engine version or git SHA."),
    hardware: str = typer.Option("unknown", "--hardware", help="Hardware label, e.g. ppu-zw810e."),
    tp_size: int = typer.Option(1, "--tp-size", min=1),
    api_key: str | None = typer.Option(None, "--api-key", envvar="EVALITH_API_KEY"),
    skip_gates: bool = typer.Option(False, "--skip-gates", help="Skip accuracy gates (not allowed for ACCEPTED verdicts)."),
    incumbent: Path | None = typer.Option(None, "--incumbent", help="Baseline ReceiptV1 JSON."),
    competitor: Path | None = typer.Option(None, "--competitor", help="Competitor ReceiptV1 JSON."),
    save_receipt_path: Path | None = typer.Option(None, "--save-receipt", help="Output ReceiptV1 JSON path."),
    ledger_path: Path | None = typer.Option(None, "--ledger", help="Optional append-only JSONL ledger."),
    markdown_out: Path | None = typer.Option(None, "--markdown-out", help="Optional PR Markdown output."),
    max_tps_regression: float = typer.Option(3.0, "--max-tps-regression"),
    min_tps_gain: float = typer.Option(1.0, "--min-tps-gain"),
    max_itl_p99_regression: float = typer.Option(25.0, "--max-itl-p99-regression"),
    max_itl_p99_ms: float | None = typer.Option(None, "--max-itl-p99-ms"),
    slo_ttft_ms: float | None = typer.Option(None, "--slo-ttft-ms"),
    slo_tpot_ms: float | None = typer.Option(None, "--slo-tpot-ms"),
    slo_e2el_ms: float | None = typer.Option(None, "--slo-e2el-ms"),
    slo_sse_gap_p99_ms: float | None = typer.Option(None, "--slo-sse-gap-p99-ms"),
    slo_sse_gap_max_ms: float | None = typer.Option(None, "--slo-sse-gap-max-ms"),
    min_slo_pass_rate: float | None = typer.Option(None, "--min-slo-pass-rate"),
    require_zero_recompilations: bool = typer.Option(
        False,
        "--require-zero-recompilations",
        help="Fail-stop if Triton JIT recompilations increase during the benchmark run.",
    ),
    health_generate_probe: bool = typer.Option(
        False,
        "--health-generate-probe",
        help="Run /health_generate live generation liveness probe and persist in ReceiptV1.gates.",
    ),
    allow_unsupported_health_generate: bool = typer.Option(
        False,
        "--allow-unsupported-health-generate",
        help="Tolerate HTTP 404/405 from /health_generate on legacy engines (5xx/unhealthy still fails).",
    ),
    kv_checksum_ref: Path | None = typer.Option(
        None,
        "--kv-checksum-ref",
        help="Reference JSON file of KV + Mamba/GDN state checksums to verify parity.",
    ),
    kv_checksum_restored: Path | None = typer.Option(
        None,
        "--kv-checksum-restored",
        help="Optional restored KV checksum JSON file (defaults to fetching /v1/kv_checksums).",
    ),
    metrics_url: str | None = typer.Option(
        None,
        "--metrics-url",
        help="Optional Prometheus /metrics URL for rf1 probing and zero-recompilation gate.",
    ),
    strict_evidence: bool = typer.Option(False, "--strict-evidence"),
    allow_inferred_apc: bool = typer.Option(False, "--allow-inferred-apc"),
) -> None:
    """Run fail-stop gates + declarative serving matrix and emit sanitized Receipt v1 + verdict."""
    spec = load_suite(suite)
    run_id = uuid.uuid4().hex[:10]
    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    if not client.check_health():
        console.print(f"[red]Endpoint unhealthy or unreachable: {endpoint}[/red]")
        raise typer.Exit(code=2)

    def _on_scenario(m) -> None:
        console.print(
            f"[cyan]{m.scenario_id:20s}[/cyan] | in={m.avg_input_tokens:6.0f} "
            f"hit={m.avg_cached_tokens:6.0f} | TTFT={m.ttft_mean_ms:7.1f}ms "
            f"| TPOT={m.tpot_mean_ms:5.2f}ms | TPS={m.output_tps:7.1f} tok/s | wall={m.wall_s:5.2f}s"
        )

    slo_override = (
        SloSpec(
            ttft_ms=slo_ttft_ms,
            tpot_ms=slo_tpot_ms,
            e2el_ms=slo_e2el_ms,
            sse_gap_p99_ms=slo_sse_gap_p99_ms,
            sse_gap_max_ms=slo_sse_gap_max_ms,
        )
        if any(
            v is not None
            for v in (slo_ttft_ms, slo_tpot_ms, slo_e2el_ms, slo_sse_gap_p99_ms, slo_sse_gap_max_ms)
        )
        else None
    )
    gate_cfg_updates: dict[str, object] = {}
    if require_zero_recompilations:
        gate_cfg_updates["require_zero_recompilations"] = True
    if health_generate_probe:
        gate_cfg_updates["health_generate_probe"] = True
    if allow_unsupported_health_generate:
        gate_cfg_updates["allow_unsupported_health_generate"] = True
    if kv_checksum_ref is not None:
        gate_cfg_updates["kv_checksum_ref"] = str(kv_checksum_ref)
    if kv_checksum_restored is not None:
        gate_cfg_updates["kv_checksum_restored"] = str(kv_checksum_restored)
    if metrics_url is not None:
        gate_cfg_updates["metrics_url"] = metrics_url
    gate_cfg = GateConfig(**gate_cfg_updates) if gate_cfg_updates else None

    fp = EngineFingerprint(
        engine=engine,
        version=version,
        model=model,
        hardware=hardware,
        tp_size=tp_size,
    )
    receipt, aborted_on_gate = run_suite_with_gates(
        client,
        spec,
        fp,
        run_id=run_id,
        evalith_version=__version__,
        skip_gates=skip_gates,
        allow_inferred_apc=allow_inferred_apc,
        slo_override=slo_override,
        gate_config=gate_cfg,
        progress_cb=_on_scenario,
        gate_table_cb=_print_gate_table,
    )
    if save_receipt_path is not None:
        receipt = save_receipt(receipt, save_receipt_path, ledger_path=ledger_path)

    if aborted_on_gate:
        console.print("[red]Fail-stop: gate failed; aborting benchmark run.[/red]")
        raise typer.Exit(code=1)

    inc_rec = load_receipt(incumbent) if incumbent is not None else None
    comp_rec = load_receipt(competitor) if competitor is not None else None
    policy = RegressionPolicy(
        max_tps_regression_pct=max_tps_regression,
        max_itl_p99_regression_pct=max_itl_p99_regression,
        max_itl_p99_absolute_ms=max_itl_p99_ms,
        min_weighted_tps_gain_pct=min_tps_gain,
        min_slo_pass_rate=min_slo_pass_rate,
        strict_evidence=strict_evidence,
        require_gates_pass=not skip_gates,
    )
    weights = {s.scenario_id: s.weight for s in spec.scenarios}
    verdict = evaluate_verdict(
        receipt,
        incumbent=inc_rec,
        competitor=comp_rec,
        policy=policy,
        scenario_weights=weights,
        trusted_suite=spec,
        effective_slo_override=slo_override,
    )
    md = render_markdown_report(receipt, verdict, incumbent=inc_rec, competitor=comp_rec)
    console.print("\n" + md)
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    if verdict.status == VerdictStatus.REJECTED:
        raise typer.Exit(code=1)


@app.command("long-agent")
def long_agent_cmd(
    output: Annotated[Path, typer.Option("--output", help="New JSON diagnostic report.")],
    endpoint: Annotated[str, typer.Option("--endpoint", help="Base URL without /v1.")],
    model: Annotated[str, typer.Option("--model")],
    contexts: Annotated[
        str, typer.Option("--contexts", help="Initial prompt token targets.")
    ] = "8192,32768",
    sessions: Annotated[
        int, typer.Option("--sessions", help="Independent sessions per context.")
    ] = 3,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 1,
    hops: Annotated[int, typer.Option("--hops", help="Expected tool calls per session.")] = 3,
    result_tokens: Annotated[
        int, typer.Option("--result-tokens", help="Approximate notes per tool.")
    ] = 256,
    max_tokens: Annotated[int, typer.Option("--max-tokens", help="Per model response.")] = 512,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    enable_thinking: Annotated[
        bool | None,
        typer.Option(
            "--enable-thinking/--no-enable-thinking",
            help="Optional chat_template_kwargs.enable_thinking toggle for reasoning models.",
        ),
    ] = None,
    apc_mode: Annotated[
        str,
        typer.Option(
            "--apc-mode",
            help="APC policy: required (fail on miss), diagnostic (record misses), or off.",
        ),
    ] = "required",
    shared_prefix: Annotated[
        bool,
        typer.Option(
            "--shared-prefix/--no-shared-prefix",
            help="Share the long archive prefix across sessions within each context tier.",
        ),
    ] = False,
    engine: Annotated[str, typer.Option("--engine")] = "unknown",
    version: Annotated[str, typer.Option("--version")] = "unknown",
    hardware: Annotated[str, typer.Option("--hardware")] = "unknown",
    api_key: Annotated[str | None, typer.Option("--api-key", envvar="EVALITH_API_KEY")] = None,
) -> None:
    """Run mandatory gates, then long-context retrieval and multi-turn tool use."""
    try:
        plan = LongAgentPlan(
            contexts=tuple(int(n) for n in contexts.split(",")),
            sessions=sessions,
            concurrency=concurrency,
            hops=hops,
            result_tokens=result_tokens,
            max_tokens=max_tokens,
            seed=seed,
            enable_thinking=enable_thinking,
            apc_mode=apc_mode,
            shared_prefix=shared_prefix,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output.exists():
        raise typer.BadParameter("Use a new report path", param_hint="--output")
    output.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    report = run_long_agent(client, plan)
    report.update(engine=engine, version=version, hardware=hardware)
    for label in ("engine", "version", "hardware", "model"):
        report[label] = sanitize_text(report[label])
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        console.print("[red]Long-agent failed. See failed_gates or session errors in report.[/red]")
        raise typer.Exit(code=1)
    for tier in report["tiers"]:
        stats = tier["summary"]
        tpot_p50 = stats["tpot_ms"]["p50"] if stats["tpot_ms"] else 0.0
        tpot_p95 = stats["tpot_ms"]["p95"] if stats["tpot_ms"] else 0.0
        console.print(
            f"{tier['context']} tokens | P50 first/follow-up TTFT "
            f"{stats['first_ttft_ms']['p50']:.1f}/{stats['followup_ttft_ms']['p50']:.1f} ms | "
            f"TPOT P50/P95 {tpot_p50:.2f}/{tpot_p95:.2f} ms | "
            f"Output TPS {stats['output_tps']:.2f} | "
            f"follow-up cache {stats['followup_cache_ratio']:.1%} "
            f"(misses={stats['cache_miss_turns']}) | "
            f"{stats['completed_tasks_per_min']:.2f} tasks/min"
        )


@app.command("endurance")
def endurance_cmd(
    output: Annotated[
        Path, typer.Option("--output", help="New append-only JSON path for evalith.endurance.v1.")
    ],
    endpoint: Annotated[str, typer.Option("--endpoint", help="OpenAI-compatible base URL.")],
    model: Annotated[str, typer.Option("--model", help="Served model ID.")],
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help=(
                "Built-in endurance profile: smoke, endurance_64k_30m, endurance_64k_60m, "
                "agent_4x48k, agent_4x64k, agent_4x74k_pressure, agent_shared_repo, "
                "agent_cache_pollution."
            ),
        ),
    ] = "smoke",
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional EndurancePlan YAML/JSON overriding --profile."),
    ] = None,
    series_mode: Annotated[
        str | None,
        typer.Option("--series-mode", help="Result series: tool_use, synthetic_replay, or both."),
    ] = None,
    cache_state: Annotated[
        str | None,
        typer.Option("--cache-state", help="Initial server cache state: clean_start or preloaded."),
    ] = None,
    diagnostic: Annotated[
        bool | None,
        typer.Option(
            "--diagnostic/--no-diagnostic",
            help="Mark run diagnostic-only (cannot certify a winner in AB/BA comparison).",
        ),
    ] = None,
    target_context_tokens: Annotated[int | None, typer.Option("--target-context-tokens")] = None,
    interleaved_sessions: Annotated[int | None, typer.Option("--interleaved-sessions")] = None,
    shared_prefix_sessions: Annotated[int | None, typer.Option("--shared-prefix-sessions")] = None,
    shared_prefix_tokens: Annotated[int | None, typer.Option("--shared-prefix-tokens")] = None,
    turns_per_session: Annotated[int | None, typer.Option("--turns-per-session")] = None,
    concurrency: Annotated[int | None, typer.Option("--concurrency")] = None,
    duration_s: Annotated[float | None, typer.Option("--duration-s")] = None,
    min_cycles: Annotated[int | None, typer.Option("--min-cycles")] = None,
    max_cycles: Annotated[int | None, typer.Option("--max-cycles")] = None,
    window_s: Annotated[float | None, typer.Option("--window-s")] = None,
    max_tokens: Annotated[int | None, typer.Option("--max-tokens")] = None,
    seed: Annotated[int | None, typer.Option("--seed")] = None,
    ttft_slo_ms: Annotated[float | None, typer.Option("--ttft-slo-ms")] = None,
    tpot_slo_ms: Annotated[float | None, typer.Option("--tpot-slo-ms")] = None,
    max_model_len: Annotated[int | None, typer.Option("--max-model-len")] = None,
    kv_cache_capacity_tokens: Annotated[
        int | None, typer.Option("--kv-cache-capacity-tokens")
    ] = None,
    generation_headroom_tokens: Annotated[
        int | None, typer.Option("--generation-headroom-tokens")
    ] = None,
    max_gpu_memory_mb: Annotated[float | None, typer.Option("--max-gpu-memory-mb")] = None,
    enable_thinking: Annotated[
        bool | None,
        typer.Option("--enable-thinking/--no-enable-thinking"),
    ] = None,
    apc_mode: Annotated[str | None, typer.Option("--apc-mode")] = None,
    min_warm_cache_hit_ratio: Annotated[
        float | None, typer.Option("--min-warm-cache-hit-ratio")
    ] = None,
    cold_control_endpoint: Annotated[
        str | None,
        typer.Option(
            "--cold-control-endpoint",
            help=(
                "Optional isolated cold endpoint for Phase 5 fork parity "
                "(sends byte-exact fork messages without single-endpoint isolation framing)."
            ),
        ),
    ] = None,
    tested_patch: Annotated[
        Path | None,
        typer.Option("--tested-patch", exists=True, dir_okay=False, readable=True,
                     help="Exact patch used to build the isolated endpoint. Only its digest is recorded."),
    ] = None,
    apc_eviction_policy: Annotated[
        str | None, typer.Option("--apc-eviction-policy", help="Record the server policy, without changing it.")
    ] = None,
    skip_canonical_gates: Annotated[bool, typer.Option("--skip-canonical-gates")] = False,
    allow_inferred_apc: Annotated[bool, typer.Option("--allow-inferred-apc")] = False,
    metrics_url: Annotated[
        str | None,
        typer.Option(
            "--metrics-url",
            help="Optional Prometheus /metrics URL for engine eviction/reclaim counter deltas.",
        ),
    ] = None,
    gpu_telemetry_url: Annotated[
        str | None,
        typer.Option(
            "--gpu-telemetry-url",
            help="Optional JSON telemetry URL providing gpu_memory_used_mb / gpu_memory_total_mb.",
        ),
    ] = None,
    engine: Annotated[str, typer.Option("--engine")] = "zstep",
    version: Annotated[str, typer.Option("--version")] = "dev",
    hardware: Annotated[str, typer.Option("--hardware")] = "unknown",
    tp_size: Annotated[int, typer.Option("--tp-size", min=1)] = 1,
    save_receipt_path: Annotated[
        Path | None,
        typer.Option(
            "--save-receipt",
            help="Output sanitized evalith.receipt.v1 JSON consumable by Evolith.",
        ),
    ] = None,
    ledger_path: Annotated[
        Path | None, typer.Option("--ledger", help="Optional append-only ReceiptV1 JSONL ledger.")
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", envvar="EVALITH_API_KEY")] = None,
) -> None:
    """Run the 6-phase APC long-context agent endurance benchmark and emit Evolith receipts."""
    if output.exists():
        raise typer.BadParameter("Use a new report path", param_hint="--output")
    try:
        if config is not None:
            raw = config.read_text(encoding="utf-8")
            if config.suffix.lower() in (".yaml", ".yml"):
                parsed = yaml.safe_load(raw)
            else:
                parsed = json.loads(raw)
            plan = EndurancePlan.model_validate(parsed)
        else:
            plan = builtin_endurance_profile(profile)

        plan_updates: dict[str, object] = {}
        for field_name, val in (
            ("series_mode", series_mode),
            ("cache_state", cache_state),
            ("diagnostic_only", diagnostic),
            ("target_context_tokens", target_context_tokens),
            ("interleaved_sessions", interleaved_sessions),
            ("shared_prefix_sessions", shared_prefix_sessions),
            ("shared_prefix_tokens", shared_prefix_tokens),
            ("turns_per_session", turns_per_session),
            ("concurrency", concurrency),
            ("endurance_duration_s", duration_s),
            ("endurance_min_cycles", min_cycles),
            ("endurance_max_cycles", max_cycles),
            ("time_window_s", window_s),
            ("max_tokens", max_tokens),
            ("seed", seed),
            ("enable_thinking", enable_thinking),
            ("apc_mode", apc_mode),
            ("min_warm_cache_hit_ratio", min_warm_cache_hit_ratio),
        ):
            if val is not None:
                plan_updates[field_name] = val
        if skip_canonical_gates:
            plan_updates["run_canonical_gates"] = False

        budget_updates: dict[str, object] = {}
        for bfield, bval in (
            ("ttft_slo_ms", ttft_slo_ms),
            ("tpot_slo_ms", tpot_slo_ms),
            ("max_model_len", max_model_len),
            ("kv_cache_capacity_tokens", kv_cache_capacity_tokens),
            ("generation_headroom_tokens", generation_headroom_tokens),
            ("max_gpu_memory_mb", max_gpu_memory_mb),
        ):
            if bval is not None:
                budget_updates[bfield] = bval
        if budget_updates:
            plan_updates["budgets"] = plan.budgets.model_copy(update=budget_updates)
        if plan_updates:
            plan = EndurancePlan.model_validate({**plan.model_dump(), **plan_updates})
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    client = OpenAIEndpointClient(
        endpoint, model, api_key=api_key, timeout_s=plan.budgets.request_timeout_s
    )
    cold_client = (
        OpenAIEndpointClient(
            cold_control_endpoint,
            model,
            api_key=api_key,
            timeout_s=plan.budgets.request_timeout_s,
        )
        if cold_control_endpoint
        else None
    )
    adapters: list[TelemetryAdapter] = []
    if metrics_url:
        adapters.append(PrometheusMetricsAdapter(metrics_url, api_key=api_key))
    if gpu_telemetry_url:
        adapters.append(JsonTelemetryAdapter(gpu_telemetry_url, api_key=api_key))
    telemetry: TelemetryAdapter = (
        CompositeTelemetryAdapter(adapters) if len(adapters) > 1
        else (adapters[0] if adapters else NullTelemetryAdapter())
    )

    flags: dict[str, str | int | float | bool] = {}
    if tested_patch is not None:
        patch = tested_patch.read_bytes()
        if not patch.strip():
            raise typer.BadParameter("Expected a nonempty patch", param_hint="--tested-patch")
        flags["patch_sha256"] = hashlib.sha256(patch).hexdigest()
    if apc_eviction_policy is not None:
        flags["apc_eviction_policy"] = sanitize_text(apc_eviction_policy)
    fp = EngineFingerprint(
        engine=sanitize_text(engine),
        version=sanitize_text(version),
        model=sanitize_text(model),
        hardware=sanitize_text(hardware),
        tp_size=tp_size,
        extra_flags=flags,
    )
    report = run_endurance_benchmark(
        client,
        plan,
        fingerprint=fp,
        telemetry=telemetry,
        cold_control_client=cold_client,
        allow_inferred_apc=allow_inferred_apc,
    )
    save_endurance_report(report, output)

    if save_receipt_path is not None or ledger_path is not None:
        receipt = endurance_report_to_receipt(report)
        if save_receipt_path is not None:
            save_receipt(receipt, save_receipt_path, ledger_path=ledger_path)
        elif ledger_path is not None:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(receipt.model_dump_json() + "\n")

    for sname, sres in report.series.items():
        console.print(
            f"[cyan]{sname:16s}[/cyan] | passed={sres.passed} | "
            f"cold TTFT p50={sres.overall_cold_ttft_ms.p50}ms | "
            f"warm TTFT p50/p95/p99={sres.overall_warm_ttft_ms.p50}/"
            f"{sres.overall_warm_ttft_ms.p95}/{sres.overall_warm_ttft_ms.p99}ms | "
            f"goodput={sres.slo_goodput_ratio:.1%} "
            f"({sres.slo_goodput_tasks_per_hour:.1f} tasks/hr) | "
            f"unexercised={len(sres.pressure_evidence.unexercised_paths)}"
        )

    if not report.passed:
        console.print(
            "[red]Endurance benchmark failed required gates; performance admission blocked.[/red]"
        )
        raise typer.Exit(code=1)


@app.command("endurance-compare")
def endurance_compare_cmd(
    candidate: Annotated[
        list[Path],
        typer.Option(
            "--candidate",
            help="Candidate evalith.endurance.v1 JSON path(s), paired in order.",
        ),
    ],
    incumbent: Annotated[
        list[Path],
        typer.Option(
            "--incumbent",
            help="Incumbent evalith.endurance.v1 JSON path(s), paired in order.",
        ),
    ],
    orders: Annotated[
        str,
        typer.Option(
            "--orders",
            help="Comma-separated AB/BA order tags matching pair count (e.g. AB,BA).",
        ),
    ] = "AB,BA",
    min_pairs: Annotated[int, typer.Option("--min-pairs", min=1)] = 2,
    require_ab_ba: Annotated[bool, typer.Option("--require-ab-ba/--no-require-ab-ba")] = True,
    min_warm_samples: Annotated[int, typer.Option("--min-warm-samples", min=1)] = 20,
    max_warm_p50_reg: Annotated[float, typer.Option("--max-warm-p50-reg")] = 5.0,
    max_warm_p95_reg: Annotated[float, typer.Option("--max-warm-p95-reg")] = 10.0,
    max_warm_p99_reg: Annotated[float, typer.Option("--max-warm-p99-reg")] = 15.0,
    max_tpot_p95_reg: Annotated[float, typer.Option("--max-tpot-p95-reg")] = 5.0,
    max_goodput_reg: Annotated[float, typer.Option("--max-goodput-reg")] = 3.0,
    min_goodput_gain: Annotated[float, typer.Option("--min-goodput-gain")] = 1.0,
    min_warm_ttft_improvement: Annotated[
        float, typer.Option("--min-warm-ttft-improvement")
    ] = 2.0,
    max_gpu_memory_mb: Annotated[float | None, typer.Option("--max-gpu-memory-mb")] = None,
    require_exercised_pressure: Annotated[
        bool, typer.Option("--require-exercised-pressure")
    ] = False,
    json_out: Annotated[Path | None, typer.Option("--json-out")] = None,
    cert_out: Annotated[
        Path | None,
        typer.Option(
            "--cert-out",
            help="Optional output path for evalith.endurance_certification.v1 JSON receipt.",
        ),
    ] = None,
    markdown_out: Annotated[Path | None, typer.Option("--markdown-out")] = None,
) -> None:
    """Compare candidate vs incumbent endurance reports across repeated AB/BA pairs."""
    if len(candidate) != len(incumbent) or not candidate:
        raise typer.BadParameter(
            "Provide equal non-zero counts of --candidate and --incumbent files."
        )
    parsed_orders: list[str] = [tok.strip().upper() for tok in orders.split(",") if tok.strip()]
    if len(parsed_orders) != len(candidate) or any(o not in ("AB", "BA") for o in parsed_orders):
        raise typer.BadParameter(
            f"--orders must provide {len(candidate)} AB/BA entries (got {orders!r})."
        )

    pairs = [
        PairedEnduranceRun(
            order="AB" if order_tag == "AB" else "BA",
            candidate=load_endurance_report(c_path),
            incumbent=load_endurance_report(i_path),
        )
        for c_path, i_path, order_tag in zip(candidate, incumbent, parsed_orders, strict=True)
    ]
    policy = EnduranceComparisonPolicy(
        min_ab_ba_pairs=min_pairs,
        require_ab_ba_order=require_ab_ba,
        min_warm_samples_per_run=min_warm_samples,
        max_warm_ttft_p50_regression_pct=max_warm_p50_reg,
        max_warm_ttft_p95_regression_pct=max_warm_p95_reg,
        max_warm_ttft_p99_regression_pct=max_warm_p99_reg,
        max_tpot_p95_regression_pct=max_tpot_p95_reg,
        max_goodput_regression_pct=max_goodput_reg,
        min_goodput_gain_pct=min_goodput_gain,
        min_warm_ttft_improvement_pct=min_warm_ttft_improvement,
        max_gpu_memory_mb=max_gpu_memory_mb,
        require_exercised_pressure=require_exercised_pressure,
    )
    if cert_out is not None:
        cert = certify_endurance_runs(pairs, policy=policy)
        verdict = cert.verdict
    else:
        cert = None
        verdict = compare_endurance_runs(pairs, policy=policy)
    md = render_endurance_comparison_markdown(verdict)
    console.print(md)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if cert_out is not None and cert is not None:
        cert_out.parent.mkdir(parents=True, exist_ok=True)
        cert_out.write_text(cert.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    if verdict.status == VerdictStatus.REJECTED:
        raise typer.Exit(code=1)
    if verdict.status == VerdictStatus.INCONCLUSIVE:
        raise typer.Exit(code=2)


@app.command("agent-trace")
def agent_trace_cmd(
    endpoint: str = typer.Option(..., "--endpoint", help="OpenAI-compatible base URL."),
    model: str = typer.Option(..., "--model", help="Served model name."),
    suite: str = typer.Option("agent_trace_slo", "--suite", help="Suite ID or YAML/JSON path."),
    engine: str = typer.Option("zstep", "--engine", help="Engine label (zstep, xengine, vllm)."),
    version: str = typer.Option("dev", "--version", help="Engine version or git SHA."),
    hardware: str = typer.Option("unknown", "--hardware", help="Hardware label."),
    tp_size: int = typer.Option(1, "--tp-size", min=1),
    api_key: str | None = typer.Option(None, "--api-key", envvar="EVALITH_API_KEY"),
    skip_gates: bool = typer.Option(False, "--skip-gates"),
    ttft_slo_ms: float | None = typer.Option(None, "--ttft-slo-ms"),
    tpot_slo_ms: float | None = typer.Option(None, "--tpot-slo-ms"),
    num_sessions: int | None = typer.Option(None, "--num-sessions", min=1),
    turns_per_session: int | None = typer.Option(None, "--turns-per-session", min=2),
    incumbent: Path | None = typer.Option(None, "--incumbent"),
    competitor: Path | None = typer.Option(None, "--competitor"),
    save_receipt_path: Path | None = typer.Option(None, "--save-receipt"),
    ledger_path: Path | None = typer.Option(None, "--ledger"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
    allow_inferred_apc: bool = typer.Option(False, "--allow-inferred-apc"),
) -> None:
    """Run fail-stop gates + multi-turn agent-trace Strict SLO Goodput replay."""
    spec = load_suite(suite)
    trace_spec = spec.agent_trace or AgentTraceSloSpec()
    updates: dict[str, object] = {}
    if ttft_slo_ms is not None:
        updates["ttft_slo_ms"] = ttft_slo_ms
    if tpot_slo_ms is not None:
        updates["tpot_slo_ms"] = tpot_slo_ms
    if num_sessions is not None:
        updates["num_sessions"] = num_sessions
    if turns_per_session is not None:
        updates["turns_per_session"] = turns_per_session
    if updates:
        trace_spec = trace_spec.model_copy(update=updates)

    run_id = uuid.uuid4().hex[:10]
    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    if not client.check_health():
        console.print(f"[red]Endpoint unhealthy or unreachable: {endpoint}[/red]")
        raise typer.Exit(code=2)

    if skip_gates:
        gate_res = GateSuiteResult(passed=False, failed_case_ids=["gates_skipped"])
    else:
        gate_res = run_gate_suite(
            client,
            spec.gates or None,
            fail_fast=False,
            allow_inferred_apc=allow_inferred_apc,
        )
        _print_gate_table(gate_res)
        if not gate_res.passed:
            console.print("[red]Fail-stop: accuracy/APC gate failed; aborting agent-trace run.[/red]")
            raise typer.Exit(code=1)

    metrics = run_agent_trace_suite(
        client,
        trace_spec,
        suite_id=spec.suite_id,
        tp_size=tp_size,
        run_nonce=run_id,
    )
    render_fp = probe_render_fingerprint(client)
    receipt = ReceiptV1(
        evalith_version=__version__,
        run_id=run_id,
        suite_id=spec.suite_id,
        suite_digest=spec.compute_digest(),
        protocol_version=spec.protocol_version,
        fingerprint=EngineFingerprint(
            engine=engine,
            version=version,
            model=model,
            hardware=hardware,
            tp_size=tp_size,
            render_fingerprint=render_fp,
        ),
        render_fingerprint=render_fp,
        gates=gate_res,
        agent_trace=metrics,
    )
    if save_receipt_path is not None:
        receipt = save_receipt(receipt, save_receipt_path, ledger_path=ledger_path)

    inc_rec = load_receipt(incumbent) if incumbent is not None else None
    comp_rec = load_receipt(competitor) if competitor is not None else None
    policy = RegressionPolicy(require_gates_pass=not skip_gates)
    verdict = evaluate_verdict(
        receipt,
        incumbent=inc_rec,
        competitor=comp_rec,
        policy=policy,
        trusted_suite=spec,
    )
    md = render_markdown_report(receipt, verdict, incumbent=inc_rec, competitor=comp_rec)
    console.print("\n" + md)
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    if verdict.status == VerdictStatus.REJECTED:
        raise typer.Exit(code=1)


@app.command("compare")
def compare_cmd(
    candidate: Path = typer.Argument(..., help="Candidate ReceiptV1 JSON."),
    incumbent: Path | None = typer.Option(None, "--incumbent", help="Incumbent ReceiptV1 JSON."),
    competitor: Path | None = typer.Option(None, "--competitor", help="Competitor ReceiptV1 JSON."),
    suite: str | None = typer.Option(
        None,
        "--suite",
        help="Authoritative SuiteSpec name or YAML/JSON path for trusted contract validation.",
    ),
    max_tps_regression: float = typer.Option(3.0, "--max-tps-regression"),
    min_tps_gain: float = typer.Option(1.0, "--min-tps-gain"),
    max_itl_p99_regression: float = typer.Option(25.0, "--max-itl-p99-regression"),
    max_itl_p99_ms: float | None = typer.Option(None, "--max-itl-p99-ms"),
    max_goodput_regression: float | None = typer.Option(None, "--max-goodput-regression"),
    min_slo_pass_rate: float | None = typer.Option(None, "--min-slo-pass-rate"),
    strict_evidence: bool = typer.Option(False, "--strict-evidence"),
    require_trusted_suite: bool = typer.Option(False, "--require-trusted-suite"),
    allow_telemetry_anomalies: bool = typer.Option(False, "--allow-telemetry-anomalies"),
    allow_render_fingerprint_mismatch: bool = typer.Option(
        False, "--allow-render-fingerprint-mismatch"
    ),
    allow_legacy_missing_rf1: bool = typer.Option(False, "--allow-legacy-missing-rf1"),
    require_render_fingerprint: bool = typer.Option(False, "--require-render-fingerprint"),
    reject_concurrency_overlap_mismatch: bool = typer.Option(
        False, "--reject-concurrency-overlap-mismatch"
    ),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
) -> None:
    """Compare saved ReceiptV1 JSON artifacts and emit admission verdict + PR Markdown."""
    cand_rec = load_receipt(candidate)
    inc_rec = load_receipt(incumbent) if incumbent is not None else None
    comp_rec = load_receipt(competitor) if competitor is not None else None
    trusted_suite_spec = None
    if suite is not None:
        trusted_suite_spec = load_suite(suite)
    elif strict_evidence and cand_rec.suite_id in list_builtin_suites():
        trusted_suite_spec = load_suite(cand_rec.suite_id)

    policy_kwargs: dict[str, object] = {
        "max_tps_regression_pct": max_tps_regression,
        "max_itl_p99_regression_pct": max_itl_p99_regression,
        "max_itl_p99_absolute_ms": max_itl_p99_ms,
        "min_weighted_tps_gain_pct": min_tps_gain,
        "min_slo_pass_rate": min_slo_pass_rate,
        "strict_evidence": strict_evidence,
        "require_trusted_suite": require_trusted_suite,
        "reject_telemetry_anomalies": not allow_telemetry_anomalies,
        "fail_on_render_fingerprint_mismatch": not allow_render_fingerprint_mismatch,
        "allow_legacy_missing_rf1": allow_legacy_missing_rf1,
        "require_render_fingerprint": require_render_fingerprint,
        "reject_concurrency_overlap_mismatch": reject_concurrency_overlap_mismatch,
    }
    if max_goodput_regression is not None:
        policy_kwargs["max_goodput_regression_pct"] = max_goodput_regression
    policy = RegressionPolicy(**policy_kwargs)
    weights = (
        {s.scenario_id: s.weight for s in trusted_suite_spec.scenarios}
        if trusted_suite_spec is not None
        else None
    )
    verdict = evaluate_verdict(
        cand_rec,
        incumbent=inc_rec,
        competitor=comp_rec,
        policy=policy,
        scenario_weights=weights,
        trusted_suite=trusted_suite_spec,
    )
    md = render_markdown_report(cand_rec, verdict, incumbent=inc_rec, competitor=comp_rec)
    console.print(md)
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    if verdict.status == VerdictStatus.REJECTED:
        raise typer.Exit(code=1)


@app.command("sandbox-run")
def sandbox_run_cmd(
    profile: Path = typer.Option(..., "--profile", help="DeployProfileSpec YAML/JSON path."),
    host: str = typer.Option(..., "--host", envvar="EVALITH_REMOTE_HOST", help="Remote host."),
    user: str = typer.Option("root", "--user", envvar="EVALITH_REMOTE_USER"),
    port: int = typer.Option(22, "--port", envvar="EVALITH_REMOTE_PORT"),
    password_env: str | None = typer.Option(
        None,
        "--password-env",
        help="Name of environment variable holding SSH password (never pass raw secret in CLI).",
    ),
    overlay: Path | None = typer.Option(
        None, "--overlay", help="Local git worktree/repo whose modified files are mounted :ro."
    ),
    suite: str = typer.Option("qwen4_plan1_plan2", "--suite"),
    version: str = typer.Option("candidate", "--version"),
    incumbent: Path | None = typer.Option(None, "--incumbent"),
    competitor: Path | None = typer.Option(None, "--competitor"),
    save_receipt_path: Path | None = typer.Option(None, "--save-receipt"),
    ledger_path: Path | None = typer.Option(None, "--ledger"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
    persist_cache_dir: str | None = typer.Option(None, "--persist-cache-dir"),
    keep_container: bool = typer.Option(False, "--keep-container"),
    ssh_tunnel: bool = typer.Option(
        False,
        "--ssh-tunnel",
        help="Forward remote serve_port to local loopback over SSH (required for NAT/port-forwarded GPU hosts).",
    ),
) -> None:
    """Deploy candidate overlay onto free remote GPUs, run gates + suite, and always clean up."""
    prof = load_deploy_profile(profile)
    run_id = uuid.uuid4().hex[:10]
    host_cfg = RemoteHostConfig(host=host, user=user, port=port, password_env=password_env)
    with RemoteDockerSandbox(
        host_cfg,
        prof,
        run_id=run_id,
        overlay_repo=overlay.expanduser().resolve() if overlay else None,
        keep_container=keep_container,
        persist_cache_dir=persist_cache_dir,
        ssh_tunnel=ssh_tunnel,
    ) as box:
        console.print(
            f"[green]Sandbox {box.container_name} ready on free GPUs {box.allocated_gpus} "
            f"({box.endpoint_url}).[/green]"
        )
        run_cmd(
            endpoint=box.endpoint_url,
            model=prof.model,
            suite=suite,
            engine=prof.engine,
            version=version,
            hardware=prof.hardware,
            tp_size=prof.tp_size,
            api_key=None,
            skip_gates=False,
            incumbent=incumbent,
            competitor=competitor,
            save_receipt_path=save_receipt_path,
            ledger_path=ledger_path,
            markdown_out=markdown_out,
            max_tps_regression=3.0,
            min_tps_gain=1.0,
            max_itl_p99_regression=25.0,
            max_itl_p99_ms=None,
            slo_ttft_ms=None,
            slo_tpot_ms=None,
            slo_e2el_ms=None,
            slo_sse_gap_p99_ms=None,
            slo_sse_gap_max_ms=None,
            min_slo_pass_rate=None,
            require_zero_recompilations=False,
            health_generate_probe=False,
            allow_unsupported_health_generate=False,
            kv_checksum_ref=None,
            kv_checksum_restored=None,
            metrics_url=None,
            strict_evidence=False,
            allow_inferred_apc=False,
        )


@app.command("logprob-probe")
def logprob_probe_cmd(
    endpoint: str | None = typer.Option(None, "--endpoint", help="OpenAI-compatible base URL."),
    model: str | None = typer.Option(None, "--model", help="Served model name."),
    engine: str = typer.Option("zstep", "--engine"),
    version: str = typer.Option("dev", "--version"),
    api_key: str | None = typer.Option(None, "--api-key", envvar="EVALITH_API_KEY"),
    candidate: Path | None = typer.Option(
        None, "--candidate", help="Offline LogprobFingerprintV1 JSON to compare against --reference."
    ),
    save_path: Path | None = typer.Option(None, "--save", help="Save captured LogprobFingerprintV1 JSON."),
    reference: Path | None = typer.Option(None, "--reference", help="Reference LogprobFingerprintV1 JSON."),
    teacher_forced: bool = typer.Option(
        False,
        "--teacher-forced",
        help="Replay reference token prefixes step-by-step (eliminates cascading autoregressive drift).",
    ),
    max_steps: int = typer.Option(32, "--max-steps", min=1, max=256),
    calibrate_concurrency: int | None = typer.Option(
        None,
        "--calibrate-concurrency",
        min=2,
        max=64,
        help="Self-calibrate c=1 vs c=N inherent noise floor on the incumbent and embed in saved fingerprint.",
    ),
    require_bit_exact: bool = typer.Option(
        False,
        "--require-bit-exact",
        help="Enforce strict bit-exact greedy token parity (zero ULP/KL tolerance).",
    ),
    changed_file: list[str] = typer.Option(
        [],
        "--changed-file",
        help="Edited file path(s); control-plane-only edits automatically enforce bit-exact parity.",
    ),
    max_mean_js: float = typer.Option(0.02, "--max-mean-js"),
    max_token_kl: float = typer.Option(0.25, "--max-token-kl"),
    min_top1_match: float = typer.Option(0.90, "--min-top1-match"),
) -> None:
    """Capture a greedy or teacher-forced top-K logprob fingerprint, or audit drift offline."""
    ref_fp = load_logprob_fingerprint(reference) if reference is not None else None

    if candidate is not None:
        fp = load_logprob_fingerprint(candidate)
    else:
        if not endpoint or not model:
            console.print("[red]Provide either --candidate (offline) or --endpoint and --model (live).[/red]")
            raise typer.Exit(code=2)
        client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
        if not client.check_health():
            console.print(f"[red]Endpoint unhealthy or unreachable: {endpoint}[/red]")
            raise typer.Exit(code=2)
        if teacher_forced:
            if ref_fp is None:
                console.print("[red]--teacher-forced requires --reference.[/red]")
                raise typer.Exit(code=2)
            fp = capture_teacher_forced_logprob_fingerprint(
                client, ref_fp, engine=engine, version=version, max_steps=max_steps
            )
        else:
            fp = capture_logprob_fingerprint(
                client, engine=engine, version=version, max_tokens=max_steps
            )
        if calibrate_concurrency is not None:
            cal = calibrate_incumbent_noise_floor(
                client,
                fp,
                engine=engine,
                version=version,
                calibration_concurrency=calibrate_concurrency,
                max_steps=max_steps,
            )
            fp = fp.model_copy(update={"noise_calibration": cal})
        if save_path is not None:
            save_logprob_fingerprint(fp, save_path)
            console.print(f"[green]Saved logprob fingerprint to {save_path}[/green]")

    if ref_fp is not None:
        drift = compare_logprob_fingerprints(
            fp,
            ref_fp,
            max_mean_js=max_mean_js,
            max_token_kl=max_token_kl,
            min_top1_match_rate=min_top1_match,
            require_bit_exact=require_bit_exact,
            changed_files=changed_file or None,
        )
        console.print_json(drift.model_dump_json())
        if not drift.passed:
            raise typer.Exit(code=1)


@app.command("drift-check")
def drift_check_cmd(
    incumbent: Path = typer.Option(..., "--incumbent", help="Approved incumbent ReceiptV1 JSON."),
    rejected: list[Path] = typer.Option(
        ..., "--rejected", help="Chronological rejected ReceiptV1 JSON files (provide >=4)."
    ),
    window: int = typer.Option(6, "--window", min=4, max=32),
) -> None:
    """Detect systematic thermal/allocator baseline drift below an outlier incumbent receipt."""
    inc_rec = load_receipt(incumbent)
    rej_recs = [load_receipt(p) for p in rejected]
    assessment = detect_receipt_baseline_drift(inc_rec, rej_recs, window=window)
    console.print_json(assessment.model_dump_json())
    if assessment.drift_suspected:
        raise typer.Exit(code=1)


@app.command("funnel")
def funnel_cmd(
    endpoint: str = typer.Option(..., "--endpoint", help="OpenAI-compatible base URL."),
    model: str = typer.Option(..., "--model", help="Served model name."),
    suite: str = typer.Option("qwen4_plan1_plan2", "--suite"),
    engine: str = typer.Option("zstep", "--engine"),
    version: str = typer.Option("candidate", "--version"),
    hardware: str = typer.Option("unknown", "--hardware"),
    tp_size: int = typer.Option(1, "--tp-size", min=1),
    l0_cmd: str | None = typer.Option(None, "--l0-cmd", help="Optional fast L0 micro/parity shell command."),
    l1_probe: list[str] = typer.Option(
        [], "--l1-probe", help="Scenario IDs to run in L1 early-stop probe before full L2."
    ),
    l1_min_tps_gain: float = typer.Option(0.0, "--l1-min-tps-gain"),
    l2_repeats: int = typer.Option(1, "--l2-repeats", min=1, max=10),
    ref_logprob: Path | None = typer.Option(None, "--ref-logprob", help="Optional L1 LogprobFingerprintV1."),
    incumbent: Path | None = typer.Option(None, "--incumbent"),
    competitor: Path | None = typer.Option(None, "--competitor"),
    save_receipt_path: Path | None = typer.Option(None, "--save-receipt"),
    ledger_path: Path | None = typer.Option(None, "--ledger"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
    api_key: str | None = typer.Option(None, "--api-key", envvar="EVALITH_API_KEY"),
) -> None:
    """Run L0 (micro) -> L1 (gates + logprob + probe) -> L2 (full matrix + Bootstrap CI) funnel."""
    spec = load_suite(suite)
    run_id = uuid.uuid4().hex[:10]
    client = OpenAIEndpointClient(endpoint, model, api_key=api_key)
    if not client.check_health():
        console.print(f"[red]Endpoint unhealthy or unreachable: {endpoint}[/red]")
        raise typer.Exit(code=2)

    inc_rec = load_receipt(incumbent) if incumbent is not None else None
    comp_rec = load_receipt(competitor) if competitor is not None else None
    ref_lp = load_logprob_fingerprint(ref_logprob) if ref_logprob is not None else None

    res = run_multi_fidelity_funnel(
        client,
        spec,
        EngineFingerprint(
            engine=engine,
            version=version,
            model=model,
            hardware=hardware,
            tp_size=tp_size,
        ),
        run_id=run_id,
        l0_micro_cmd=l0_cmd,
        l1_probe_ids=l1_probe or None,
        l1_min_tps_gain_pct=l1_min_tps_gain,
        incumbent=inc_rec,
        competitor=comp_rec,
        ref_logprob_fp=ref_lp,
        l2_repeats=l2_repeats,
    )
    if res.l2_receipt is not None and save_receipt_path is not None:
        save_receipt(res.l2_receipt, save_receipt_path, ledger_path=ledger_path)
    if res.l2_receipt is not None and res.l2_verdict is not None:
        md = render_markdown_report(
            res.l2_receipt, res.l2_verdict, incumbent=inc_rec, competitor=comp_rec
        )
        if markdown_out is not None:
            markdown_out.parent.mkdir(parents=True, exist_ok=True)
            markdown_out.write_text(md, encoding="utf-8")
    console.print_json(res.model_dump_json())
    if res.status == VerdictStatus.REJECTED:
        raise typer.Exit(code=1)


@app.command("analyze")
def analyze_cmd(
    ledger: Path = typer.Argument(..., help="JSONL ledger file or directory of ReceiptV1 JSONs."),
    target_engine: str = typer.Option("zstep", "--target-engine"),
    competitor_engine: str = typer.Option("vllm", "--competitor-engine"),
    tps_reg_pct: float = typer.Option(5.0, "--tps-reg-pct"),
    ttft_reg_pct: float = typer.Option(15.0, "--ttft-reg-pct"),
    min_scaling_eff: float = typer.Option(0.55, "--min-scaling-eff"),
    json_out: Path | None = typer.Option(None, "--json-out"),
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),
) -> None:
    """Second-order ledger distillation: regressions, TP scaling anomalies, ROI map, failure clusters."""
    receipts = load_ledger(ledger)
    report = analyze_ledger(
        receipts,
        target_engine=target_engine,
        competitor_engine=competitor_engine,
        tps_regression_threshold_pct=tps_reg_pct,
        ttft_regression_threshold_pct=ttft_reg_pct,
        min_scaling_efficiency=min_scaling_eff,
    )
    md = render_analysis_markdown(report)
    console.print(md)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")


@app.command("sync-gdrive")
def sync_gdrive_cmd(
    source: Path = typer.Argument(..., help="Local file or receipts directory to archive."),
    folder_id: str | None = typer.Option(
        None,
        "--folder-id",
        envvar="EVALITH_GDRIVE_FOLDER_ID",
        help="Existing Google Drive root folder ID (auto-creates --folder-name if omitted).",
    ),
    folder_name: str = typer.Option(
        "evalith-archive",
        "--folder-name",
        envvar="EVALITH_GDRIVE_FOLDER_NAME",
        help="Root folder name in Google Drive when --folder-id is not supplied.",
    ),
    subdir: str | None = typer.Option(
        None,
        "--subdir",
        help="Nested Drive subdirectory path, e.g. ppu-zw810e/qwen4-35b-a3b/tp2.",
    ),
    scrub: bool = typer.Option(
        False,
        "--scrub",
        help="Redact private IPs/paths in text artifacts before upload (originals untouched).",
    ),
    manifest_out: Path | None = typer.Option(
        None,
        "--manifest-out",
        help="Optional local JSON manifest recording Drive folder IDs and synced files.",
    ),
    gdrive_bin: str = typer.Option("gdrive", "--gdrive-bin", help="Path to gdrive CLI binary."),
) -> None:
    """Idempotently archive local receipts, logprob dumps, ledgers, and reports to Google Drive."""
    syncer = GDriveArchiveSync(
        root_folder_id=folder_id,
        root_folder_name=folder_name,
        gdrive_bin=gdrive_bin,
    )

    def _on_file(action: str, rel_name: str, size_bytes: int) -> None:
        style = "green" if action == "uploaded" else "cyan"
        console.print(f"[{style}]{action:8s}[/{style}] {rel_name} ({size_bytes:,} B)")

    report = syncer.sync_tree(
        source,
        remote_subdir=subdir,
        scrub=scrub,
        manifest_path=manifest_out,
        progress_cb=_on_file,
    )
    console.print(
        f"[bold green]Synced to Google Drive:[/bold green] {report.target_folder_url}\n"
        f"  uploaded={len(report.uploaded_files)} updated={len(report.updated_files)} "
        f"skipped={len(report.skipped_files)} errors={len(report.errors)} "
        f"bytes={report.total_bytes:,}"
    )
    if report.errors:
        for err in report.errors:
            console.print(f"[red]ERROR: {err}[/red]")
        raise typer.Exit(code=1)


@app.command("scrub-check")
def scrub_check_cmd(
    paths: list[Path] = typer.Argument(
        ..., help="Files or directories to scan for private IPs/registries/paths."
    ),
) -> None:
    """Fail with exit code 1 if any file leaks private IPs, registries, credentials, or paths."""
    targets: list[Path] = []
    for path in paths:
        if path.is_dir():
            targets.extend(
                sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith("."))
            )
        else:
            targets.append(path)
    found = 0
    for path in targets:
        violations = find_privacy_violations(path.read_text(encoding="utf-8", errors="replace"))
        for v in violations:
            console.print(f"[red]{path}: {v}[/red]")
            found += 1
    if found:
        raise typer.Exit(code=1)
    console.print(f"[green]Privacy scan clean across {len(targets)} file(s).[/green]")


def _print_gate_table(res: GateSuiteResult) -> None:
    table = Table(title="Evalith Correctness & APC Gates")
    table.add_column("Case", style="cyan")
    table.add_column("Status")
    table.add_column("Prompt", justify="right")
    table.add_column("Cached", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Detail")
    for c in res.cases:
        badge = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        table.add_row(
            c.case_id,
            badge,
            str(c.prompt_tokens),
            str(c.cached_tokens),
            f"{c.elapsed_s:.2f}",
            c.reason or c.sample_excerpt[:60],
        )
    console.print(table)
