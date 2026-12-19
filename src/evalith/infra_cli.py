"""Offline experiment preparation and diagnostic execution."""

import json
from pathlib import Path
from typing import Annotated

import typer

from evalith.client import OpenAIEndpointClient
from evalith.infra import InfraContract, freeze
from evalith.source_agent import SourceSuite, run_source
from evalith.token_trace import TokenTrace, repeatability, run_trace

app = typer.Typer(no_args_is_help=True)


@app.command("freeze")
def freeze_cmd(spec: Path, workload: Path, quality: Path, output: Path) -> None:
    plan = InfraContract.model_validate_json(spec.read_bytes())
    typer.echo(freeze(plan, workload, quality, output))


@app.command("run")
def run_cmd(
    contract: Path,
    workload: Path,
    quality: Path,
    output: Path,
    pin: str,
    endpoint: str,
    api_key: Annotated[str | None, typer.Option(envvar="EVALITH_API_KEY")] = None,
) -> None:
    plan = InfraContract.model_validate_json(contract.read_bytes())
    data = plan.verify(workload, quality, pin)
    client = OpenAIEndpointClient(
        endpoint, plan.model, api_key=api_key, timeout_s=min(600, plan.budget.wall_seconds)
    )
    with output.open("x", encoding="utf-8") as f:
        if plan.track == "token_trace":
            report = run_trace(client, plan, TokenTrace.model_validate_json(data))
        else:
            report = run_source(client, plan, SourceSuite.model_validate_json(data))
        report["kind"] = "diagnostic_only"
        json.dump(report, f, allow_nan=False, sort_keys=True)
    if not report["complete"]:
        raise typer.Exit(code=1)


@app.command("repeatability")
def repeatability_cmd(
    contract: Path, workload: Path, quality: Path, pin: str, reports: list[Path]
) -> None:
    plan = InfraContract.model_validate_json(contract.read_bytes())
    trace = TokenTrace.model_validate_json(plan.verify(workload, quality, pin))
    summary = repeatability(plan, trace, [json.loads(path.read_bytes()) for path in reports])
    typer.echo(json.dumps(summary, allow_nan=False, sort_keys=True))
    if summary["divergent_requests"]:
        raise typer.Exit(code=1)
