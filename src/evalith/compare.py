"""Admission verdict engine, append-only receipt ledger, and sanitized PR Markdown renderer."""

from __future__ import annotations

from pathlib import Path

from evalith.privacy import sanitize_receipt, sanitize_text
from evalith.schema import (
    ComparisonVerdict,
    ReceiptV1,
    RegressionPolicy,
    ScenarioDelta,
    VerdictStatus,
)


def _pct_change(new: float, old: float | None) -> float | None:
    if old is None or old <= 0.0:
        return None
    return round(((new - old) / old) * 100.0, 2)


def evaluate_verdict(
    candidate: ReceiptV1,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
    policy: RegressionPolicy | None = None,
    scenario_weights: dict[str, float] | None = None,
) -> ComparisonVerdict:
    """Compare candidate against incumbent & optional competitor under deterministic rules."""
    pol = policy or RegressionPolicy()
    weights = scenario_weights or {}
    inc_map = incumbent.scenario_map() if incumbent is not None else {}
    comp_map = competitor.scenario_map() if competitor is not None else {}

    reasons: list[str] = []
    deltas: list[ScenarioDelta] = []
    any_regression = False

    if pol.require_gates_pass and not candidate.gates.passed:
        reasons.append(
            f"Correctness/APC gate failed: {', '.join(candidate.gates.failed_case_ids)}"
        )

    weighted_gain_num = 0.0
    weighted_gain_den = 0.0

    for sc in candidate.scenarios:
        inc = inc_map.get(sc.scenario_id)
        comp = comp_map.get(sc.scenario_id)

        inc_ttft_pct = _pct_change(sc.ttft_mean_ms, inc.ttft_mean_ms if inc else None)
        inc_tpot_pct = _pct_change(sc.tpot_mean_ms, inc.tpot_mean_ms if inc else None)
        inc_tps_pct = _pct_change(sc.output_tps, inc.output_tps if inc else None)

        comp_ttft_pct = _pct_change(sc.ttft_mean_ms, comp.ttft_mean_ms if comp else None)
        comp_tpot_pct = _pct_change(sc.tpot_mean_ms, comp.tpot_mean_ms if comp else None)
        comp_tps_pct = _pct_change(sc.output_tps, comp.output_tps if comp else None)

        reg_reasons: list[str] = []
        if sc.completion_rate < pol.min_completion_rate:
            reg_reasons.append(
                f"completion_rate={sc.completion_rate:.3f} < {pol.min_completion_rate:.3f}"
            )
        if inc_tps_pct is not None and inc_tps_pct < -pol.max_tps_regression_pct:
            reg_reasons.append(
                f"TPS regressed {inc_tps_pct:+.2f}% (limit -{pol.max_tps_regression_pct:.1f}%)"
            )
        if inc_ttft_pct is not None and inc_ttft_pct > pol.max_ttft_regression_pct:
            reg_reasons.append(
                f"TTFT regressed {inc_ttft_pct:+.2f}% (limit +{pol.max_ttft_regression_pct:.1f}%)"
            )
        if inc_tpot_pct is not None and inc_tpot_pct > pol.max_tpot_regression_pct:
            reg_reasons.append(
                f"TPOT regressed {inc_tpot_pct:+.2f}% (limit +{pol.max_tpot_regression_pct:.1f}%)"
            )

        if reg_reasons:
            any_regression = True
            reasons.append(f"{sc.scenario_id}: {'; '.join(reg_reasons)}")

        if inc_tps_pct is not None:
            w = weights.get(sc.scenario_id, 1.0)
            weighted_gain_num += w * inc_tps_pct
            weighted_gain_den += w

        deltas.append(
            ScenarioDelta(
                scenario_id=sc.scenario_id,
                title=sc.title,
                candidate_ttft_ms=sc.ttft_mean_ms,
                candidate_tpot_ms=sc.tpot_mean_ms,
                candidate_tps=sc.output_tps,
                incumbent_ttft_ms=inc.ttft_mean_ms if inc else None,
                incumbent_tpot_ms=inc.tpot_mean_ms if inc else None,
                incumbent_tps=inc.output_tps if inc else None,
                vs_incumbent_ttft_pct=inc_ttft_pct,
                vs_incumbent_tpot_pct=inc_tpot_pct,
                vs_incumbent_tps_pct=inc_tps_pct,
                competitor_ttft_ms=comp.ttft_mean_ms if comp else None,
                competitor_tpot_ms=comp.tpot_mean_ms if comp else None,
                competitor_tps=comp.output_tps if comp else None,
                vs_competitor_ttft_pct=comp_ttft_pct,
                vs_competitor_tpot_pct=comp_tpot_pct,
                vs_competitor_tps_pct=comp_tps_pct,
                regressed=bool(reg_reasons),
                regression_reasons=reg_reasons,
            )
        )

    weighted_tps_gain = (
        round(weighted_gain_num / weighted_gain_den, 2) if weighted_gain_den > 0.0 else None
    )

    if (pol.require_gates_pass and not candidate.gates.passed) or any_regression:
        status = VerdictStatus.REJECTED
    elif incumbent is None:
        status = VerdictStatus.ACCEPTED if candidate.gates.passed else VerdictStatus.REJECTED
        if not reasons:
            reasons.append("Gates passed; no incumbent provided for relative regression check.")
    elif weighted_tps_gain is None:
        status = VerdictStatus.INCONCLUSIVE
        reasons.append("No overlapping scenarios between candidate and incumbent.")
    elif weighted_tps_gain >= pol.min_weighted_tps_gain_pct:
        status = VerdictStatus.ACCEPTED
        reasons.append(
            f"Weighted TPS gain {weighted_tps_gain:+.2f}% >= {pol.min_weighted_tps_gain_pct:.1f}% "
            "with zero regressions and 100% gate pass."
        )
    else:
        status = VerdictStatus.REJECTED
        reasons.append(
            f"Weighted TPS gain {weighted_tps_gain:+.2f}% < {pol.min_weighted_tps_gain_pct:.1f}%."
        )

    return ComparisonVerdict(
        status=status,
        weighted_tps_gain_pct=weighted_tps_gain,
        gates_passed=candidate.gates.passed,
        reasons=reasons,
        cold_jit_warnings=list(candidate.cold_jit_findings),
        deltas=deltas,
    )


def save_receipt(
    receipt: ReceiptV1,
    path: Path,
    *,
    ledger_path: Path | None = None,
) -> ReceiptV1:
    """Sanitize and persist a ReceiptV1 JSON file and optionally append to JSONL ledger."""
    clean = sanitize_receipt(receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(clean.model_dump_json() + "\n")
    return clean


def load_receipt(path: Path) -> ReceiptV1:
    return ReceiptV1.model_validate_json(path.read_text(encoding="utf-8"))


def render_markdown_report(
    candidate: ReceiptV1,
    verdict: ComparisonVerdict,
    *,
    incumbent: ReceiptV1 | None = None,
    competitor: ReceiptV1 | None = None,
) -> str:
    """Render a sanitized PR-ready Markdown comparison table and verdict summary."""
    fp = candidate.fingerprint
    lines: list[str] = [
        f"### Evalith Verdict: **{verdict.status.value}**",
        "",
        f"- **Candidate**: `{fp.engine} {fp.version}` | `{fp.model}` | `{fp.hardware}` (`TP={fp.tp_size}`)",
        f"- **Suite**: `{candidate.suite_id}` | **Run ID**: `{candidate.run_id}`",
        f"- **Gates**: {'PASS' if candidate.gates.passed else 'FAIL'} "
        f"({sum(1 for c in candidate.gates.cases if c.passed)}/{len(candidate.gates.cases)})",
    ]
    if verdict.weighted_tps_gain_pct is not None:
        lines.append(f"- **Weighted TPS Gain vs Incumbent**: `{verdict.weighted_tps_gain_pct:+.2f}%`")
    for r in verdict.reasons:
        lines.append(f"- **Note**: {r}")

    if verdict.cold_jit_warnings:
        lines.append("")
        lines.append("#### Cold-JIT Warnings")
        for w in verdict.cold_jit_warnings:
            lines.append(f"- `{w.scenario_id}`: {w.message}")

    if verdict.deltas:
        lines.append("")
        headers = ["Scenario", "Candidate (TTFT / TPOT / TPS)"]
        if incumbent is not None:
            inc_label = f"{incumbent.fingerprint.engine} {incumbent.fingerprint.version}"
            headers.extend([f"Incumbent `{inc_label}`", "vs Incumbent (TPS)"])
        if competitor is not None:
            comp_label = f"{competitor.fingerprint.engine} {competitor.fingerprint.version}"
            headers.extend([f"Competitor `{comp_label}`", "vs Competitor (TPS)"])
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")

        for d in verdict.deltas:
            row = [
                d.title,
                f"`{d.candidate_ttft_ms:.1f} / {d.candidate_tpot_ms:.2f} / {d.candidate_tps:.1f}`",
            ]
            if incumbent is not None:
                if d.incumbent_tps is not None:
                    row.append(
                        f"`{d.incumbent_ttft_ms:.1f} / {d.incumbent_tpot_ms:.2f} / {d.incumbent_tps:.1f}`"
                    )
                    pct = f"**`{d.vs_incumbent_tps_pct:+.1f}%`**" if d.vs_incumbent_tps_pct is not None else "—"
                    row.append(pct)
                else:
                    row.extend(["—", "—"])
            if competitor is not None:
                if d.competitor_tps is not None:
                    row.append(
                        f"`{d.competitor_ttft_ms:.1f} / {d.competitor_tpot_ms:.2f} / {d.competitor_tps:.1f}`"
                    )
                    pct = f"**`{d.vs_competitor_tps_pct:+.1f}%`**" if d.vs_competitor_tps_pct is not None else "—"
                    row.append(pct)
                else:
                    row.extend(["—", "—"])
            lines.append("| " + " | ".join(row) + " |")

    return sanitize_text("\n".join(lines) + "\n")
