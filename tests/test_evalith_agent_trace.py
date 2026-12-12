"""Unit tests for Phase 3 Agent-Trace Strict SLO Goodput synthesis, replay, and verdict gating."""

from __future__ import annotations

import json

from evalith.agent_trace import (
    compute_agent_trace_goodput,
    run_agent_trace_suite,
    synthesize_agent_trace,
)
from evalith.client import ChatCompletionResult
from evalith.compare import evaluate_verdict, render_markdown_report
from evalith.schema import (
    AgentTraceGoodputMetrics,
    AgentTraceSloSpec,
    EngineFingerprint,
    GateSuiteResult,
    ReceiptV1,
    VerdictStatus,
)
from evalith.suites import load_suite


class _FakeAgentClient:
    """In-memory stand-in for OpenAIEndpointClient recording agent headers."""

    def __init__(self, *, ttft_ms: float = 450.0, tpot_ms: float = 12.0, cache_ratio: float = 0.9) -> None:
        self.ttft_ms = ttft_ms
        self.tpot_ms = tpot_ms
        self.cache_ratio = cache_ratio
        self.recorded_headers: list[dict[str, str]] = []

    def chat_completion_messages(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = True,
        ignore_eos: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> ChatCompletionResult:
        self.recorded_headers.append(dict(extra_headers or {}))
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        cached = int(prompt_tokens * self.cache_ratio) if len(messages) > 2 else 0
        return ChatCompletionResult(
            ok=True,
            status_code=200,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
            completion_tokens=max_tokens,
            ttft_ms=self.ttft_ms,
            tpot_ms=self.tpot_ms,
            wall_s=0.1,
            content="ok",
        )


def test_synthesize_agent_trace_produces_forks_compaction_and_headers() -> None:
    spec = AgentTraceSloSpec(
        num_sessions=2,
        turns_per_session=5,
        system_prompt_tokens=128,
        turn_delta_tokens=64,
        output_tokens=32,
        fork_turn=2,
        compaction_turn=4,
    )
    trajs = synthesize_agent_trace(spec, run_nonce="r1")
    # 2 main trajectories + 2 forked branch trajectories.
    assert len(trajs) == 4
    main0 = trajs[0]
    fork0 = trajs[1]
    assert len(main0) == 5
    assert len(fork0) == 2

    # Turn 4 (index 3) is compaction: resets history to system + compacted summary.
    assert main0[3].is_compaction
    assert len(main0[3].messages) == 2
    assert main0[3].expected_reusable_tokens == 128

    # Final turn emits x-agent-branch-finish: 1.
    assert main0[-1].request_headers()["x-agent-branch-finish"] == "1"
    assert fork0[0].is_fork
    assert fork0[0].request_headers()["x-agent-branch-id"].endswith(":fork")
    assert fork0[-1].request_headers()["x-agent-branch-finish"] == "1"


def test_compute_agent_trace_goodput_and_lost_kv_reuse() -> None:
    spec = AgentTraceSloSpec(
        ttft_slo_ms=5000.0,
        tpot_slo_ms=25.0,
        num_sessions=1,
        turns_per_session=3,
        system_prompt_tokens=200,
        turn_delta_tokens=100,
        output_tokens=100,
        fork_turn=None,
        compaction_turn=None,
    )
    turns = synthesize_agent_trace(spec, run_nonce="g1")[0]
    results = [
        # Turn 1 (cold, reusable=0): even if an external cache hit occurs (e.g. 150),
        # it must NOT deflate lost_kv_reuse_ratio for warm turns.
        ChatCompletionResult(
            ok=True, status_code=200, prompt_tokens=300, cached_tokens=150,
            completion_tokens=100, ttft_ms=800.0, tpot_ms=10.0, wall_s=1.0,
        ),
        # Turn 2 (warm, expected reusable 300, only 240 cached -> 60 lost): meets SLO
        ChatCompletionResult(
            ok=True, status_code=200, prompt_tokens=400, cached_tokens=240,
            completion_tokens=100, ttft_ms=600.0, tpot_ms=12.0, wall_s=1.0,
        ),
        # Turn 3 (warm, expected reusable 400, 360 cached -> 40 lost): violates TTFT SLO!
        ChatCompletionResult(
            ok=True, status_code=200, prompt_tokens=500, cached_tokens=360,
            completion_tokens=100, ttft_ms=6200.0, tpot_ms=12.0, wall_s=2.0,
        ),
    ]
    m = compute_agent_trace_goodput(turns, results, spec, wall_s=4.0, tp_size=4)
    assert m.total_turns == 3
    assert m.completed_turns == 3
    assert m.slo_compliant_turns == 2
    assert m.strict_slo_goodput_ratio == round(2 / 3, 4)
    # 200 SLO-compliant output tokens / 4.0s = 50.0 tok/s total -> 12.5 tok/s/GPU.
    assert m.goodput_output_tps == 50.0
    assert m.goodput_tps_per_gpu == 12.5
    # Reusable = 300 + 400 = 700, warm reusable cached = 240 + 360 = 600 -> lost = 100/700
    # (unaffected by Turn 1's external 150 cached tokens), while actual_cached_tokens = 750.
    assert m.reusable_prompt_tokens == 700
    assert m.actual_cached_tokens == 750
    assert m.lost_kv_reuse_ratio == round(100 / 700, 4)


def test_run_agent_trace_suite_sends_agent_headers_and_tracks_events() -> None:
    for concurrency in (1, 4):
        spec = AgentTraceSloSpec(
            num_sessions=2,
            turns_per_session=4,
            system_prompt_tokens=64,
            turn_delta_tokens=64,
            output_tokens=16,
            fork_turn=2,
            compaction_turn=3,
            max_concurrency=concurrency,
        )
        client = _FakeAgentClient()
        event_log: list[tuple[str, str, int]] = []

        def _on_turn(turn, _res) -> None:
            event_log.append((turn.session_id, turn.branch_id, turn.turn_index))

        metrics = run_agent_trace_suite(
            client, spec, tp_size=2, run_nonce=f"live{concurrency}", progress_cb=_on_turn
        )
        assert metrics.total_turns == 2 * (4 + 2)
        assert metrics.completed_turns == metrics.total_turns
        assert metrics.slo_compliant_turns == metrics.total_turns
        assert metrics.compaction_events == 2
        assert metrics.fork_events == 2
        assert len(client.recorded_headers) == metrics.total_turns
        assert all(
            "x-agent-session-id" in h and "x-agent-branch-id" in h
            for h in client.recorded_headers
        )
        assert sum(1 for h in client.recorded_headers if h.get("x-agent-branch-finish") == "1") == 4

        # Causal KV invariant: every forked branch turn 1 must execute strictly AFTER
        # its parent main branch completes `fork_turn == 2`.
        for sess_idx in range(spec.num_sessions):
            sid = f"live{concurrency}-sess-{sess_idx}"
            parent_fork_pos = event_log.index((sid, f"{sid}:main", 2))
            child_first_pos = event_log.index((sid, f"{sid}:fork", 1))
            assert child_first_pos > parent_fork_pos


def test_receipt_v1_backward_compat_and_agent_trace_verdict_gating() -> None:
    # Legacy ReceiptV1 without `agent_trace` still validates cleanly.
    legacy_json = json.dumps({
        "schema_version": "evalith.receipt.v1",
        "run_id": "legacy1",
        "suite_id": "quick_smoke",
        "fingerprint": {"engine": "zstep", "model": "demo", "tp_size": 2},
        "gates": {"passed": True},
    })
    legacy = ReceiptV1.model_validate_json(legacy_json)
    assert legacy.agent_trace is None

    def _make_receipt(run_id: str, goodput_tps: float, lost_kv: float) -> ReceiptV1:
        return ReceiptV1(
            run_id=run_id,
            suite_id="agent_trace_slo",
            fingerprint=EngineFingerprint(engine="zstep", version=run_id, model="dsv41", tp_size=8),
            gates=GateSuiteResult(passed=True),
            agent_trace=AgentTraceGoodputMetrics(
                suite_id="agent_trace_slo",
                ttft_slo_ms=5000.0,
                tpot_slo_ms=40.0,
                num_sessions=8,
                total_turns=64,
                completed_turns=64,
                slo_compliant_turns=62,
                strict_slo_goodput_ratio=0.9688,
                goodput_output_tps=goodput_tps,
                goodput_tps_per_gpu=round(goodput_tps / 8.0, 2),
                total_prompt_tokens=100_000,
                reusable_prompt_tokens=80_000,
                actual_cached_tokens=int(80_000 * (1.0 - lost_kv)),
                lost_kv_reuse_ratio=lost_kv,
                prefix_cache_hit_rate=round(0.8 * (1.0 - lost_kv), 4),
                compaction_events=8,
                fork_events=8,
                ttft_p50_ms=420.0,
                ttft_p95_ms=980.0,
                ttft_p99_ms=1450.0,
                tpot_p50_ms=12.0,
                tpot_p95_ms=18.0,
                median_user_tps=83.3,
                wall_s=10.0,
            ),
        )

    inc = _make_receipt("base", goodput_tps=1000.0, lost_kv=0.20)
    cand_win = _make_receipt("phase3", goodput_tps=1450.0, lost_kv=0.05)
    v_win = evaluate_verdict(cand_win, incumbent=inc)
    assert v_win.status == VerdictStatus.ACCEPTED
    assert v_win.agent_trace_goodput_gain_pct == 45.0
    md = render_markdown_report(cand_win, v_win, incumbent=inc)
    assert "Agent-Trace Strict SLO Goodput" in md
    assert "+45.00%" in md

    # Candidate with regressed lost_kv_reuse_ratio (+10pp > 5pp limit) must be REJECTED.
    cand_kv_reg = _make_receipt("bad_kv", goodput_tps=1100.0, lost_kv=0.30)
    v_reg = evaluate_verdict(cand_kv_reg, incumbent=inc)
    assert v_reg.status == VerdictStatus.REJECTED
    assert any("lost_kv_reuse_ratio" in r for r in v_reg.reasons)


def test_builtin_agent_trace_slo_suite_loads() -> None:
    spec = load_suite("agent_trace_slo")
    assert spec.suite_id == "agent_trace_slo"
    assert spec.agent_trace is not None
    assert spec.agent_trace.ttft_slo_ms == 5000.0
    assert spec.agent_trace.compaction_turn == 5
    assert spec.agent_trace.fork_turn == 3
