"""Multi-turn coding-agent trace synthesis, replay, and Strict SLO Goodput evaluator."""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.schema import AgentTraceGoodputMetrics, AgentTraceSloSpec


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _synthetic_block(label: str, approx_tokens: int) -> str:
    """Deterministic repeatable prose block sized to ~`approx_tokens` tokens."""
    # Roughly 1 whitespace-delimited token per word in standard BPE tokenizers.
    unit = f"{label}_tok"
    count = max(1, approx_tokens)
    return " ".join(f"{unit}_{i}" for i in range(count))


@dataclass(frozen=True)
class AgentTurnSpec:
    """One scheduled turn inside a multi-turn coding-agent session or forked branch."""

    session_id: str
    branch_id: str
    turn_index: int
    messages: list[dict[str, str]]
    expected_reusable_tokens: int
    is_compaction: bool
    is_fork: bool
    is_branch_finish: bool
    tool_pause_s: float
    max_tokens: int

    def request_headers(self) -> dict[str, str]:
        headers = {
            "x-agent-session-id": self.session_id,
            "x-agent-branch-id": self.branch_id,
        }
        if self.is_branch_finish:
            headers["x-agent-branch-finish"] = "1"
        return headers


def synthesize_agent_trace(
    spec: AgentTraceSloSpec,
    *,
    run_nonce: str = "trace",
) -> list[list[AgentTurnSpec]]:
    """Generate deterministic multi-turn coding-agent trajectories with forks & compaction.

    Returns a list of branch trajectories (each trajectory is an ordered list of
    `AgentTurnSpec` turns executed sequentially, while trajectories can run concurrently).
    """
    shared_system = _synthetic_block(f"sys_{run_nonce}", spec.system_prompt_tokens)
    trajectories: list[list[AgentTurnSpec]] = []

    for sess_idx in range(spec.num_sessions):
        session_id = f"{run_nonce}-sess-{sess_idx}"
        main_branch = f"{session_id}:main"
        history: list[dict[str, str]] = [{"role": "system", "content": shared_system}]
        main_turns: list[AgentTurnSpec] = []
        prior_prompt_tokens = 0
        fork_snapshot: list[dict[str, str]] | None = None
        fork_snapshot_tokens = 0

        for turn in range(1, spec.turns_per_session + 1):
            is_compaction = spec.compaction_turn is not None and turn == spec.compaction_turn
            if is_compaction:
                summary = _synthetic_block(
                    f"compact_{run_nonce}_s{sess_idx}_t{turn}",
                    max(64, spec.turn_delta_tokens),
                )
                # Compaction preserves the shared system root but rewrites the conversation
                # history prefix (`pi_old` is no longer a prefix of `pi_new`).
                history = [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": f"Compacted context summary:\n{summary}"},
                ]
                expected_reusable = spec.system_prompt_tokens
                prior_prompt_tokens = spec.system_prompt_tokens + max(64, spec.turn_delta_tokens)
            else:
                turn_payload = _synthetic_block(
                    f"turn_{run_nonce}_s{sess_idx}_t{turn}",
                    spec.turn_delta_tokens,
                )
                history = [
                    *history,
                    {
                        "role": "user",
                        "content": f"Turn {turn} tool output and coding step:\n{turn_payload}",
                    },
                ]
                if turn == 1:
                    expected_reusable = spec.system_prompt_tokens if sess_idx > 0 else 0
                else:
                    expected_reusable = prior_prompt_tokens
                prior_prompt_tokens = (
                    spec.system_prompt_tokens + spec.turn_delta_tokens
                    if turn == 1
                    else prior_prompt_tokens + spec.turn_delta_tokens
                )

            is_last = turn == spec.turns_per_session
            main_turns.append(
                AgentTurnSpec(
                    session_id=session_id,
                    branch_id=main_branch,
                    turn_index=turn,
                    messages=list(history),
                    expected_reusable_tokens=expected_reusable,
                    is_compaction=is_compaction,
                    is_fork=False,
                    is_branch_finish=is_last,
                    tool_pause_s=0.0 if turn == 1 else spec.tool_pause_s,
                    max_tokens=spec.output_tokens,
                )
            )

            # Append deterministic assistant turn stub so subsequent turns share prefix cleanly.
            history = [
                *history,
                {
                    "role": "assistant",
                    "content": f"Applied patch step {turn} for session {sess_idx}.",
                },
            ]

            if spec.fork_turn is not None and turn == spec.fork_turn:
                fork_snapshot = list(history)
                fork_snapshot_tokens = prior_prompt_tokens

        trajectories.append(main_turns)

        if fork_snapshot is not None:
            fork_branch = f"{session_id}:fork"
            fork_turns: list[AgentTurnSpec] = []
            fork_hist = list(fork_snapshot)
            fork_tokens = fork_snapshot_tokens
            for step in range(1, 3):
                delta = _synthetic_block(
                    f"fork_{run_nonce}_s{sess_idx}_t{step}",
                    spec.turn_delta_tokens,
                )
                fork_hist = [
                    *fork_hist,
                    {"role": "user", "content": f"Sub-agent exploration {step}:\n{delta}"},
                ]
                fork_turns.append(
                    AgentTurnSpec(
                        session_id=session_id,
                        branch_id=fork_branch,
                        turn_index=step,
                        messages=list(fork_hist),
                        expected_reusable_tokens=fork_tokens,
                        is_compaction=False,
                        is_fork=(step == 1),
                        is_branch_finish=(step == 2),
                        tool_pause_s=0.0 if step == 1 else spec.tool_pause_s,
                        max_tokens=spec.output_tokens,
                    )
                )
                fork_tokens += spec.turn_delta_tokens
                fork_hist = [
                    *fork_hist,
                    {"role": "assistant", "content": f"Sub-agent result {step}."},
                ]
            trajectories.append(fork_turns)

    return trajectories


def compute_agent_trace_goodput(
    turns: list[AgentTurnSpec],
    results: list[ChatCompletionResult],
    spec: AgentTraceSloSpec,
    *,
    wall_s: float,
    tp_size: int = 1,
    suite_id: str = "agent_trace_slo",
    l1_hit_rate: float | None = None,
    l2_hit_rate: float | None = None,
    swa_l2_bytes_saved_pct: float | None = None,
) -> AgentTraceGoodputMetrics:
    """Compute Strict SLO Goodput, latency percentiles, and lost KV reuse ratio."""
    if len(turns) != len(results):
        raise ValueError(f"turns ({len(turns)}) and results ({len(results)}) length mismatch")
    if tp_size <= 0:
        raise ValueError(f"tp_size must be >= 1 (got {tp_size})")

    total_turns = len(turns)
    completed_turns = 0
    slo_compliant_turns = 0
    goodput_output_tokens = 0
    total_prompt_tokens = 0
    reusable_prompt_tokens = 0
    reusable_cached_tokens = 0
    actual_cached_tokens = 0
    compaction_events = 0
    fork_events = 0

    ttft_list: list[float] = []
    tpot_list: list[float] = []
    user_tps_list: list[float] = []

    for turn, res in zip(turns, results, strict=True):
        if turn.is_compaction:
            compaction_events += 1
        if turn.is_fork:
            fork_events += 1
        if not res.ok:
            continue
        completed_turns += 1
        ttft_list.append(res.ttft_ms)
        tpot_list.append(res.tpot_ms)
        user_tps = (1000.0 / res.tpot_ms) if res.tpot_ms > 0.0 else 0.0
        user_tps_list.append(user_tps)

        total_prompt_tokens += res.prompt_tokens
        clamped_cached = min(max(0, res.cached_tokens), res.prompt_tokens)
        actual_cached_tokens += clamped_cached
        reusable = min(turn.expected_reusable_tokens, res.prompt_tokens)
        if reusable > 0:
            reusable_prompt_tokens += reusable
            reusable_cached_tokens += min(clamped_cached, reusable)

        meets_ttft = res.ttft_ms <= spec.ttft_slo_ms
        meets_tpot = res.tpot_ms <= spec.tpot_slo_ms
        meets_user_tps = (
            spec.min_median_user_tps <= 0.0 or user_tps >= spec.min_median_user_tps
        )
        if meets_ttft and meets_tpot and meets_user_tps:
            slo_compliant_turns += 1
            goodput_output_tokens += res.completion_tokens

    effective_wall_s = max(wall_s, 1e-6)
    goodput_ratio = (slo_compliant_turns / total_turns) if total_turns > 0 else 0.0
    goodput_tps = goodput_output_tokens / effective_wall_s
    goodput_per_gpu = goodput_tps / float(tp_size)

    if reusable_prompt_tokens > 0:
        lost_kv_reuse = max(
            0.0,
            (reusable_prompt_tokens - reusable_cached_tokens) / float(reusable_prompt_tokens),
        )
    else:
        lost_kv_reuse = 0.0
    hit_rate = (
        min(1.0, actual_cached_tokens / float(total_prompt_tokens))
        if total_prompt_tokens > 0
        else 0.0
    )

    return AgentTraceGoodputMetrics(
        suite_id=suite_id,
        ttft_slo_ms=spec.ttft_slo_ms,
        tpot_slo_ms=spec.tpot_slo_ms,
        min_median_user_tps=spec.min_median_user_tps,
        num_sessions=spec.num_sessions,
        total_turns=total_turns,
        completed_turns=completed_turns,
        slo_compliant_turns=slo_compliant_turns,
        strict_slo_goodput_ratio=round(goodput_ratio, 4),
        goodput_output_tps=round(goodput_tps, 2),
        goodput_tps_per_gpu=round(goodput_per_gpu, 2),
        total_prompt_tokens=total_prompt_tokens,
        reusable_prompt_tokens=reusable_prompt_tokens,
        actual_cached_tokens=actual_cached_tokens,
        lost_kv_reuse_ratio=round(lost_kv_reuse, 4),
        prefix_cache_hit_rate=round(hit_rate, 4),
        l1_hit_rate=l1_hit_rate,
        l2_hit_rate=l2_hit_rate,
        swa_l2_bytes_saved_pct=swa_l2_bytes_saved_pct,
        compaction_events=compaction_events,
        fork_events=fork_events,
        ttft_p50_ms=round(_percentile(ttft_list, 0.50), 2),
        ttft_p95_ms=round(_percentile(ttft_list, 0.95), 2),
        ttft_p99_ms=round(_percentile(ttft_list, 0.99), 2),
        tpot_p50_ms=round(_percentile(tpot_list, 0.50), 2),
        tpot_p95_ms=round(_percentile(tpot_list, 0.95), 2),
        median_user_tps=round(_percentile(user_tps_list, 0.50), 2),
        wall_s=round(wall_s, 3),
    )


def run_agent_trace_suite(
    client: OpenAIEndpointClient,
    spec: AgentTraceSloSpec,
    *,
    suite_id: str = "agent_trace_slo",
    tp_size: int = 1,
    run_nonce: str = "trace",
    progress_cb: Callable[[AgentTurnSpec, ChatCompletionResult], None] | None = None,
) -> AgentTraceGoodputMetrics:
    """Replay synthesized multi-turn agent trajectories against a live OpenAI endpoint.

    Forked sub-branches are submitted to the worker pool strictly after their parent
    main branch completes `spec.fork_turn`, so forked turns realistically observe the
    parent KV prefix without deadlocking even when `max_concurrency == 1`.
    """
    trajectories = synthesize_agent_trace(spec, run_nonce=run_nonce)

    main_trajectories: list[list[AgentTurnSpec]] = []
    forks_by_session: dict[str, list[list[AgentTurnSpec]]] = {}
    for traj in trajectories:
        if not traj:
            continue
        if traj[0].is_fork:
            forks_by_session.setdefault(traj[0].session_id, []).append(traj)
        else:
            main_trajectories.append(traj)

    pending_fork_futs: list[concurrent.futures.Future[list[tuple[AgentTurnSpec, ChatCompletionResult]]]] = []
    futs_lock = threading.Lock()

    def _run_branch(
        pool: concurrent.futures.ThreadPoolExecutor,
        branch_turns: list[AgentTurnSpec],
        child_forks: list[list[AgentTurnSpec]] | None = None,
    ) -> list[tuple[AgentTurnSpec, ChatCompletionResult]]:
        outcomes: list[tuple[AgentTurnSpec, ChatCompletionResult]] = []
        forks_dispatched = False
        for turn in branch_turns:
            if turn.tool_pause_s > 0.0:
                time.sleep(turn.tool_pause_s)
            res = client.chat_completion_messages(
                turn.messages,
                max_tokens=turn.max_tokens,
                temperature=0.0,
                stream=True,
                ignore_eos=True,
                extra_headers=turn.request_headers(),
            )
            if progress_cb is not None:
                progress_cb(turn, res)
            outcomes.append((turn, res))

            if (
                child_forks
                and not forks_dispatched
                and spec.fork_turn is not None
                and turn.turn_index == spec.fork_turn
            ):
                forks_dispatched = True
                with futs_lock:
                    for fork_traj in child_forks:
                        pending_fork_futs.append(pool.submit(_run_branch, pool, fork_traj, None))
        return outcomes

    t0 = time.perf_counter()
    all_turns: list[AgentTurnSpec] = []
    all_results: list[ChatCompletionResult] = []
    max_workers = max(1, min(spec.max_concurrency, len(trajectories)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        main_futs = [
            pool.submit(
                _run_branch,
                pool,
                traj,
                forks_by_session.get(traj[0].session_id),
            )
            for traj in main_trajectories
        ]
        for fut in main_futs:
            for turn, res in fut.result():
                all_turns.append(turn)
                all_results.append(res)
        with futs_lock:
            fork_futs = list(pending_fork_futs)
        for fut in fork_futs:
            for turn, res in fut.result():
                all_turns.append(turn)
                all_results.append(res)
    wall_s = time.perf_counter() - t0

    return compute_agent_trace_goodput(
        all_turns,
        all_results,
        spec,
        wall_s=wall_s,
        tp_size=tp_size,
        suite_id=suite_id,
    )
