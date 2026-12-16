# Long-Context Agent Endurance Benchmark (APC Recovery & Regression)

Use `evalith endurance` and `evalith endurance-compare` to evaluate multi-turn Automatic Prefix
Caching (APC) retention, checkpoint reclamation, midpoint fork parity, and sustained warm-tail
stability across `zstep`, `XEngine`, `vLLM`, `SGLang`, or any OpenAI-compatible serving endpoint.

This benchmark was designed to catch regressions where first-turn (cold) TTFT improves while
subsequent warm turns and tail latencies degrade under stale-cache retention or checkpoint
eviction pressure (see `EeroEternal/zstep#310`).

## Six-Phase Protocol

Evalith preserves server KV/APC state across Phases 1–6 and **never resets a shared service**
(`never_reset_service=true`). Independent cold controls for fork parity run **after** Phase 6 so
they never evict measured sessions.

| Phase | Workload | Verification |
| --- | --- | --- |
| `phase1_cold_baseline` | Isolated cold baseline with fresh seeded prompts | Records actual token counts and verifies cold cache evidence (`clean_start`). |
| `phase2_interleaved_long` | Interleaves 4 independent sessions targeting 64K tokens each (`--target-context-tokens`) | Tracks private facts, warm tail reuse, and checkpoint pressure. |
| `phase3_shared_prefix` | Runs 4 agents sharing a repository prefix with distinct suffixes | Measures shared prefix reuse and detects cross-session leakage. |
| `phase4_delayed_resume` | Resumes earlier Phase 2 sessions after intervening Phase 3 traffic | Verifies retained private facts and measures client-estimated recomputation separately from engine counters. |
| `phase5_midpoint_fork` | Forks from a historical midpoint, invokes typed fixture tools, then resumes the original branch | Verifies fork deterministic output against an isolated cold reference (run after Phase 6) and verifies original-tail recovery with zero fork-to-main leakage. |
| `phase6_endurance_loop` | Alternates new and returning sessions, repeating Phases 2–5 for 30–60 minutes | Quantifies first-to-last time-window drift and recovery under sustained pressure. |

### Separate Result Series

Real model-directed tool use (`--series-mode tool_use`) and synthetic multi-turn replay
(`--series-mode synthetic_replay`) are **always kept in strictly separate series**
(`report.series["tool_use"]` and `report.series["synthetic_replay"]`). Use `--series-mode both`
to run both series independently in one invocation without mixing their metrics.

For `tool_use`, Evalith validates every streamed tool call's name, strictly typed JSON arguments
(`lookup_fact(key: str, namespace: str)` and `verify_checkpoint(branch: str, step: int)`),
unique preserved `tool_call_id`, stream completion, and final answer against an independent oracle.

## Built-in Profiles

- `smoke`: Short diagnostic profile exercising all 6 phases + isolated cold control (defaults to
  `diagnostic_only=true`; cannot certify a winner).
- `agent_4x48k`: 4× 48K regular long-context workload (fits comfortably within a 320K KV pool).
- `agent_4x64k`: 4× 64K near-capacity boundary workload tuned for a 320K KV pool.
- `agent_4x74k_pressure`: 4× 74K checkpoint/KV pressure workload designed to trigger reclaim paths.
- `agent_shared_repo`: 6× agents sharing a 48K repository prefix with distinct suffixes.
- `agent_cache_pollution`: Alternating independent 48K sessions and 40K shared-prefix sessions to
  stress stale-cache retention.
- `endurance_64k_30m` / `endurance_64k_60m`: Extended 30- and 60-minute 64K endurance profiles.

All lengths, session counts, concurrency, duration, SLOs, and KV/generation headroom budgets are
configurable via CLI flags or `--config plan.yaml`. Pass `--cold-control-endpoint` when a second
isolated cold endpoint is available so Phase 5 cold fork parity sends byte-identical fork messages.

## Pre-Flight Headroom Check & Smoke Run

Always specify `--max-model-len` and `--kv-cache-capacity-tokens` when known so Evalith verifies
aggregate KV and generation headroom before sending traffic.

```bash
# Quick 6-phase smoke test against an isolated endpoint (diagnostic only)
evalith endurance \
  --endpoint http://127.0.0.1:18192 \
  --model Qwen/Qwen3.8-Flash-Next-NVFP4 \
  --profile smoke \
  --engine zstep \
  --version incumbent-sha \
  --hardware sm120-8x5090 \
  --tp-size 8 \
  --max-model-len 131072 \
  --kv-cache-capacity-tokens 524288 \
  --metrics-url http://127.0.0.1:18192/metrics \
  --output receipts/endurance_smoke.json \
  --save-receipt receipts/endurance_smoke.receipt.v1.json
```

### Telemetry & Unexercised Paths

- Optional `--metrics-url` (Prometheus text format for `zstep:*`, `xengine:*`, `vllm:*`, `DCGM_*`)
  and `--gpu-telemetry-url` (JSON sidecar) collect KV eviction, checkpoint reclaim, active-tail
  eviction, and GPU memory time series.
- Counter deltas are computed per phase. Missing counters are recorded as `null` (`"unavailable"`),
  **never `0`**. Monotonic counter drops are flagged as `"counter_reset"` with `delta=null`.
- Client-side `estimated_recomputation` is always labeled `"client_estimate_not_engine_counter"`,
  strictly separate from direct engine counters. Eviction attribution requires direct counter
  evidence (`eviction_attribution.status == "direct_evidence"`).
- `pressure_evidence.unexercised_paths` explicitly lists every pressure or recovery path that was
  not observed during the run.

## Reproducible Incumbent vs Candidate AB/BA Comparison

To certify an optimization candidate against the approved incumbent:

1. Deploy incumbent (`A`) and candidate (`B`) on identical isolated hardware with identical model,
   KV capacity, concurrency, and `--seed` / `--profile` budgets.
2. Run at least two paired iterations in balanced `AB` and `BA` order (`--no-diagnostic`):

```bash
# Pair 1 (AB order): run incumbent A, then candidate B with matched seed=42
evalith endurance \
  --endpoint "$INCUMBENT_ENDPOINT" --model "$MODEL" \
  --profile endurance_64k_30m --seed 42 --cache-state clean_start --no-diagnostic \
  --engine zstep --version "$INC_REV" --hardware "$HW" --tp-size 8 \
  --metrics-url "$INCUMBENT_ENDPOINT/metrics" \
  --output receipts/pair1_inc_ab.endurance.json \
  --save-receipt receipts/pair1_inc_ab.receipt.v1.json

evalith endurance \
  --endpoint "$CANDIDATE_ENDPOINT" --model "$MODEL" \
  --profile endurance_64k_30m --seed 42 --cache-state clean_start --no-diagnostic \
  --engine zstep --version "$CAND_REV" --hardware "$HW" --tp-size 8 \
  --metrics-url "$CANDIDATE_ENDPOINT/metrics" \
  --output receipts/pair1_cand_ab.endurance.json \
  --save-receipt receipts/pair1_cand_ab.receipt.v1.json

# Pair 2 (BA order): run candidate B first, then incumbent A with matched seed=43
evalith endurance \
  --endpoint "$CANDIDATE_ENDPOINT" --model "$MODEL" \
  --profile endurance_64k_30m --seed 43 --cache-state clean_start --no-diagnostic \
  --engine zstep --version "$CAND_REV" --hardware "$HW" --tp-size 8 \
  --metrics-url "$CANDIDATE_ENDPOINT/metrics" \
  --output receipts/pair2_cand_ba.endurance.json \
  --save-receipt receipts/pair2_cand_ba.receipt.v1.json

evalith endurance \
  --endpoint "$INCUMBENT_ENDPOINT" --model "$MODEL" \
  --profile endurance_64k_30m --seed 43 --cache-state clean_start --no-diagnostic \
  --engine zstep --version "$INC_REV" --hardware "$HW" --tp-size 8 \
  --metrics-url "$INCUMBENT_ENDPOINT/metrics" \
  --output receipts/pair2_inc_ba.endurance.json \
  --save-receipt receipts/pair2_inc_ba.receipt.v1.json
```

3. Adjudicate with predeclared thresholds via `evalith endurance-compare`:

```bash
evalith endurance-compare \
  --candidate receipts/pair1_cand_ab.endurance.json \
  --candidate receipts/pair2_cand_ba.endurance.json \
  --incumbent receipts/pair1_inc_ab.endurance.json \
  --incumbent receipts/pair2_inc_ba.endurance.json \
  --orders AB,BA \
  --min-pairs 2 \
  --min-warm-samples 20 \
  --max-warm-p50-reg 5.0 \
  --max-warm-p95-reg 10.0 \
  --max-warm-p99-reg 15.0 \
  --max-tpot-p95-reg 5.0 \
  --max-goodput-reg 3.0 \
  --min-warm-ttft-improvement 2.0 \
  --min-goodput-gain 1.0 \
  --json-out receipts/endurance_verdict.json \
  --markdown-out receipts/endurance_verdict.md
```

### Verdict Exit Codes & Admission Rules

- `0` (`ACCEPTED`): All canonical, endurance, and APC recovery (`APC-01`..`APC-05`) gates passed;
  unique independent `run_id`s and recomputed `content_sha256` digests across balanced `AB`/`BA`
  pairs with verified execution timestamps and consistent engine versions; deterministic
  `workload_id` and `workload_prompts_sha256` matched (zero random `run_id` prompt pollution);
  formal goodput measured strictly over `measured_wall_s` (excluding `cold_control_wall_s`);
  zero warm-tail/TPOT/goodput/drift regressions; and predeclared gain threshold met.
- `1` (`REJECTED`): Any required correctness/isolation/fork-parity/completeness/APC-reuse gate
  failed (including `APC-02` zero warm reuse, `APC-04` contaminated cold reference, `APC-05`
  oracle/leakage failure), GPU memory budget exceeded, warm tails regressed (including faster cold
  TTFT paired with worse warm tails, flagged as `cold_faster_warm_tail_worse`), or candidate failed
  to beat predeclared gain threshold.
- `2` (`INCONCLUSIVE`): Diagnostic run (`diagnostic_only=true` emits `receipt_kind="diagnostic"`
  and `certification_eligible=false` with a fail-closed `certification_eligibility` gate so neither
  Evalith nor Evolith can promote it), cloned/duplicate AB/BA reports or mismatched execution
  order, missing GPU memory telemetry when `--max-gpu-memory-mb` is configured, `APC-01` missing
  warm `cached_tokens` telemetry, insufficient AB/BA pairs or warm samples, unexercised required
  pressure paths, or incompatible model/hardware/budget/schedule metadata.

### Clean-Start vs Preloaded Runs

Use `--cache-state clean_start` and `--cache-state preloaded` with matched `--seed` and identical
profile budgets to isolate stale-cache retention behavior. Compare them programmatically via
`evalith.compare_clean_start_vs_preloaded(clean_report, preloaded_report)`.

### Evolith Receipt Consumption

Each `--save-receipt` file conforms to the frozen, privacy-scrubbed `evalith.receipt.v1` contract
(`ReceiptV1`), including combined canonical + endurance fail-stop gates, per-phase scenarios, and
aggregated `agent_trace` SLO goodput metrics. Verify privacy before archiving or publishing:

```bash
evalith scrub-check receipts/
```

## Verification via Intranet Linux CI

Run the full test suite and bytecode compilation on intranet Linux:

```bash
./scripts/ci_linux.sh
```

## Wave 36B isolated hardware matrix

Use a separate fresh offline deployment for each cell. Pin the exact same model
weights, tokenizer, chat template, output limits, APC settings, TP8, 256000
model limit and 320000-token KV pool. Record the build, engine launch arguments,
driver, clocks, model revision and GPU inventory alongside the reports.
Disable speculative decoding for the common baseline unless all engines support
the same mode. If an engine lacks the model or tool interface, record the
capability gap and keep the matrix incomplete. Do not substitute another model.
The client records declared hardware and policy. It cannot configure or attest
to the running server. No reset, launch or shutdown command is issued.

| Cell | Hardware | Server setting |
|---|---|---|
| 5090-lru | 8 RTX 5090 | zstep --apc-eviction-policy lru |
| 6000d-lru | 8 RTX 6000D | zstep --apc-eviction-policy lru |
| 6000d-2q | 8 RTX 6000D | zstep --apc-eviction-policy 2q |
| 6000d-slru | 8 RTX 6000D | zstep --apc-eviction-policy slru |
| 6000d-xengine | 8 RTX 6000D | XEngine with APC |
| 6000d-sglang | 8 RTX 6000D | SGLang with APC |

Run once per cell in an Evalith environment. Supply the isolated OpenAI endpoint,
Prometheus metrics URL and JSON GPU telemetry URL. Use the same model ID and
seed in every cell. Keep the cold control mode consistent. If using an isolated
cold control, provision a fresh equivalent server for each run. The single-server
fallback changes the cold prompt framing. Include --tested-patch for all four
zstep runs when testing an unmerged patch, using the exact build input bytes.

```bash
export PYTHONPATH=src
python -m evalith --help
python scripts/wave36b.py run "$CELL" "$ROUND_DIR" --minutes 30 --seed 42 \
  --endpoint "$ENDPOINT" --metrics-url "$METRICS_URL" \
  --gpu-telemetry-url "$GPU_JSON_URL" --model "$MODEL_ID" --version "$BUILD_ID"
python scripts/wave36b.py summary "$ROUND_DIR"
```

Use 60 for the longer run. Duration applies to Phase 6 only. Six serial cells
require at least three or six hours plus setup and earlier phases. Preserve each
failed attempt and use fresh paths for retries. The 4x64K preset estimates
285184 aggregate tokens. The 4x74K pressure preset requires 326144 under these
headroom rules and must run in a separate larger-capacity experiment.
Review telemetry coverage, unexercised paths and actual token counts before
interpreting results. Missing counters remain unavailable. These comparisons
are diagnostic. Use separate non-diagnostic matched AB/BA runs against the
approved incumbent for each policy before promotion.
