# Evalith

**Independent, engine-agnostic LLM inference gain evaluator and fail-stop correctness judge.**

Evalith serves as the trusted evaluator ("裁判") separated from inference optimizers ([`evolith`](https://github.com/EeroEternal/evolith)) and serving engines ([`zstep`](https://github.com/EeroEternal/zstep), [`XEngine`](https://github.com/EeroEternal/XEngine), `vLLM`, `SGLang`, or any OpenAI-compatible server).

## Related Repositories & Archives

- **Evaluator (this repo)**: [`EeroEternal/evalith`](https://github.com/EeroEternal/evalith)
- **Self-Evolving Optimizer**: [`EeroEternal/evolith`](https://github.com/EeroEternal/evolith)
- **Serving Engines**: [`EeroEternal/zstep`](https://github.com/EeroEternal/zstep) · [`EeroEternal/XEngine`](https://github.com/EeroEternal/XEngine)
- **Evalith Full Benchmark Archive (Google Drive)**: https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO
- **Evolith RSI Evidence Archive (Google Drive)**: https://drive.google.com/drive/folders/1iKYeTEqklUeSbzb6sitYEpdDwwg1CO_0

## Why Evalith Exists

- **Fail-Stop Correctness First**: Greedy math/factual checks, **4.5K repeated-filler needle-in-a-haystack** (catches numerical instability such as Neumann-series cancellation on correlated keys), **32K long-context needle + warm APC hit**, and **concurrent non-64-aligned APC checkpoint save/restore** must pass before any performance gain is admitted.
- **Engine-Agnostic & Zero Heavy Deps**: Pure Python HTTP client over `/v1/chat/completions` + `/health` — zero `torch`, zero `CUDA`, zero `Z3`. Auto-calibrates prompt word-to-token ratio directly against the live endpoint.
- **Cold-JIT Jitter Detection**: Automatically detects when the first high-concurrency batch pays cold Triton/graph compilation overhead (`COLD_JIT_WARNING`).
- **Safe Remote Docker Overlay Sandbox**: `evalith sandbox-run` inspects running containers, allocates strictly free GPUs (never touching occupied cards), mounts candidate repo diffs `:ro`, isolates Triton/Torch caches from `:ro` model volumes, and guarantees cleanup in `try/finally`.
- **Frozen `Receipt v1` & Sanitized PR Reports**: Persists append-only sanitized JSON receipts (`evalith.receipt.v1`), adjudicates Candidate vs Incumbent & Competitor under deterministic regression rules, and renders privacy-scrubbed Markdown comparison tables.

## Long-context agent & APC endurance benchmarks

- [Run `evalith long-agent`](docs/long-agent.md) to test long-context recall, streamed tool calls, multi-turn prefix reuse and task completion latency on an OpenAI-compatible endpoint.
- [Run `evalith endurance` & `evalith endurance-compare`](docs/apc-endurance.md) for the six-phase APC recovery and regression endurance benchmark (cold baseline, interleaved 64K sessions, shared-prefix leakage guard, delayed resume, midpoint fork vs isolated cold control, sustained endurance loop, Prometheus telemetry deltas, AB/BA comparison, and Evolith `Receipt v1` emission).

## Quickstart

```bash
pip install -e .

# 1. List built-in declarative suites
evalith suites

# 2. Run fail-stop correctness + needle + APC gates only
evalith gate --endpoint http://127.0.0.1:18192 --model Qwen/Qwen4-35B-A3B

# 3. Run full suite against any live OpenAI endpoint (zstep / XEngine / vLLM)
evalith run \
  --endpoint http://127.0.0.1:18192 \
  --model Qwen/Qwen4-35B-A3B \
  --engine zstep \
  --version v1.6.5 \
  --hardware ppu-zw810e \
  --tp-size 2 \
  --suite qwen4_plan1_plan2 \
  --save-receipt receipts/zstep_v1.6.5_tp2.json \
  --ledger receipts/ledger.jsonl \
  --incumbent receipts/zstep_v1.6.4_tp2.json \
  --competitor receipts/vllm_0.34_tp2.json \
  --markdown-out receipts/pr_summary.md

# 4. Deploy candidate worktree overlay onto strictly free remote GPUs, run, compare, and auto-clean
export EVALITH_SSH_PASS=...
evalith sandbox-run \
  --profile profiles/local/ppu_zw810e_qwen4_tp2.yaml \
  --host <remote-host> \
  --password-env EVALITH_SSH_PASS \
  --overlay ~/github/zstep-worktree \
  --suite qwen4_plan1_plan2 \
  --incumbent receipts/zstep_v1.6.5_tp2.json \
  --save-receipt receipts/candidate_tp2.json

# 5. Compare saved receipts offline and generate PR-ready Markdown
evalith compare receipts/candidate_tp2.json \
  --incumbent receipts/zstep_v1.6.5_tp2.json \
  --competitor receipts/vllm_0.34_tp2.json

# 6. Capture a BF16 top-K logprob reference & audit quantization/kernel drift (supports --teacher-forced & offline --candidate)
evalith logprob-probe --endpoint http://127.0.0.1:18192 --model Qwen/Qwen4-35B-A3B --save receipts/bf16_lp.json
evalith logprob-probe --endpoint http://127.0.0.1:18192 --model Qwen/Qwen4-35B-A3B --reference receipts/bf16_lp.json --teacher-forced
evalith logprob-probe --candidate receipts/cand_lp.json --reference receipts/bf16_lp.json

# 7. Run L0 -> L1 -> L2 multi-fidelity early-stopping funnel with Bootstrap 95% CI
evalith funnel \
  --endpoint http://127.0.0.1:18192 --model Qwen/Qwen4-35B-A3B \
  --l1-probe p1_8k_0pct_c31 --l1-probe p1_32k_0pct_c16 \
  --ref-logprob receipts/bf16_lp.json --l2-repeats 2 \
  --incumbent receipts/zstep_v1.6.5_tp2.json --save-receipt receipts/candidate.json --ledger receipts/ledger.jsonl

# 8. Second-order ledger distillation (version regressions, TP scaling anomalies, ROI targets, failure clusters)
evalith analyze receipts/ledger.jsonl --target-engine zstep --competitor-engine vllm --markdown-out receipts/analysis.md

# 9. Sync full local receipts/logprob/ledger archive to Google Drive (idempotent, preserves file IDs)
# Canonical archive root: https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO
evalith sync-gdrive receipts/ \
  --folder-id 1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO \
  --subdir ppu-zw810e/qwen4-35b-a3b/tp2 \
  --manifest-out receipts/gdrive-sync-manifest.json

# 10. Scan baselines/ or PR reports for privacy leaks
evalith scrub-check baselines/
```

## Architecture

- `src/evalith/schema.py` — Frozen `ReceiptV1` (`evalith.receipt.v1`), `ComparisonVerdict`, `LogprobDriftResult`, `BootstrapInterval`, `SuiteSpec`, `DeployProfileSpec`.
- `src/evalith/gates.py` — Fail-stop greedy, neutral-wording repeated-filler & long-context needle, misaligned concurrent APC, and dual APC telemetry (`cached_tokens` + warm/cold speedup).
- `src/evalith/logprob_probe.py` — High-sensitivity greedy & `--teacher-forced` top-K logprob fingerprinting with prefix-aligned cascading drift detection.
- `src/evalith/runner.py` — Auto-calibrated workload matrix runner (concurrency & RPS sweeps, prefix-cache hit warmup, cold-JIT detector).
- `src/evalith/funnel.py` — Multi-fidelity L0 -> L1 -> L2 early-stopping funnel + non-parametric Bootstrap 95% CI.
- `src/evalith/analyze.py` — Second-order ledger distillation (longitudinal regressions, cross-TP scaling audit, regime ROI ranker, `ITL p99` decode stall alerts, telemetry anomaly filtering, failure clustering).
- `src/evalith/deploy.py` — Safe remote Docker overlay sandbox with free-GPU detection and `try/finally` cleanup.
- `src/evalith/compare.py` — Admission verdict engine (`TTFT / TPOT / ITL p99 / TPS`), telemetry sanity guard, append-only ledger, and privacy-scrubbed PR Markdown renderer.
- `src/evalith/gdrive_sync.py` — Idempotent Google Drive full-archive sync (`evalith sync-gdrive`) with rate-limit retry and optional scrubbing.
- `src/evalith/telemetry.py` — Pure-HTTP optional Prometheus/JSON telemetry adapters with per-phase counter deltas, reset detection, missing-as-unavailable guarantees, and direct-evidence eviction attribution.
- `src/evalith/endurance.py` — Six-phase APC long-context agent endurance benchmark (`evalith endurance`), pre-flight KV/generation headroom checks, typed fixture tool validation, cross-session leakage & fork-vs-cold parity gates, and Evolith `ReceiptV1` conversion.
- `src/evalith/endurance_compare.py` — Repeated AB/BA endurance comparison engine (`evalith endurance-compare`), independent cold vs warm tail reporting (`cold_faster_warm_tail_worse` trap detection), diagnostic-run certification block, and clean-start vs preloaded comparator.
- `src/evalith/privacy.py` — RFC1918 IP, internal registry, credential, and host-path scrubber.
- `baselines/` — Git-tracked, `scrub-check`-protected official baseline `ReceiptV1` artifacts and comparison reports. Full long-term archive lives in Google Drive (`evalith-archive`: https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO).
- `skills/evalith/SKILL.md` — Agent skill for standardized gain verification.

## Diagnose batch-dependent greedy drift

```bash
evalith greedy-probe "$ENDPOINT" "$MODEL" "$PROMPT" \
  --companion "$PROMPT" --companion "$OTHER_PROMPT" --compare-serial --repeats 4
```

The streaming probe checks repeated outputs across slots for every distinct prompt.
With `--compare-serial`, a second pass requests non-streaming token log probabilities.
It obtains one isolated reference per distinct prompt and compares each concurrent
response against the matching reference. The report includes zero-based request and
token indices plus the chosen token's log probability minus the best reported
alternative's log probability. A missing alternative yields a null gap. Incomplete
token traces, missing usage, tool calls and differing finish reasons fail the
comparison. Only stop and length are valid finish reasons. Request concurrency does not guarantee that the
server schedules all requests in one GPU batch.

## Check greedy outputs across builds

Capture a trusted report before changing the server, then replay the same workload
against the next build.

```bash
evalith greedy-probe "$BASE" "$MODEL" "$PROMPT" --companion "$SECOND" > reference.json
evalith greedy-probe "$NEXT" "$MODEL" "$PROMPT" --companion "$SECOND" --reference reference.json
```

The reference must be a passing report produced with workload fingerprints.
Keep the model name, prompt order, token budget and repetition count identical.
The command checks the full streaming sample grid and exits with code 1 on drift,
including stable differences between builds. Invalid references and mismatched
workloads fail before inference. The digest identifies the supplied report but
does not authenticate its origin. Protect local reports as sensitive data.
Separate serial token and tool diagnostics are only run when requested.
