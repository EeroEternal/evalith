# Evalith

**Independent, engine-agnostic LLM inference gain evaluator and fail-stop correctness judge.**

Evalith serves as the trusted evaluator ("裁判") separated from inference optimizers (`evolith`) and serving engines (`zstep`, `XEngine`, `vLLM`, `SGLang`, or any OpenAI-compatible server).

## Why Evalith Exists

- **Fail-Stop Correctness First**: Greedy math/factual checks, **4.5K repeated-filler needle-in-a-haystack** (catches numerical instability such as Neumann-series cancellation on correlated keys), **32K long-context needle + warm APC hit**, and **concurrent non-64-aligned APC checkpoint save/restore** must pass before any performance gain is admitted.
- **Engine-Agnostic & Zero Heavy Deps**: Pure Python HTTP client over `/v1/chat/completions` + `/health` — zero `torch`, zero `CUDA`, zero `Z3`. Auto-calibrates prompt word-to-token ratio directly against the live endpoint.
- **Cold-JIT Jitter Detection**: Automatically detects when the first high-concurrency batch pays cold Triton/graph compilation overhead (`COLD_JIT_WARNING`).
- **Safe Remote Docker Overlay Sandbox**: `evalith sandbox-run` inspects running containers, allocates strictly free GPUs (never touching occupied cards), mounts candidate repo diffs `:ro`, isolates Triton/Torch caches from `:ro` model volumes, and guarantees cleanup in `try/finally`.
- **Frozen `Receipt v1` & Sanitized PR Reports**: Persists append-only sanitized JSON receipts (`evalith.receipt.v1`), adjudicates Candidate vs Incumbent & Competitor under deterministic regression rules, and renders privacy-scrubbed Markdown comparison tables.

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
```

## Architecture

- `src/evalith/schema.py` — Frozen `ReceiptV1` (`evalith.receipt.v1`), `ComparisonVerdict` (`evalith.verdict.v1`), `SuiteSpec`, `DeployProfileSpec`.
- `src/evalith/gates.py` — Fail-stop greedy, repeated-filler needle, long-context needle, and concurrent misaligned APC gates.
- `src/evalith/runner.py` — Auto-calibrated workload matrix runner (concurrency & RPS sweeps, prefix-cache hit warmup, cold-JIT detector).
- `src/evalith/deploy.py` — Safe remote Docker overlay sandbox with free-GPU detection and `try/finally` cleanup.
- `src/evalith/compare.py` — Admission verdict engine, append-only ledger, and privacy-scrubbed PR Markdown renderer.
- `src/evalith/privacy.py` — RFC1918 IP, internal registry, credential, and host-path scrubber.
- `skills/evalith/SKILL.md` — Agent skill for standardized gain verification.
