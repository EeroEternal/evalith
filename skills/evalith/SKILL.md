---
name: evalith
description: Run standardized fail-stop correctness/needle/APC gates, serving benchmarks, and candidate-vs-incumbent gain verdicts using Evalith before claiming any LLM inference speedup.
---

# Evalith Gain Verification Workflow

Use `evalith` whenever evaluating a performance optimization, kernel change, or serving release across `zstep`, `XEngine`, `vLLM`, or any OpenAI-compatible inference engine.

## Mandatory Rules

1. **Never estimate gains from microbenchmarks alone**: Always verify end-to-end with `evalith run` or `evalith sandbox-run`.
2. **Never skip accuracy/APC gates for an `ACCEPTED` verdict**: Always run the full fail-stop gate suite (`greedy_math`, `greedy_factual`, `needle_4k_repeated_cold/warm_apc`, `needle_32k_long_cold/warm_apc`, `misaligned_concurrent_apc`).
3. **Never touch occupied GPUs**: When deploying remotely, use `evalith sandbox-run` which auto-detects strictly free GPUs and cleans up containers + `/tmp` in `try/finally`.
4. **Sanitize before publishing**: Run `evalith scrub-check` on any report before pasting into a PR or release note.

## Standard Commands

```bash
# Quick gate-only check on a live endpoint
evalith gate --endpoint http://127.0.0.1:18192 --model <model> --suite quick_smoke

# Full evaluation + verdict against incumbent and competitor receipts
evalith run \
  --endpoint http://127.0.0.1:18192 \
  --model <model> \
  --engine zstep --version <sha> --hardware <hw> --tp-size <tp> \
  --suite qwen4_plan1_plan2 \
  --incumbent <incumbent.json> \
  --competitor <competitor.json> \
  --save-receipt <candidate.json> \
  --markdown-out <report.md>

# Multi-fidelity early-stopping funnel (L0 micro -> L1 gates/logprob/probe -> L2 full + 95% CI)
evalith funnel \
  --endpoint http://127.0.0.1:18192 --model <model> \
  --l1-probe p1_8k_0pct_c31 --l1-probe p1_32k_0pct_c16 \
  --ref-logprob <bf16_lp.json> --l2-repeats 2 \
  --incumbent <incumbent.json> --competitor <competitor.json> \
  --save-receipt <candidate.json> --ledger receipts/ledger.jsonl --markdown-out <report.md>

# Second-order ledger analysis (regressions, TP scaling anomalies, ROI targets, failure clusters)
evalith analyze receipts/ledger.jsonl --target-engine zstep --competitor-engine vllm

# Verify privacy cleanliness before attaching to PR or committing to baselines/
evalith scrub-check baselines/ <candidate.json> <report.md>

# Archive full raw receipts, logprob dumps, and ledgers to Google Drive (idempotent)
# Canonical archive root (`evalith-archive`): https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO
evalith sync-gdrive receipts/ --folder-id 1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO --subdir <hw>/<model>/tp<N>
```
