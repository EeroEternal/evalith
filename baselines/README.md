# Evalith Official Baselines (`scrub-check` Protected)

This directory stores **sanitized, version-controlled official baseline receipts** (`ReceiptV1` JSON) and canonical comparison/analysis reports used as `--incumbent` or `--competitor` references across releases.

## Storage Tiering

| Tier | Location | Purpose | Retention & Policy |
|---|---|---|---|
| **Git Canonical Baselines** | `baselines/<hardware>/<model>/tp<N>/` | Compact official baseline receipts & summary reports for reproducible regression checks | Public Git-tracked; **CI-enforced zero privacy violations** (`find_privacy_violations`) and strict `ReceiptV1` schema validation |
| **Long-Term Full Archive** | Google Drive (`evalith sync-gdrive`) | Full raw accumulation of all runs, `*_lp.json` logprob fingerprints, append-only `ledger.jsonl`, candidate trial receipts, and reports | Unbounded private cloud storage; idempotent in-place updates via `evalith sync-gdrive` |

## Long-Term Google Drive Archive & Related Repos

- **Evalith Archive Root (`evalith-archive`)**: https://drive.google.com/drive/folders/1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO (`folder-id`: `1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO`)
- **TP=2 Initial Archive (`ppu-zw810e/qwen4-35b-a3b/tp2`)**: https://drive.google.com/drive/folders/152io7cNeotVKc2aKr5bYap6UmqpBwRgX
- **Ascend 950PR 8× Archive (`ascend-950pr/deepseek-v41-flash/tp8`)**: https://drive.google.com/drive/folders/1LjLov5UnvAy_HfEZ6ULzylAWPEq0Ws7P
- **Evolith Repo**: https://github.com/EeroEternal/evolith
- **Evolith RSI Archive (Google Drive)**: https://drive.google.com/drive/folders/1iKYeTEqklUeSbzb6sitYEpdDwwg1CO_0
- **Engine Repos**: https://github.com/EeroEternal/zstep · https://github.com/EeroEternal/XEngine

Sync new evaluation receipts and raw logs directly into the canonical Drive root:

```bash
evalith sync-gdrive receipts/ \
  --folder-id 1uxn9NlR6BYLoSApHeFpLgfS0Gctj9IEO \
  --subdir <hardware>/<model-slug>/tp<N> \
  --manifest-out receipts/gdrive-sync-manifest.json
```

## Naming Convention

```text
baselines/<hardware>/<model-slug>/tp<N>/
├── <engine>_<version>_<hardware>_tp<N>.json
├── compare_<candidate>_vs_<baseline>_tp<N>.md
└── analysis_tp<N>.md
```

## Mandatory Guardrails

Every file committed under `baselines/` is checked automatically in CI (`tests/test_evalith_deploy.py`):

1. `find_privacy_violations(content) == []` — zero RFC1918 private IPs, internal container registries, SSH credentials, or private host paths.
2. Every `.json` file must parse cleanly as `ReceiptV1` (or `LogprobFingerprintV1`).

Before adding new baselines manually, run:

```bash
evalith scrub-check baselines/ppu-zw810e/qwen4-35b-a3b/tp2/*
```
