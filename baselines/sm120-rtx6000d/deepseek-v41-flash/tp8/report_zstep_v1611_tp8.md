### Evalith Verdict: **REJECTED**

- **Candidate**: `zstep v1.6.11` | `deepseek-ai/DeepSeek-V4.1-Flash` | `sm120-rtx6000d` (`TP=8`)
- **Suite**: `qwen4_plan1_plan2` | **Run ID**: `1eaf719d85`
- **Gates**: PASS (7/7)
- **Note**: p1_128k_90pct_c4: completion_rate=0.000 < 0.990
- **Note**: p1_128k_90pct_c8: completion_rate=0.000 < 0.990

| Scenario | Candidate (TTFT / TPOT / ITL p99 / TPS) |
|---|---|
| Plan1 8K / 0% / C1 | `708.7 / 2.97 / 32.3 / 273.0` |
| Plan1 8K / 0% / C31 | `8978.4 / 22.86 / 249.6 / 973.4` |
| Plan1 32K / 0% / C1 | `2296.0 / 3.87 / 34.7 / 163.7` |
| Plan1 32K / 0% / C16 | `18703.7 / 25.82 / 272.7 / 358.8` |
| Plan1 128K / 90% / C4 | `0.0 / 0.00 / 0.0 / 0.0` |
| Plan1 128K / 90% / C8 | `0.0 / 0.00 / 0.0 / 0.0` |
| Plan2 2K / 0% / C1 | `414.4 / 3.21 / 32.6 / 248.9` |
| Plan2 2K / 0% / C8 | `1067.5 / 7.47 / 44.8 / 779.2` |
| Plan2 1K / 0% / 11.25 RPS | `1691.5 / 37.53 / 916.9 / 929.1` |
| Plan2 128 / 0% / C34 | `1047.3 / 17.13 / 125.5 / 1270.7` |
