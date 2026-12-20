# DeepSeek V4.1 Flash 1214 source-agent comparison

Both engines used Nebula, TP8, DSpark K5, prefix caching, 2048-token chunks, eight slots and a 65536-token context limit. Only the baseline manifest differed between paired contracts. The vLLM package and HTTP version endpoint both reported 0.35.0.

| Run | Passed | Output tok/s | Tool ms | Source returned ms | Follow-up ms | Task P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| wave11/default (XEngine) | 348/350 | 40.39 | 133.91 | 749.16 | 65.02 | 1851.26 |
| v035 (vLLM 0.35.0) | 343/350 | 38.28 | 174.12 | 591.23 | 156.68 | 1717.84 |

Each engine ran once. XEngine had 5.53% higher active throughput and slower P95 tasks. Both produced 16,538 output tokens. Reported prompt totals differed by 1,750 tokens. Cache telemetry was unavailable for vLLM.

The regression in `tests/test_infra.py` uses a minimal synthetic fixture to check that two correct follow-ups preserve an earlier wrong answer and its first divergence. It also checks a fully correct control. The shared error pattern does not establish a cause.

## Measurement contract

These are GPU measurements of a **synthetic development workload** on eight RTX 6000D cards. They are diagnostic evidence only. Each run executes the same 350 task IDs across four rotating Python fixtures. Each task makes four serial HTTP requests through Nebula, forcing one source read followed by three definition-line questions. The final two questions reuse the conversation. Repeats share the same tasks.

[Observations](observations.json) retain per-run SHA-256 digests of the original JSONL bytes and of the ordered array of 14 contracts (sorted keys, compact JSON). The private logs are excluded. Each run passed the task-order, contract digest and 1,400 HTTP status checks. Every failed task gave line 86 for the definition of `env_int` on line 85. An HTTP success alone cannot establish correctness.

Output throughput divides reported output tokens by the sum of the 14 active group durations, excluding startup and inter-group pacing. Combine runs by summing tokens and durations before dividing. Task P95 uses nearest rank on the sum of the four request durations. Stage latencies are mean first streaming events, which may precede visible text. The follow-up statistic includes every follow-up regardless of cache telemetry.
