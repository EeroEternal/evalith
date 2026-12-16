# Long-context tool-use evaluation

Use `evalith long-agent` to measure whether a model can find an issue deep in a
long prompt, follow a chain of tool results and retain the initial issue ID.
Use `evalith run --suite qwen4_plan1_plan2` for fixed-output serving throughput
and `evalith agent-trace` for synthetic fork and compaction replay.

## Run against an isolated endpoint

Set `ENDPOINT` to an OpenAI-compatible base URL without `/v1`, `MODEL` to the
served name and `ENGINE_REV` to the tested revision. Use `EVALITH_API_KEY`
if needed. The endpoint must support streaming tool calls with automatic tool
selection, usage with explicit cached token counts (including zero) and APC.
The standard gate suite includes an approximately 32K prompt even if the
requested workload is shorter. Allow headroom for chat formatting, generated
tokens and tool responses. Start with one session at a time.

```bash
evalith long-agent --endpoint "$ENDPOINT" --model "$MODEL" \
  --engine zstep --version "$ENGINE_REV" --hardware 8x5090-TP8 \
  --contexts 8192,16384,32768 --sessions 3 --concurrency 1 \
  --hops 3 --seed 42 --no-enable-thinking \
  --output reports/long-agent-c1.json
```

Use `--no-enable-thinking` on reasoning models (such as Qwen3.8) when evaluating
tool-call latency without unbounded `<think>` budget consumption, or raise
`--max-tokens` when measuring thinking mode. Use `--apc-mode off` for APC-off
baselines, `--apc-mode diagnostic` to observe multi-session checkpoint evictions
without fail-stopping on cache misses, and `--shared-prefix` to evaluate
concurrent agents sharing one long repository archive.

For an endpoint provisioned for a 128K total sequence, try this longer run
after checking aggregate KV capacity. The final prompt includes all earlier
messages. Lower the initial length or the number of hops for smaller budgets.

```bash
evalith long-agent --endpoint "$ENDPOINT" --model "$MODEL" \
  --engine zstep --version "$ENGINE_REV" --hardware 8x5090-TP8 \
  --contexts 65536,98304 --sessions 3 --concurrency 1 \
  --hops 20 --result-tokens 256 --max-tokens 512 --seed 42 \
  --output reports/long-agent-20hop.json
```

## Protocol and interpretation

1. Evalith runs the canonical accuracy, needle and APC gates with fail-fast
   enabled. A token calibration probe follows. Neither is timed as a task.
2. Each size runs independently. The seeded synthetic archive has two retired
   IDs and one active ID at 10%, 50% or 90% of filler words, rotating by session.
   A fresh identifier near the start discourages reuse across sessions. The
   server-reported first prompt must be within 10% of the target. First-turn
   TTFT includes any shared template cache hits. No engine cache is flushed.
3. At temperature zero the model must emit exactly one `lookup_issue` call
   per hop. Evalith checks the name, arguments and call ID before returning
   synthetic notes and the next issue ID or resolution. Each request includes
   the previous assistant calls and tool messages. No external tool runs.
   The final response must exactly match the original ID and resolution.
4. Each session costs at most `hops + 1` measured requests. Every follow-up
   must report a positive cache hit. A failed check stops new turns and later
   tiers. In-flight requests may finish. Exit code 1 preserves diagnostics
   without performance summaries. Use a fresh output path for each run.

The JSON schema is `evalith.long_agent.v1`. Per-turn records include prompt,
cached and completion tokens, `finish_reason`, `reasoning_chars`, TTFT, TPOT and
wall time. Tier summaries report first/follow-up TTFT (`p50/p95/p99`), TPOT
(`p50/p95/p99`), aggregate `output_tps`, `cache_miss_turns`, follow-up cache
ratio and `completed_tasks_per_min`. TTFT starts at the first content, reasoning
or tool-call delta. TPOT is a client estimate and is null for one-token
responses. Tool response time covers the model request through stream completion.
Task time includes local tool simulation and all model calls. Throughput includes
prompt preparation and concurrent scheduling. The follow-up cache ratio is total
cached tokens divided by total prompt tokens after turn zero. Reports omit
messages, generated text, endpoint and API key. Use public labels.

For comparisons keep the model, tokenizer, workload, concurrency and cache
settings fixed, alternate revisions in AB/BA order and repeat across seeds.
Report first and follow-up TTFT separately. Three sessions cover the depths
but cannot establish tail latency. This is a synthetic diagnostic workload
with live model calls. It does not measure general coding ability, external
tool latency or GPU kernel times and cannot approve a Receipt v1 promotion.
