# Independent infrastructure diagnostics

Use a separate judge environment with no candidate code on its Python path.
Keep fixtures, reference outputs and the contract pin on the controller.
Supply credentials through EVALITH_API_KEY. The endpoint is the service
root. Files are created exclusively. Retain failed reports.

```bash
pin=$(evalith infra freeze spec.json workload.json quality.json lock.json)
evalith infra run lock.json workload.json quality.json run1.json "$pin" "$ENDPOINT"
evalith infra run lock.json workload.json quality.json run2.json "$pin" "$ENDPOINT"
evalith infra repeatability lock.json workload.json quality.json "$pin" run1.json run2.json
```

Generate schemas from InfraContract, TokenTrace and SourceSuite with
`model_json_schema()`. Use JSON arrays for tuple fields. The controller
must independently verify model, hardware, image, tokenizer, gateway and
judge identities. The quality file is pinned as opaque data. This runner
does not execute policy code. GPU time and hard process deadlines require
an external supervisor. Wall and reported token overages invalidate runs.
Streaming requests can finish after the deadline. Source input usage is
known only after the reply.

The token_trace track requires streaming /v1/completions with integer IDs,
ignore_eos and reported usage. Equal block labels share deterministic IDs.
A parent must precede its children in the same session. Parent completion
orders requests. Each turn supplies its full prompt. Generated output is
never spliced into a child. Trace block size controls generation, not KV
page size. Require min_cached from independently verified physical layout
for warm trials. Null cache usage is unknown. Use expected_content_sha256
for exact visible text comparisons. Repeatability checks only visible text,
counts and coverage. A stable result can still be incorrect.

The source_agent track runs sequential /v1/chat/completions with a
required read_source call, then asks for top-level Python definition line
numbers. Sources are in the fixture and parsed without executing them.
Each case starts with empty history. Tool timing measures the first
stream event. No raw prompt, tool contents or credential is in the report.

Both tracks produce diagnostic_only data. Completion and TTFT SLO are
separate. No run writes ReceiptV1 or grants admission.
