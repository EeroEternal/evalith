import hashlib
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.infra import InfraContract, freeze
from evalith.source_agent import SourceSuite, run_source
from evalith.token_trace import TokenTrace, run_trace


def sha(b):
    return hashlib.sha256(b).hexdigest()


def plan(**overrides):
    spec = dict(
        schema_version="infra-task-v1",
        task="test",
        model="model",
        track="token_trace",
        split="development",
        origin="synthetic",
        schedule="asap",
        concurrency=1,
        context_limit=4096,
        ttft_slo_ms=100,
        budget=dict(gpu_seconds=60, wall_seconds=10, input_tokens=1000, generated_tokens=500),
    )
    spec.update(
        {
            key + "_sha256": sha(b"data")
            for key in (
                "hardware weights tokenizer baseline_manifest gateway judge quality workload"
            ).split()
        }
    )
    return InfraContract(**(spec | overrides))


def test_lock(tmp_path):
    w, q, out = [tmp_path / name for name in ("w", "q", "out")]
    w.write_bytes(b"data")
    q.write_bytes(b"data")
    p = plan()
    pin = freeze(p, w, q, out)
    assert InfraContract.model_validate_json(out.read_bytes()).verify(w, q, pin) == b"data"
    with pytest.raises(FileExistsError):
        freeze(p, w, q, out)
    for field in p.model_fields_set:
        if field.endswith("_sha256"):
            with pytest.raises(ValueError, match="controller pin"):
                plan(**{field: sha(b"changed")}).verify(w, q, pin)
    with pytest.raises(ValueError):
        plan(budget=p.budget.model_dump() | {"gpu_seconds": 59}).verify(w, q, pin)
    for path in (w, q):
        path.write_bytes(b"x")
        with pytest.raises(ValueError):
            p.verify(w, q, pin)
        path.write_bytes(b"data")
    with pytest.raises(ValueError):
        plan(concurrency=True)


def trace(**opts):
    root = dict(
        request="r", session="s", arrival_ms=0, blocks=["a"], input_tokens=128, output_tokens=2
    )
    child = root | dict(
        request="c", parent="r", input_tokens=129, blocks=["a", "b"], arrival_ms=1, min_cached=128
    )
    return TokenTrace.model_validate_json(
        json.dumps(
            dict(
                seed=9,
                vocabulary=list(range(80)),
                turns=[root, child | opts, child | dict(request="d", blocks=["a", "z"])],
            )
        )
    )


def result(**kw):
    return replace(
        ChatCompletionResult(
            True,
            200,
            128,
            128,
            2,
            1,
            1,
            content="85",
            finish_reason="stop",
            stream_done=True,
            reported_usage=True,
            reported_cache=True,
        ),
        **kw,
    )


@pytest.mark.parametrize("mode", ["asap", "arrival"])
def test_fork(mode):
    t = trace(expected_content_sha256=sha(b"85"))
    calls = []

    def respond(ids, n):
        calls.append(ids)
        return result(prompt_tokens=len(ids))

    r = run_trace(SimpleNamespace(token_completion=respond), plan(schedule=mode), t)
    assert r["complete"] and calls[0] == calls[1][:128] == calls[2][:128]
    assert calls[1] != calls[2] and calls[1] == trace().ids(t.turns[1])
    if mode == "arrival":
        assert r["samples"][1]["submitted_ms"] >= 1


@pytest.mark.parametrize(
    "kw",
    [
        dict(session="x"),
        dict(parent="d"),
        dict(blocks=["b", "b"]),
        dict(input_tokens=127),
        dict(request="r"),
        dict(min_cached=130),
    ],
)
def test_bad_paths(kw):
    with pytest.raises(ValueError):
        trace(**kw)


@pytest.mark.parametrize(
    "kw,reason",
    [
        (dict(ok=False, status_code=404), "endpoint_unavailable"),
        (dict(stream_done=False), "incomplete"),
        (dict(reported_usage=False), "incomplete"),
        (dict(prompt_tokens=129), "token_count"),
        (dict(completion_tokens=1), "token_count"),
    ],
)
def test_fail_stop(kw, reason):
    r = run_trace(SimpleNamespace(token_completion=lambda *_: result(**kw)), plan(), trace())
    assert not r["complete"] and r["output_tps"] is None
    assert [s["failure"] for s in r["samples"]] == [reason, "parent_failed", "parent_failed"]


def test_limits():
    with pytest.raises(ValueError, match="context"):
        run_trace(None, plan(context_limit=130), trace())
    with pytest.raises(ValueError, match="budget"):
        run_trace(None, plan(), trace(output_tokens=500))
    for cache in [False, True]:
        client = SimpleNamespace(
            token_completion=lambda ids, n, cache=cache: result(
                prompt_tokens=len(ids), reported_cache=cache
            )
        )
        r = run_trace(client, plan(), trace(expected_content_sha256=sha(b"86")))
        assert r["samples"][1]["failure"] == ("output_mismatch" if cache else "cache_miss")


@pytest.mark.parametrize(
    "answer,count,reason",
    [
        ("85", 1, None),
        ("86", 1, "wrong_answer"),
        ("85", 0, "invalid_tool"),
        ("85", 2, "invalid_tool"),
    ],
)
def test_historical(answer, count, reason):
    case = dict(
        task=278,
        file="env_config.py",
        source="\n" * 84 + "def env_int(): pass",
        functions=["env_int"],
    )
    suite = SourceSuite.model_validate_json(json.dumps(dict(cases=[case])))

    def send(messages, **kwargs):
        if kwargs["require_tool"]:
            call = dict(
                type="function",
                id="x",
                function=dict(name="read_source", arguments='{"file":"env_config.py"}'),
            )
            return result(tool_calls=[call] * count, finish_reason="tool_calls", content="")
        assert messages[-2]["role"] == "tool"
        return result(content=answer)

    report = run_source(
        SimpleNamespace(chat_completion_messages=send), plan(track="source_agent"), suite
    )
    assert report["complete"] == (reason is None)
    assert report["samples"][0]["failure"] == reason
    if answer == "86":
        assert report["samples"][0]["first_divergence"] == "env_int"


def test_stream(monkeypatch):
    def respond(req, **kwargs):
        body = json.loads(req.data)
        assert req.full_url.endswith("/v1/completions") and body["prompt"] == [1, 2]
        payload = [
            dict(choices=[dict(text="ok", finish_reason="length")]),
            dict(usage=dict(prompt_tokens=2, completion_tokens=1)),
        ]
        f = io.BytesIO(
            (
                "".join("data: " + json.dumps(x) + "\n\n" for x in payload) + "data: [DONE]\n\n"
            ).encode()
        )
        f.status = 200
        return f

    monkeypatch.setattr("urllib.request.urlopen", respond)
    r = OpenAIEndpointClient("http://localhost", "demo").token_completion([1, 2], 1)
    assert r.stream_done and r.reported_usage and r.content == "ok"


def test_repeatability():
    from evalith.token_trace import repeatability

    client = SimpleNamespace(token_completion=lambda ids, n: result(prompt_tokens=len(ids)))
    p, t = plan(), trace()
    a, b = [run_trace(client, p, t) for _ in range(2)]
    assert repeatability(p, t, [a, b])["divergent_requests"] == []
    with pytest.raises(ValueError, match="Duplicate run"):
        repeatability(p, t, [a, a])
    row = b["samples"][1]
    for field in ("prompt", "output", "cached"):
        original = row[field]
        row[field] = float(original)
        with pytest.raises(ValueError, match="non-negative integer"):
            repeatability(p, t, [a, b])
        row[field] = original
    b["samples"][1]["content_sha256"] = sha(b"stale")
    assert repeatability(p, t, [a, b])["divergent_requests"] == ["c"]
    b["samples"].pop()
    with pytest.raises(ValueError, match="Missing"):
        repeatability(p, t, [a, b])


@pytest.mark.parametrize(
    "args",
    [
        '{"file":"wrong.py"}',
        '{"file":"wrong.py","file":"env_config.py"}',
        '{"file":"env_config.py","extra":1}',
        "[]",
        "not json",
    ],
)
def test_tool_arguments(args):
    case = dict(task=282, file="env_config.py", source="def env_int(): pass", functions=["env_int"])
    suite = SourceSuite.model_validate_json(json.dumps(dict(cases=[case])))
    call = dict(type="function", id="x", function=dict(name="read_source", arguments=args))
    client = SimpleNamespace(
        chat_completion_messages=lambda *a, **k: result(
            tool_calls=[call], finish_reason="tool_calls"
        )
    )
    report = run_source(client, plan(track="source_agent"), suite)
    assert not report["complete"] and report["samples"][0]["failure"] == "invalid_tool"


def test_required_stream(monkeypatch):
    def respond(req, **kwargs):
        body = json.loads(req.data)
        assert body["tool_choice"] == "required" and not body["parallel_tool_calls"]
        events = []
        for part in [
            dict(
                index=0,
                id="call",
                type="function",
                function=dict(name="read_source", arguments='{"file":'),
            ),
            dict(index=0, function=dict(arguments='"file.py"}')),
        ]:
            events.append(dict(choices=[dict(delta=dict(tool_calls=[part]))]))
        events.append(
            dict(
                choices=[dict(delta={}, finish_reason="tool_calls")],
                usage=dict(prompt_tokens=123, completion_tokens=5),
            )
        )
        f = io.BytesIO(
            (
                "".join("data: " + json.dumps(x) + "\n\n" for x in events) + "data: [DONE]\n\n"
            ).encode()
        )
        f.status = 200
        return f

    monkeypatch.setattr("urllib.request.urlopen", respond)
    r = OpenAIEndpointClient("http://localhost", "demo").chat_completion_messages(
        [], max_tokens=96, tools=[dict(type="function")], require_tool=True
    )
    assert (
        r.stream_done
        and r.reported_usage
        and r.tool_calls[0]["function"]["arguments"] == '{"file":"file.py"}'
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens", "cached_tokens"])
@pytest.mark.parametrize("invalid", [1.5, True, "1", -1])
def test_invalid_usage_fails_closed(monkeypatch, stream, field, invalid):
    usage = dict(prompt_tokens=2, completion_tokens=1, prompt_tokens_details={"cached_tokens": 1})
    target = usage["prompt_tokens_details"] if field == "cached_tokens" else usage
    target[field] = invalid

    def respond(req, **kwargs):
        body = json.dumps(dict(usage=usage, choices=[dict(text="ok", finish_reason="length")]))
        if stream:
            body = f"data: {body}\n\ndata: [DONE]\n\n"
        response = io.BytesIO(body.encode())
        response.status = 200
        return response

    monkeypatch.setattr("urllib.request.urlopen", respond)
    client = OpenAIEndpointClient("http://localhost", "demo")
    result = (
        client.token_completion([1, 2], 1)
        if stream
        else client.chat_completion_messages([], max_tokens=1, stream=False)
    )
    assert not result.ok and not result.reported_usage
    assert "non-negative integer" in result.error


@pytest.mark.parametrize("first", ["85", "86"])
def test_source_agent_preserves_first_error_across_followups(first):
    lines = [""] * 126
    functions = ["env_int", "env_float", "parse_pxb_bfp_mode"]
    for number, name in zip((85, 112, 126), functions, strict=True):
        lines[number - 1] = f"def {name}(): pass"
    case = dict(task=110, file="env.py", source="\n".join(lines), functions=functions)
    suite = SourceSuite.model_validate_json(json.dumps(dict(cases=[case])))
    replies = iter([first, "112", "126"])

    def send(messages, **kwargs):
        if kwargs["require_tool"]:
            call = dict(
                type="function",
                id="read",
                function=dict(name="read_source", arguments='{"file":"env.py"}'),
            )
            return result(tool_calls=[call], finish_reason="tool_calls", content="")
        assert sum(m["role"] == "tool" for m in messages) == 1
        return result(content=next(replies))

    report = run_source(
        SimpleNamespace(chat_completion_messages=send), plan(track="source_agent"), suite
    )
    sample, = report["samples"]
    assert len(sample["timings"]) == 4
    assert [a["correct"] for a in sample["answers"]] == [first == "85", True, True]
    assert sample["failure"] == (None if first == "85" else "wrong_answer")
    assert sample["first_divergence"] == (None if first == "85" else "env_int")
    assert report["complete"] is (first == "85")
