import io
import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from evalith import long_agent
from evalith.cli import app
from evalith.client import ChatCompletionResult, OpenAIEndpointClient
from evalith.long_agent import LongAgentPlan, run_long_agent
from evalith.schema import GateSuiteResult


class FixtureClient:
    model = "fixture"

    def __init__(self, fault=""):
        self.fault = fault

    def chat_completion(self, *args, **kwargs):
        return SimpleNamespace(ok=True, prompt_tokens=1024)

    def chat_completion_messages(self, messages, *, tools, max_tokens, enable_thinking=None):
        assert tools[0]["function"]["name"] == "lookup_issue"
        self.last_enable_thinking = enable_thinking
        prompt = messages[0]["content"]
        root = re.search(r"ACTIVE ISSUE = (\d+)", prompt)[1]
        n = len(messages) // 2
        previous = json.loads(messages[-1]["content"]) if n else {}
        if n:
            assert messages[-1]["role"] == "tool"
            assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]
            assert messages[-2]["content"] is None
        size = 8192 if len(prompt.split()) > 6000 else 4096
        out = ChatCompletionResult(
            ok=True,
            status_code=200,
            prompt_tokens=size + n * 300,
            cached_tokens=size if n else 0,
            completion_tokens=8,
            ttft_ms=10 if n else 100,
            tpot_ms=5,
            wall_s=0.14,
            stream_done=True,
            reported_cache=True,
            reported_usage=True,
        )
        if self.fault == "cache":
            out = replace(out, cached_tokens=0)
        if "resolution" in previous:
            if self.fault == "truncated_final":
                return replace(out, finish_reason="length", content="", reasoning_content="think")
            return replace(
                out,
                finish_reason="stop",
                content=("bad" if self.fault == "final" else f"{root}:{previous['resolution']}"),
            )
        call = {
            "id": f"call-{n}",
            "type": "function",
            "function": {
                "name": "lookup_issue",
                "arguments": json.dumps({"issue_id": previous.get("next_id", root)}),
            },
        }
        if self.fault == "lookup":
            call["function"]["arguments"] = '{"issue_id":"000001"}'
        if self.fault == "length":
            out = replace(out, prompt_tokens=100)
        if self.fault == "usage":
            out = replace(out, reported_usage=False)
        if self.fault == "truncated":
            out = replace(out, stream_done=False)
        if self.fault == "truncated_tool":
            return replace(out, tool_calls=[], finish_reason="length", reasoning_content="thinking")
        return replace(out, tool_calls=[call], finish_reason="tool_calls")


@pytest.fixture
def gates(monkeypatch):
    monkeypatch.setattr(long_agent, "run_gate_suite", lambda *a, **kw: GateSuiteResult(passed=True))


def test_agent_task(gates):
    plan = LongAgentPlan(contexts=(4096, 8192), concurrency=2, hops=2)
    report = run_long_agent(FixtureClient(), plan)
    assert report["passed"]
    assert len(report["tiers"]) == 2
    for tier in report["tiers"]:
        assert [s["depth_pct"] for s in tier["sessions"]] == [10, 50, 90]
        stats = tier["summary"]
        assert stats["first_ttft_ms"]["p50"] == 100
        assert stats["followup_ttft_ms"]["p95"] == 10
        assert stats["tpot_ms"] == {"p50": 5, "p95": 5, "p99": 5}
        assert stats["total_completion_tokens"] == 72
        assert stats["output_tps"] > 0
        assert stats["cache_miss_turns"] == 0
        assert stats["tool_calls"] == 6
        assert stats["followup_uncached_tokens"] == 2700
        assert stats["followup_cache_ratio"] == pytest.approx(
            tier["context"] / (tier["context"] + 450)
        )


@pytest.mark.parametrize("fault", ["lookup", "final", "cache", "usage", "length", "truncated"])
def test_fail_stop(gates, fault):
    report = run_long_agent(FixtureClient(fault), LongAgentPlan(contexts=(4096, 8192)))
    assert not report["passed"]
    assert len(report["tiers"]) == 1
    assert "summary" not in report["tiers"][0]
    assert report["tiers"][0]["sessions"][0]["error"]
    assert not report["tiers"][0]["sessions"][1]["turns"]


def test_failed_gate_stops_before_calibration(monkeypatch):
    def reject(client, *, fail_fast):
        assert fail_fast
        return GateSuiteResult(passed=False, failed_case_ids=["apc"])

    monkeypatch.setattr(long_agent, "run_gate_suite", reject)
    report = run_long_agent(SimpleNamespace(model="test"), LongAgentPlan())
    assert report["failed_gates"] == ["apc"]
    assert not report["passed"] and not report["tiers"]


def test_stream_tool_delta(monkeypatch):
    parts = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c",
                                "type": "function",
                                "function": {"name": "lookup_issue", "arguments": '{"issue_id":'},
                            }
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"123456"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {
            "usage": {
                "prompt_tokens": 4096,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        },
    ]

    def open_response(req, timeout):
        assert json.loads(req.data)["tool_choice"] == "auto"
        raw = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
        response = io.BytesIO(raw.encode())
        response.status = 200
        return response

    monkeypatch.setattr("urllib.request.urlopen", open_response)
    result = OpenAIEndpointClient("http://fixture.invalid", "test").chat_completion_messages(
        [{"role": "user", "content": "test"}], tools=[long_agent.LOOKUP], max_tokens=128
    )
    assert result.finish_reason == "tool_calls"
    assert result.reported_cache and result.reported_usage and result.stream_done
    assert result.tool_calls[0]["function"]["arguments"] == '{"issue_id":"123456"}'


def test_cli_report_is_append_only_and_private(gates, tmp_path, monkeypatch):
    monkeypatch.setattr("evalith.cli.OpenAIEndpointClient", lambda *a, **kw: FixtureClient())
    target = tmp_path / "report.json"
    args = [
        "long-agent",
        "--model",
        "fake",
        "--endpoint",
        "http://fixture.invalid",
        "--api-key",
        "sensitive",
        "--contexts",
        "4096",
        "--output",
        str(target),
    ]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    original = target.read_text()
    assert json.loads(original)["passed"]
    for private in ("sensitive", "fixture.invalid", "ACTIVE ISSUE", "issue_id"):
        assert private not in original
    assert runner.invoke(app, args).exit_code != 0
    assert original == target.read_text()


def test_bad_plan():
    with pytest.raises(ValueError):
        LongAgentPlan(sessions=2, concurrency=3)
    with pytest.raises(ValueError):
        LongAgentPlan(contexts=(8192, 8192))


def test_cli_end_to_end_stream_with_gates(monkeypatch, tmp_path):
    seen = []

    def respond(req, timeout):
        request = json.loads(req.data)
        messages = request["messages"]
        prompt = messages[0]["content"]
        usage = {
            "prompt_tokens": 1024,
            "completion_tokens": 9,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        if not request["stream"]:
            if request["max_tokens"] != 1:
                usage.update(prompt_tokens=33000, prompt_tokens_details={"cached_tokens": 20000})
            response = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": next(
                                    (
                                        code
                                        for code in ("739184", "842917", "519283")
                                        if code in prompt
                                    ),
                                    "Paris" if "France" in prompt else "1591",
                                )
                            }
                        }
                    ],
                    "usage": usage,
                }
            )
        else:
            seen.append(len(messages))
            result = FixtureClient().chat_completion_messages(
                messages, tools=request["tools"], max_tokens=request["max_tokens"]
            )
            usage.update(
                prompt_tokens=result.prompt_tokens,
                prompt_tokens_details={"cached_tokens": result.cached_tokens},
            )
            delta = {"content": result.content, "tool_calls": result.tool_calls}
            frames = [
                {"choices": [{"delta": delta, "finish_reason": result.finish_reason}]},
                {"usage": usage},
            ]
            response = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
        stream = io.BytesIO(response.encode())
        stream.status = 200
        return stream

    monkeypatch.setattr("urllib.request.urlopen", respond)
    target = tmp_path / "run.json"
    result = CliRunner().invoke(
        app,
        [
            "long-agent",
            "--endpoint",
            "http://fixture.invalid",
            "--model",
            "fixture",
            "--contexts",
            "4096",
            "--sessions",
            "1",
            "--output",
            str(target),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(target.read_text())
    assert report["passed"] and len(report["gates"]) == 7
    assert seen == [1, 3, 5, 7]
    assert "739184" not in target.read_text()


def test_thinking_truncation_distinguished_from_logic_error(gates):
    for fault in ("truncated_tool", "truncated_final"):
        report = run_long_agent(
            FixtureClient(fault),
            LongAgentPlan(contexts=(4096,), sessions=1, concurrency=1, hops=1),
        )
        assert not report["passed"]
        assert report["tiers"][0]["sessions"][0]["error"] == "truncated_max_tokens"
        assert report["tiers"][0]["sessions"][0]["turns"][-1]["reasoning_chars"] > 0


def test_apc_mode_diagnostic_and_off(monkeypatch):
    # Diagnostic mode runs all gates but records warm cache misses instead of fail-stopping.
    monkeypatch.setattr(long_agent, "run_gate_suite", lambda *a, **kw: GateSuiteResult(passed=True))
    report = run_long_agent(
        FixtureClient("cache"),
        LongAgentPlan(contexts=(4096,), sessions=2, concurrency=1, hops=2, apc_mode="diagnostic"),
    )
    assert report["passed"]
    stats = report["tiers"][0]["summary"]
    assert stats["cache_miss_turns"] == 4
    assert stats["followup_cache_ratio"] == 0.0

    # Off mode filters out APC-requiring gates (only keeps min_cached_tokens == 0 gates).
    seen_specs = []

    def capture_gates(client, specs=None, *, fail_fast=False):
        seen_specs.extend(specs or [])
        return GateSuiteResult(passed=True)

    monkeypatch.setattr(long_agent, "run_gate_suite", capture_gates)
    off_report = run_long_agent(
        FixtureClient("cache"),
        LongAgentPlan(contexts=(4096,), sessions=1, concurrency=1, hops=1, apc_mode="off"),
    )
    assert off_report["passed"]
    assert seen_specs and all(s.min_cached_tokens == 0 for s in seen_specs)


def test_tool_template_overhead_calibration_and_shared_prefix(gates):
    prompts_seen: list[str] = []

    class CalibClient(FixtureClient):
        def probe_prompt_tokens(self, messages, *, tools=None, enable_thinking=None):
            assert tools and tools[0]["function"]["name"] == "lookup_issue"
            assert enable_thinking is False
            # Simulate 32 filler tokens + 400 tool/template overhead tokens.
            return 432

        def chat_completion_messages(self, messages, *, tools, max_tokens, enable_thinking=None):
            if len(messages) == 1:
                prompts_seen.append(messages[0]["content"])
            return super().chat_completion_messages(
                messages, tools=tools, max_tokens=max_tokens, enable_thinking=enable_thinking
            )

    client = CalibClient()
    plan = LongAgentPlan(
        contexts=(4096,),
        sessions=2,
        concurrency=1,
        hops=1,
        enable_thinking=False,
        shared_prefix=True,
    )
    report = run_long_agent(client, plan)
    assert report["passed"]
    assert report["calibrated_template_overhead_tokens"] == 400
    assert client.last_enable_thinking is False
    # Shared prefix mode must keep identical long archive prefix while isolating per-session IDs.
    assert len(prompts_seen) == 2
    p0_head, p0_tail = prompts_seen[0].split("Session ", 1)
    p1_head, p1_tail = prompts_seen[1].split("Session ", 1)
    assert p0_head == p1_head
    assert p0_tail != p1_tail
    # Overhead=400 vs default=160 shrinks filler words noticeably below 3900.
    assert len(p0_head.split()) < 3800


def test_sse_tolerates_compact_data_prefix_and_enable_thinking_kwarg(monkeypatch):
    captured_payloads = []
    frames = [
        {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
        {
            "usage": {
                "prompt_tokens": 64,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        },
    ]

    def open_response(req, timeout):
        captured_payloads.append(json.loads(req.data))
        # No space after "data:"
        raw = "".join(f"data:{json.dumps(f)}\n\n" for f in frames) + "data:[DONE]\n\n"
        response = io.BytesIO(raw.encode())
        response.status = 200
        return response

    monkeypatch.setattr("urllib.request.urlopen", open_response)
    res = OpenAIEndpointClient("http://fixture.invalid", "test").chat_completion_messages(
        [{"role": "user", "content": "hi"}],
        tools=[long_agent.LOOKUP],
        max_tokens=32,
        enable_thinking=False,
    )
    assert res.ok and res.stream_done and res.content == "ok"
    assert captured_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
