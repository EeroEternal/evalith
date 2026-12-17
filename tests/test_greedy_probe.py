from dataclasses import replace
from unittest.mock import Mock

import pytest

from evalith.client import ChatCompletionResult
from evalith.greedy_probe import repeat_probe, tool_roundtrip

OK = ChatCompletionResult(
    ok=True,
    status_code=200,
    reported_usage=True,
    stream_done=True,
    prompt_tokens=5,
    cached_tokens=0,
    completion_tokens=2,
    ttft_ms=15,
    tpot_ms=5,
    wall_s=0.02,
    finish_reason="stop",
    content="22 degrees",
)


def test_greedy_repeat_requires_complete_matching_streams() -> None:
    client = Mock()
    client.chat_completion_messages.return_value = OK
    assert repeat_probe(client, "test")["passed"]
    for change in (
        {"stream_done": False},
        {"content": "different"},
        {"content": ""},
        {"reported_usage": False},
        {"completion_tokens": 3},
    ):
        client.chat_completion_messages.side_effect = [OK, replace(OK, **change)]
        assert not repeat_probe(client, "test", repeats=2)["passed"]
    for bad in (replace(OK, finish_reason="tool_calls"), replace(OK, completion_tokens=129)):
        client.chat_completion_messages.side_effect = [bad, bad]
        assert not repeat_probe(client, "test", repeats=2)["passed"]
    with pytest.raises(ValueError):
        repeat_probe(client, "test", repeats=1)


def test_tool_call_roundtrip() -> None:
    client = Mock()
    call = {
        "id": "unique",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Hangzhou","unit":"celsius"}'},
    }
    first = replace(OK, finish_reason="tool_calls", content="", tool_calls=[call])
    for response in (OK, replace(first, tool_calls=[]), replace(first, content="DSML")):
        client.chat_completion_messages.side_effect = [response]
        assert not tool_roundtrip(client)["passed"]
    client.chat_completion_messages.side_effect = [first, OK]
    assert tool_roundtrip(client)["passed"]
    assert client.chat_completion_messages.call_args.args[0][-1]["tool_call_id"] == "unique"


def test_concurrent_probe_compares_each_prompt_across_batches() -> None:
    from threading import Barrier

    barrier = Barrier(2, timeout=5)
    replies = iter(["first", "second"])

    def reply(messages, **kwargs):
        barrier.wait()
        if messages[0]["content"] == "other":
            return replace(OK, content=next(replies))
        return OK

    client = Mock()
    client.chat_completion_messages.side_effect = reply
    result = repeat_probe(client, "main", repeats=2, companions=("other",))
    assert not result["passed"] and result["failed_prompt_indices"] == [1]
    assert [r["prompt_index"] for r in result["samples"]] == [0, 1, 0, 1]
    assert "second" not in str(result)


def test_same_prompt_in_different_slots_must_agree() -> None:
    client = Mock()
    client.chat_completion_messages.side_effect = [OK, replace(OK, content="other")] * 2
    result = repeat_probe(client, "same", repeats=2, companions=("same",))
    assert not result["passed"]
    assert result["failed_prompt_indices"] == [0, 1]


def test_serial_comparison_locates_first_divergence_without_text() -> None:
    from evalith.greedy_probe import batch_divergence

    a = replace(
        OK,
        tokens=["private", "foo"],
        token_logprobs=[{"private": -0.3}, {"foo": -0.69, "bar": -0.69}],
    )
    b = replace(
        a,
        tokens=["private", "bar"],
        token_logprobs=[{"private": -0.3}, {"foo": -0.75, "bar": -0.5}],
    )
    client = Mock()
    for other, reason in [
        (b, "token_mismatch"),
        (replace(a, reported_usage=False), "incomplete_trace"),
        (replace(a, finish_reason=""), "incomplete_trace"),
        (replace(a, finish_reason="content_filter"), "incomplete_trace"),
        (replace(a, finish_reason="length"), "finish_reason_mismatch"),
        (replace(a, tool_calls=[{}]), "incomplete_trace"),
        (replace(a, tokens=[]), "incomplete_trace"),
        (replace(a, content="different"), "text_mismatch"),
        (replace(a, token_logprobs=[{}, {}]), "incomplete_trace"),
        (replace(a, token_logprobs=[{"private": float("nan")}, {}]), "incomplete_trace"),
    ]:
        client.chat_completion_messages.side_effect = [a, other, other]
        result = batch_divergence(client, "secret", companions=("secret",), repeats=1)
        assert not result["passed"]
        assert len(result["failures"]) == 2
        assert result["failures"][0]["reason"] == reason
        if reason == "token_mismatch":
            assert result["failures"][0]["first_token_index"] == 1
            assert result["failures"][0]["serial_logprob_gap"] == 0
            assert result["failures"][0]["concurrent_logprob_gap"] == 0.25
        assert all(x not in str(result) for x in ["private", "foo", "bar", "secret"])
    client.chat_completion_messages.side_effect = [a] * 3
    assert batch_divergence(client, "secret", companions=("secret",), repeats=1)["passed"]


def test_serial_probe_rejects_missing_companions_before_request() -> None:
    from typer.testing import CliRunner

    from evalith.cli import app

    result = CliRunner().invoke(
        app, ["greedy-probe", "unused", "model", "text", "--compare-serial"]
    )
    assert result.exit_code == 2
    assert "companion" in result.output


def test_non_streaming_probe_preserves_completion_metadata(monkeypatch) -> None:
    import io
    import json

    from evalith.client import OpenAIEndpointClient

    def respond(request, **kwargs):
        data = {
            "choices": [{
                "message": {"content": "x", "tool_calls": [{"id": "call"}]},
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1},
        }
        response = io.BytesIO(json.dumps(data).encode())
        response.status = 200
        return response

    monkeypatch.setattr("urllib.request.urlopen", respond)
    client = OpenAIEndpointClient("https://example.invalid", "model")
    result = client.chat_completion_messages(
        [{"role": "user", "content": "test"}], stream=False, max_tokens=8
    )
    assert result.reported_usage
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [{"id": "call"}]
