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
