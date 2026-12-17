"""Supplemental streaming diagnostics for greedy drift and tool round trips."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from evalith.client import ChatCompletionResult, OpenAIEndpointClient


def _complete(reply: ChatCompletionResult) -> bool:
    return (
        reply.ok
        and reply.stream_done
        and reply.reported_usage
        and reply.completion_tokens > 0
        and reply.finish_reason in {"length", "stop", "tool_calls"}
    )


def repeat_probe(
    client: OpenAIEndpointClient,
    prompt: str,
    *,
    repeats: int = 3,
    max_tokens: int = 128,
    companions: tuple[str, ...] = (),
) -> dict:
    prompts = (prompt, *companions)
    if repeats < 2 or max_tokens < 1 or any(not text.strip() for text in prompts):
        raise ValueError("Need a prompt, positive token budget and at least two repetitions")

    def sample(text: str) -> dict:
        reply = client.chat_completion_messages(
            [{"role": "user", "content": text}],
            temperature=0.0,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
        payload = json.dumps(
            [reply.content, reply.reasoning_content, reply.completion_tokens, reply.finish_reason]
        ).encode()
        return {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "complete": _complete(reply)
            and bool(reply.content.strip())
            and not reply.tool_calls,
            "output_tokens": reply.completion_tokens,
            "cached_tokens": reply.cached_tokens if reply.reported_cache else None,
            "finish_reason": reply.finish_reason,
            "status_code": reply.status_code,
            "ttft_ms": reply.ttft_ms,
            "tpot_ms": reply.tpot_ms,
            "output_tok_s": reply.completion_tokens / reply.wall_s
            if reply.wall_s > 0
            else None,
        }

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        batches = [list(pool.map(sample, prompts)) for _ in range(repeats)]
    failed = [
        i
        for i, rows in enumerate(zip(*batches, strict=True))
        if not all(row["complete"] for row in rows) or len({row["sha256"] for row in rows}) != 1
    ]
    return {
        "passed": not failed,
        "concurrency": len(prompts),
        "failed_prompt_indices": failed,
        "samples": [
            dict(row, prompt_index=i, repeat_index=r)
            for r, batch in enumerate(batches)
            for i, row in enumerate(batch)
        ],
    }


def tool_roundtrip(client: OpenAIEndpointClient) -> dict:
    messages = [{"role": "user", "content": "Call get_weather for Hangzhou in celsius."}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    first = client.chat_completion_messages(messages, tools=tools, max_tokens=256)
    if not (
        _complete(first)
        and first.finish_reason == "tool_calls"
        and len(first.tool_calls) == 1
        and "DSML" not in first.content
    ):
        return {
            "passed": False,
            "phase": "tool_call",
            "finish_reason": first.finish_reason,
            "call_count": len(first.tool_calls),
            "status_code": first.status_code,
        }
    call = first.tool_calls[0]
    fn = call.get("function") or {}
    try:
        args = json.loads(fn.get("arguments", ""))
    except (ValueError, TypeError):
        args = None
    if (
        not call.get("id")
        or call.get("type") != "function"
        or fn.get("name") != "get_weather"
        or not isinstance(args, dict)
        or args.get("city") != "Hangzhou"
        or args.get("unit") != "celsius"
    ):
        return {"passed": False, "phase": "arguments"}
    followup = [
        *messages,
        {"role": "assistant", "content": first.content, "tool_calls": first.tool_calls},
        {"role": "tool", "tool_call_id": call["id"], "content": '{"temperature_c":22}'},
    ]
    second = client.chat_completion_messages(followup, tools=tools, max_tokens=256)
    return {
        "passed": _complete(second)
        and second.finish_reason == "stop"
        and not second.tool_calls
        and "22" in second.content
        and "DSML" not in second.content,
        "phase": "tool_result",
        "finish_reason": second.finish_reason,
    }
