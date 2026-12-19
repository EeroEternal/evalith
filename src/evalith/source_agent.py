"""Source-location checks on judge-owned Python fixtures."""

from __future__ import annotations

import ast
import hashlib
import json
import time
from typing import Annotated, Self

from pydantic import Field, NonNegativeInt, model_validator

from evalith.client import OpenAIEndpointClient
from evalith.infra import Frozen, InfraContract, Label


def _unique_arguments(items: list[tuple[str, object]]) -> dict:
    args = dict(items)
    if len(args) != len(items):
        raise ValueError("duplicate tool argument")
    return args


def definitions(source: str) -> dict[str, int]:
    lines = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in lines:
                raise ValueError("ambiguous top-level function")
            lines[node.name] = node.lineno
    return lines


class SourceCase(Frozen):
    task: NonNegativeInt
    file: Annotated[str, Field(pattern=r"^[A-Za-z0-9_]+\.py$")]
    source: str
    functions: tuple[Label, ...] = Field(min_length=1)


class SourceSuite(Frozen):
    cases: tuple[SourceCase, ...] = Field(min_length=1)
    max_tokens: int = Field(default=96, ge=1, le=4096)

    @model_validator(mode="after")
    def validate_cases(self) -> Self:
        files = {}
        if len({c.task for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate task")
        for c in self.cases:
            if files.setdefault(c.file, c.source) != c.source:
                raise ValueError("conflicting source versions")
            if len(set(c.functions)) != len(c.functions):
                raise ValueError("duplicate function")
            if not set(c.functions) <= definitions(c.source).keys():
                raise ValueError("unknown top-level function")
        return self


def run_source(client: OpenAIEndpointClient, plan: InfraContract, suite: SourceSuite) -> dict:
    if plan.track != "source_agent":
        raise ValueError("wrong track")
    tool = {
        "type": "function",
        "function": {
            "name": "read_source",
            "description": "Read a Python source file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "enum": list(dict.fromkeys(c.file for c in suite.cases)),
                    }
                },
                "required": ["file"],
            },
        },
    }
    if (
        sum(1 + len(c.functions) for c in suite.cases) * suite.max_tokens
        > plan.budget.generated_tokens
    ):
        raise ValueError("suite exceeds generation budget")
    consumed = 0
    rows = []
    start = time.monotonic()
    for case in suite.cases:
        expected = definitions(case.source)
        messages = [
            {
                "role": "user",
                "content": f"Task {case.task}. Use read_source to open "
                f"{case.file} once. I will ask about Python definitions.",
            }
        ]
        answers = []
        timings = []

        reason = None
        for i in range(1 + len(case.functions)):
            if consumed >= plan.budget.input_tokens:
                reason = "input_budget"
                break
            if time.monotonic() - start >= plan.budget.wall_seconds:
                reason = "timeout"
                break
            if i:
                fn = case.functions[i - 1]
                messages.append(
                    {
                        "role": "user",
                        "content": "Using the file already returned, give "
                        f"only the line number of the def statement for {fn}. Only an integer.",
                    }
                )
            o = client.chat_completion_messages(
                messages,
                max_tokens=suite.max_tokens,
                tools=[tool],
                require_tool=not i,
                enable_thinking=False,
            )
            consumed += o.prompt_tokens
            timings.append(
                dict(
                    status=o.status_code,
                    prompt=o.prompt_tokens,
                    cached=o.cached_tokens if o.reported_cache else None,
                    output=o.completion_tokens,
                    wall_s=o.wall_s,
                    first_event_ms=o.ttft_ms,
                )
            )
            if (
                not o.ok
                or not o.stream_done
                or not o.reported_usage
                or o.prompt_tokens <= 0
                or consumed > plan.budget.input_tokens
                or o.prompt_tokens + o.completion_tokens > plan.context_limit
                or not 0 < o.completion_tokens <= suite.max_tokens
                or not 0 <= o.cached_tokens <= o.prompt_tokens
            ):
                if o.status_code == 429:
                    reason = "rate_limited"
                elif not o.ok:
                    reason = "http_failure"
                elif consumed > plan.budget.input_tokens:
                    reason = "input_budget"
                else:
                    reason = "invalid_response"
                break
            if not i:
                call = o.tool_calls[0] if len(o.tool_calls) == 1 else {}
                f = call.get("function", {})
                try:
                    args = json.loads(f.get("arguments", ""), object_pairs_hook=_unique_arguments)
                except (TypeError, ValueError):
                    args = None
                if (
                    o.finish_reason != "tool_calls"
                    or call.get("type") != "function"
                    or not isinstance(call.get("id"), str)
                    or not call.get("id")
                    or f.get("name") != "read_source"
                    or args != {"file": case.file}
                ):
                    reason = "invalid_tool"
                    break
                messages.extend(
                    [
                        {"role": "assistant", "tool_calls": [call], "content": o.content},
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": "\n".join(
                                f"{j}: {line}" for j, line in enumerate(case.source.splitlines(), 1)
                            ),
                        },
                    ]
                )
            else:
                answer = o.content.strip()
                valid = (
                    not o.tool_calls and o.finish_reason == "stop" and answer == str(expected[fn])
                )
                answers.append(
                    dict(
                        function=fn,
                        expected=expected[fn],
                        correct=valid,
                        observed=answer
                        if answer.isascii() and answer.isdigit() and len(answer) < 10
                        else None,
                        raw_sha256=hashlib.sha256(o.content.encode()).hexdigest(),
                    )
                )
                if not valid:
                    reason = reason or "wrong_answer"
                if o.tool_calls or o.finish_reason != "stop":
                    break
                messages.append({"role": "assistant", "content": answer})
        rows.append(
            dict(
                task=case.task,
                answers=answers,
                timings=timings,
                failure=reason,
                first_divergence=next((a["function"] for a in answers if not a["correct"]), None),
            )
        )
    wall = time.monotonic() - start
    return dict(
        contract=plan.fingerprint(),
        samples=rows,
        elapsed_s=wall,
        complete=all(not r["failure"] for r in rows) and wall <= plan.budget.wall_seconds,
    )
