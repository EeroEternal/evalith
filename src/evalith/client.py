"""Zero-heavy-dependency OpenAI-compatible HTTP client for streaming & non-streaming probes."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


def validate_token_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Token usage must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ChatCompletionResult:
    """Measured timings, token usage, and extracted text for one chat completion call."""

    ok: bool
    status_code: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    itl_ms: list[float] = field(default_factory=list)
    wall_s: float = 0.0
    content: str = ""
    reasoning_content: str = ""
    token_logprobs: list[dict[str, float]] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    error: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = ""
    reported_usage: bool = False
    reported_cache: bool = False
    stream_done: bool = False

    @property
    def combined_text(self) -> str:
        if self.content and self.reasoning_content:
            return f"{self.content}\n{self.reasoning_content}"
        return self.content or self.reasoning_content


class OpenAIEndpointClient:
    """Lightweight stdlib client supporting `/health` and `/v1/chat/completions`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def check_health(self, *, timeout_s: float = 5.0) -> bool:
        for path in ("/health", "/v1/models"):
            req = urllib.request.Request(f"{self.base_url}{path}", headers=self._headers())
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except Exception:
                continue
        return False

    def chat_completion(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = True,
        ignore_eos: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 5,
        extra_headers: dict[str, str] | None = None,
    ) -> ChatCompletionResult:
        return self.chat_completion_messages(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
            ignore_eos=ignore_eos,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            extra_headers=extra_headers,
        )

    def chat_completion_messages(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = True,
        ignore_eos: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 5,
        tools: list[dict] | None = None,
        require_tool: bool = False,
        enable_thinking: bool | None = None,
        continue_final_message: bool = False,
        add_generation_prompt: bool | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ChatCompletionResult:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if require_tool and not tools:
            raise ValueError("a required tool needs a declaration")
        if tools is not None:
            if not stream:
                raise ValueError("Tool probes require streaming")
            payload["tools"] = tools
            payload["tool_choice"] = "required" if require_tool else "auto"
            if require_tool:
                payload["parallel_tool_calls"] = False
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if ignore_eos:
            payload["ignore_eos"] = True
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        if continue_final_message:
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = (
                False if add_generation_prompt is None else add_generation_prompt
            )
        elif add_generation_prompt is not None:
            payload["add_generation_prompt"] = add_generation_prompt
        if stream:
            payload["stream_options"] = {"include_usage": True}

        body = json.dumps(payload).encode("utf-8")
        headers = self._headers()
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers=headers,
        )
        return self._execute(req, stream)

    def token_completion(self, ids: list[int], max_tokens: int) -> ChatCompletionResult:
        payload = {
            "model": self.model,
            "prompt": ids,
            "ignore_eos": True,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/completions",
            data=json.dumps(payload).encode(),
            headers=self._headers(),
        )
        return self._execute(req, True, completion=True)

    def _execute(
        self, req: urllib.request.Request, stream: bool, *, completion: bool = False
    ) -> ChatCompletionResult:
        t0 = time.perf_counter()
        try:
            if not stream:
                return self._execute_non_streaming(req, t0)
            return self._execute_streaming(req, t0, completion=completion)
        except urllib.error.HTTPError as exc:
            wall_s = time.perf_counter() - t0
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            return ChatCompletionResult(
                ok=False,
                status_code=exc.code,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                ttft_ms=wall_s * 1000.0,
                tpot_ms=0.0,
                wall_s=wall_s,
                error=f"HTTP {exc.code}: {detail}",
            )
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            return ChatCompletionResult(
                ok=False,
                status_code=0,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                ttft_ms=wall_s * 1000.0,
                tpot_ms=0.0,
                wall_s=wall_s,
                error=str(exc),
            )

    def probe_prompt_tokens(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
    ) -> int | None:
        """Send a 1-token non-streaming probe to measure exact prompt token overhead."""
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
        )
        t0 = time.perf_counter()
        try:
            res = self._execute_non_streaming(req, t0)
        except Exception:
            return None
        return res.prompt_tokens if res.ok and res.prompt_tokens > 0 else None

    def _execute_non_streaming(
        self, req: urllib.request.Request, t0: float
    ) -> ChatCompletionResult:
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = resp.status
            data = json.loads(resp.read().decode("utf-8"))
        t_end = time.perf_counter()
        wall_s = t_end - t0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        out_toks = validate_token_count(usage.get("completion_tokens", 0))
        in_toks = validate_token_count(usage.get("prompt_tokens", 0))
        tokens, token_logprobs = _extract_choice_logprobs(choice)
        return ChatCompletionResult(
            ok=200 <= status < 300,
            status_code=status,
            prompt_tokens=in_toks,
            cached_tokens=validate_token_count(cached) if cached is not None else 0,
            reported_cache=cached is not None,
            completion_tokens=out_toks,
            ttft_ms=wall_s * 1000.0,
            tpot_ms=(wall_s * 1000.0 / max(out_toks - 1, 1)) if out_toks > 1 else 0.0,
            wall_s=wall_s,
            content=str(msg.get("content") or ""),
            reasoning_content=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            token_logprobs=token_logprobs,
            tokens=tokens,
            reported_usage=in_toks > 0 and out_toks > 0,
            finish_reason=choice.get("finish_reason") or "",
            tool_calls=msg.get("tool_calls") or [],
        )

    def _execute_streaming(
        self, req: urllib.request.Request, t0: float, *, completion: bool = False
    ) -> ChatCompletionResult:
        t_first: float | None = None
        t_prev: float | None = None
        itl_ms: list[float] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        in_toks = 0
        out_toks = 0
        cached = 0
        chunk_count = 0
        calls: dict[int, dict] = {}
        finish_reason = ""
        done = reported_cache = False

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    done = True
                    break
                data = json.loads(payload_str)
                choices = data.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if completion and (len(choices) != 1 or choices[0].get("index", 0) != 0):
                        raise ValueError("unexpected completion choices")
                    c_piece = (choices[0].get("text") if completion else delta.get("content")) or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    finish_reason = choices[0].get("finish_reason") or finish_reason
                    fragments = delta.get("tool_calls") or []
                    for part in fragments:
                        index = part.get("index", 0)
                        call = calls.setdefault(index, {
                            "id": "", "type": "", "function": {"name": "", "arguments": ""}
                        })
                        for key in ("id", "type"):
                            if part.get(key):
                                call[key] = part[key]
                        for key in ("name", "arguments"):
                            call["function"][key] += (part.get("function") or {}).get(key) or ""
                    if c_piece or (not completion and (r_piece or fragments)):
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            itl_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
                        chunk_count += 1
                        if c_piece:
                            content_parts.append(str(c_piece))
                        if r_piece:
                            reasoning_parts.append(str(r_piece))
                usage = data.get("usage")
                if usage:
                    in_toks = validate_token_count(usage.get("prompt_tokens", in_toks))
                    out_toks = validate_token_count(usage.get("completion_tokens", out_toks))
                    c_val = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    if c_val is not None:
                        reported_cache = True
                        cached = validate_token_count(c_val)

        t_end = time.perf_counter()
        wall_s = t_end - t0
        reported_usage = out_toks > 0
        if out_toks == 0:
            out_toks = chunk_count
        ttft_ms = ((t_first or t_end) - t0) * 1000.0
        decode_s = max(0.0, t_end - (t_first or t_end))
        tpot_ms = (decode_s * 1000.0 / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
        return ChatCompletionResult(
            ok=200 <= status < 300,
            status_code=status,
            prompt_tokens=in_toks,
            cached_tokens=cached,
            completion_tokens=out_toks,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            itl_ms=itl_ms,
            wall_s=wall_s,
            tool_calls=[calls[i] for i in sorted(calls)],
            finish_reason=finish_reason,
            stream_done=done,
            reported_usage=in_toks > 0 and reported_usage,
            reported_cache=reported_cache,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
        )


def _extract_choice_logprobs(choice: dict) -> tuple[list[str], list[dict[str, float]]]:
    """Extract per-token chosen text and top-K logprob dicts from an OpenAI choice object."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return [], []
    entries = lp_obj.get("content")
    if not isinstance(entries, list):
        return [], []
    tokens: list[str] = []
    top_maps: list[dict[str, float]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        tok = str(item.get("token") or "")
        tokens.append(tok)
        m: dict[str, float] = {}
        if item.get("logprob") is not None:
            m[tok] = float(item["logprob"])
        for alt in item.get("top_logprobs") or []:
            if (
                isinstance(alt, dict)
                and alt.get("token") is not None
                and alt.get("logprob") is not None
            ):
                m[str(alt["token"])] = float(alt["logprob"])
        top_maps.append(m)
    return tokens, top_maps
