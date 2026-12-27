"""Zero-heavy-dependency OpenAI-compatible HTTP client for streaming & non-streaming probes."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from evalith.telemetry import extract_render_fingerprint_from_prometheus

_ABORT_FINISH_REASONS: frozenset[str] = frozenset({
    "abort",
    "aborted",
    "error",
    "cancelled",
    "canceled",
    "failed",
    "timeout",
})

_ERROR_SSE_EVENT_TYPES: frozenset[str] = frozenset({
    "error",
    "response.failed",
    "response.incomplete",
})


def validate_token_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Token usage must be a non-negative integer")
    return value


def normalize_chunk_itl(
    sse_gap_ms: list[float],
    *,
    chunk_count: int,
    completion_tokens: int,
    chunk_token_counts: list[int | None] | None = None,
) -> list[float]:
    """Derive per-token ITL from inter-frame SSE gaps, accounting for multi-token chunks.

    - ``sse_gap_ms`` records the raw wall-clock gaps between consecutive non-empty SSE frames.
    - When chunks carry explicit per-chunk token counts (e.g., from streaming logprobs or
      incremental usage), each gap ``g`` covering ``k`` tokens yields ``k`` per-token intervals
      of ``g / k``.
    - Otherwise, when ``completion_tokens > chunk_count > 1``, each SSE gap is normalized by
      ``completion_tokens / chunk_count`` so multi-token chunking does not inflate token ITL.
    - For 1-token-per-chunk streams, ``itl_ms`` equals ``sse_gap_ms``.
    """
    if not sse_gap_ms:
        return []
    if (
        chunk_token_counts is not None
        and len(chunk_token_counts) == len(sse_gap_ms)
        and all(c is not None and c > 0 for c in chunk_token_counts)
    ):
        normalized: list[float] = []
        for gap, tok_cnt in zip(sse_gap_ms, chunk_token_counts, strict=True):
            assert tok_cnt is not None
            per_tok = gap / float(tok_cnt)
            normalized.extend([per_tok] * tok_cnt)
        return normalized
    if chunk_count > 1 and completion_tokens > chunk_count:
        toks_per_chunk = completion_tokens / float(chunk_count)
        return [gap / toks_per_chunk for gap in sse_gap_ms]
    return list(sse_gap_ms)


def _extract_rf_from_json(payload: object, *, model: str = "") -> str | None:
    if not isinstance(payload, dict):
        return None
    for key in ("render_fingerprint", "rf1"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for nested_key in ("metadata", "meta", "engine_info"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            found = _extract_rf_from_json(nested, model=model)
            if found is not None:
                return found
    data_list = payload.get("data")
    if isinstance(data_list, list):
        matched = [
            item
            for item in data_list
            if isinstance(item, dict) and model and item.get("id") == model
        ]
        ordered = matched + [
            item for item in data_list if isinstance(item, dict) and item not in matched
        ]
        for item in ordered:
            found = _extract_rf_from_json(item, model=model)
            if found is not None:
                return found
    return None


@dataclass(frozen=True)
class ChatCompletionResult:
    """Measured timings, token usage, and extracted text for one chat completion call.

    Latency field definitions (aligned with Nebula):
    - ``ttft_ms``: Time To First Token (ms), from request send to first non-empty SSE frame
      (or response completion for non-streaming / failed calls).
    - ``tpot_ms``: Time Per Output Token (ms), decode span divided by ``max(output_tokens - 1, 1)``
      when ``completion_tokens > 1``, else ``0.0`` (single-token responses have 0 decode steps).
    - ``itl_ms``: Normalized per-token Inter-Token Latency (ms) per decode step.
    - ``sse_gap_ms``: Raw wall-clock inter-frame gaps (ms) between consecutive non-empty SSE chunks.
    - ``e2el_ms``: End-to-End Request Latency (ms), ``wall_s * 1000.0``.
    - ``sse_gap_max_ms``: Per-request max SSE inter-frame gap (ms), or ``None`` when no gaps exist.
    """

    ok: bool
    status_code: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    itl_ms: list[float] = field(default_factory=list)
    sse_gap_ms: list[float] = field(default_factory=list)
    sse_chunk_count: int = 0
    wall_s: float = 0.0
    first_token_ts: float | None = None
    last_token_ts: float | None = None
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
    is_streaming: bool = True
    usage_only_chunks: int = 0
    missing_usage: bool = False
    stream_aborted: bool = False

    @property
    def e2el_ms(self) -> float:
        return self.wall_s * 1000.0

    @property
    def sse_gap_max_ms(self) -> float | None:
        return max(self.sse_gap_ms) if self.sse_gap_ms else None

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

    def probe_render_fingerprint(
        self,
        *,
        metrics_url: str | None = None,
        timeout_s: float = 5.0,
    ) -> str | None:
        """Probe render_fingerprint (rf1) from /health, /v1/models, or Prometheus /metrics.

        Returns ``None`` when unavailable; never fabricates a fingerprint.
        """
        for path in ("/health", "/v1/models"):
            req = urllib.request.Request(f"{self.base_url}{path}", headers=self._headers())
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if not (200 <= resp.status < 300):
                        continue
                    for header_key in (
                        "X-XEngine-Render-Fingerprint",
                        "X-Render-Fingerprint",
                        "X-Engine-Render-Fingerprint",
                    ):
                        hdr = resp.headers.get(header_key)
                        if isinstance(hdr, str) and hdr.strip():
                            return hdr.strip()
                    raw = resp.read().decode("utf-8", errors="ignore").strip()
                    if not raw:
                        continue
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    found = _extract_rf_from_json(parsed, model=self.model)
                    if found is not None:
                        return found
            except Exception:
                continue

        prom_url = metrics_url or f"{self.base_url}/metrics"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(prom_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= resp.status < 300:
                    text = resp.read().decode("utf-8", errors="ignore")
                    return extract_render_fingerprint_from_prometheus(text)
        except Exception:
            return None
        return None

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
                is_streaming=stream,
                missing_usage=True,
                stream_aborted=stream,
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
                is_streaming=stream,
                missing_usage=True,
                stream_aborted=stream,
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
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        missing_usage = not (isinstance(raw_usage, dict) and "completion_tokens" in raw_usage)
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
            is_streaming=False,
            usage_only_chunks=0,
            missing_usage=missing_usage,
            stream_aborted=False,
        )

    def _execute_streaming(
        self, req: urllib.request.Request, t0: float, *, completion: bool = False
    ) -> ChatCompletionResult:
        t_first: float | None = None
        t_prev: float | None = None
        t_last: float | None = None
        sse_gap_ms: list[float] = []
        chunk_token_counts: list[int | None] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        in_toks = 0
        out_toks = 0
        prev_usage_out = 0
        cached = 0
        chunk_count = 0
        usage_only_chunks = 0
        saw_usage_completion = False
        calls: dict[int, dict] = {}
        finish_reason = ""
        current_event_type = ""
        seen_abort_finish = False
        abort_finish_reason = ""
        seen_error_event = False
        stream_error_detail = ""
        done = reported_cache = False

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    current_event_type = ""
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    current_event_type = line[6:].strip().lower()
                    if current_event_type in _ERROR_SSE_EVENT_TYPES:
                        seen_error_event = True
                        if not stream_error_detail:
                            stream_error_detail = f"SSE event={current_event_type!r}"
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    done = True
                    break
                if current_event_type in _ERROR_SSE_EVENT_TYPES:
                    seen_error_event = True
                    if not stream_error_detail or stream_error_detail.startswith("SSE event="):
                        stream_error_detail = f"SSE event={current_event_type!r}: {payload_str[:200]}"
                try:
                    data = json.loads(payload_str)
                except json.JSONDecodeError:
                    if seen_error_event:
                        continue
                    raise
                if not isinstance(data, dict):
                    continue

                err_obj = data.get("error")
                if (
                    err_obj is not None
                    and err_obj != ""
                    and err_obj != {}
                    and err_obj != []
                    and err_obj is not False
                ):
                    seen_error_event = True
                    if isinstance(err_obj, dict):
                        err_msg = str(err_obj.get("message") or err_obj.get("type") or err_obj)
                    else:
                        err_msg = str(err_obj)
                    if not stream_error_detail:
                        stream_error_detail = f"stream error: {err_msg[:200]}"

                payload_type = str(data.get("type") or "").strip().lower()
                if payload_type in _ERROR_SSE_EVENT_TYPES:
                    seen_error_event = True
                    if not stream_error_detail:
                        stream_error_detail = f"stream event type={payload_type!r}"

                usage = data.get("usage")
                chunk_usage_delta: int | None = None
                if isinstance(usage, dict) and usage:
                    if "completion_tokens" in usage:
                        saw_usage_completion = True
                    in_toks = validate_token_count(usage.get("prompt_tokens", in_toks))
                    new_out = validate_token_count(usage.get("completion_tokens", out_toks))
                    if new_out > prev_usage_out:
                        chunk_usage_delta = new_out - prev_usage_out
                        prev_usage_out = new_out
                    out_toks = new_out
                    c_val = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    if c_val is not None:
                        reported_cache = True
                        cached = validate_token_count(c_val)
                choices = data.get("choices") or []
                for ch in choices:
                    if not isinstance(ch, dict):
                        continue
                    ch_delta = ch.get("delta") or {}
                    for reason_val in (
                        ch.get("finish_reason"),
                        ch.get("stop_reason"),
                        ch_delta.get("stop_reason") if isinstance(ch_delta, dict) else None,
                    ):
                        if isinstance(reason_val, str) and reason_val.strip():
                            if reason_val.strip().lower() in _ABORT_FINISH_REASONS:
                                seen_abort_finish = True
                                if not abort_finish_reason:
                                    abort_finish_reason = reason_val.strip()
                has_content_delta = False
                if choices:
                    choice0 = choices[0]
                    delta = choice0.get("delta") or {}
                    if completion and (len(choices) != 1 or choice0.get("index", 0) != 0):
                        raise ValueError("unexpected completion choices")
                    c_piece = (choice0.get("text") if completion else delta.get("content")) or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    finish_reason = choice0.get("finish_reason") or finish_reason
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
                        has_content_delta = True
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            sse_gap_ms.append((now - t_prev) * 1000.0)
                            lp_entries = (choice0.get("logprobs") or {}).get("content")
                            if isinstance(lp_entries, list) and len(lp_entries) > 0:
                                chunk_token_counts.append(len(lp_entries))
                            elif chunk_usage_delta is not None and chunk_usage_delta > 0:
                                chunk_token_counts.append(chunk_usage_delta)
                            else:
                                chunk_token_counts.append(None)
                        t_prev = now
                        t_last = now
                        chunk_count += 1
                        if c_piece:
                            content_parts.append(str(c_piece))
                        if r_piece:
                            reasoning_parts.append(str(r_piece))
                if isinstance(usage, dict) and usage and not has_content_delta:
                    usage_only_chunks += 1

        t_end = time.perf_counter()
        wall_s = t_end - t0
        reported_usage = out_toks > 0
        if out_toks == 0:
            out_toks = chunk_count
        ttft_ms = ((t_first or t_end) - t0) * 1000.0
        decode_s = max(0.0, t_end - (t_first or t_end))
        tpot_ms = (decode_s * 1000.0 / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
        itl_ms = normalize_chunk_itl(
            sse_gap_ms,
            chunk_count=chunk_count,
            completion_tokens=out_toks,
            chunk_token_counts=chunk_token_counts,
        )
        effective_finish_reason = abort_finish_reason if seen_abort_finish else finish_reason
        stream_aborted = (
            seen_abort_finish
            or seen_error_event
            or (not done)
            or not (200 <= status < 300)
        )
        ok = (200 <= status < 300) and not stream_aborted
        error_msg = ""
        if not ok:
            if not (200 <= status < 300):
                error_msg = f"HTTP {status}"
            elif seen_abort_finish:
                error_msg = f"stream aborted (finish_reason={abort_finish_reason!r})"
            elif seen_error_event:
                error_msg = stream_error_detail or "stream error event"
            elif not done:
                error_msg = "stream ended without [DONE]"
        return ChatCompletionResult(
            ok=ok,
            status_code=status,
            prompt_tokens=in_toks,
            cached_tokens=cached,
            completion_tokens=out_toks,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            itl_ms=itl_ms,
            sse_gap_ms=sse_gap_ms,
            sse_chunk_count=chunk_count,
            wall_s=wall_s,
            first_token_ts=t_first,
            last_token_ts=t_last,
            error=error_msg,
            tool_calls=[calls[i] for i in sorted(calls)],
            finish_reason=effective_finish_reason,
            stream_done=done,
            reported_usage=in_toks > 0 and reported_usage,
            reported_cache=reported_cache,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            is_streaming=True,
            usage_only_chunks=usage_only_chunks,
            missing_usage=not saw_usage_completion,
            stream_aborted=stream_aborted,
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
