"""Interactions API client wrapper supporting Flex and Standard inference with retries."""

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from fa_tts_dataset.config import AppSettings, ExecutionMode, ThinkingLevel, estimate_cost_usd
from fa_tts_dataset.prompts.seeds import BatchPromptSpec
from fa_tts_dataset.prompts.system_prompt import SYSTEM_PROMPT
from fa_tts_dataset.schemas import GeneratedBatch, GeneratedUtterance

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_SECRET_SCRUB_RE = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|Bearer\s+\S+|key=[^\s&]+)")
logger = logging.getLogger("fa_tts_dataset.gemini")


def _extract_safe_api_error_reason(exc: Exception) -> str:
    """Extract sanitized structured error status/message from API responses."""
    payload: Any = getattr(exc, "body", None)
    resp = getattr(exc, "response", None)
    if payload is None and resp is not None:
        json_fn = getattr(resp, "json", None)
        if callable(json_fn):
            try:
                payload = json_fn()
            except Exception:
                payload = None
        if payload is None:
            raw_text = getattr(resp, "text", None)
            if isinstance(raw_text, str) and raw_text.strip():
                cleaned = " ".join(raw_text.split())
                return _SECRET_SCRUB_RE.sub("[REDACTED]", cleaned)[:200]
    if isinstance(payload, str) and payload.strip():
        return _SECRET_SCRUB_RE.sub("[REDACTED]", " ".join(payload.split()))[:200]
    if not isinstance(payload, dict):
        return ""
    err = payload.get("error") if isinstance(payload.get("error"), dict) else payload
    if not isinstance(err, dict):
        return ""
    err_status = str(err.get("status") or err.get("code") or err.get("type") or "").strip()
    err_msg = str(err.get("message") or err.get("detail") or "").strip()
    parts = [p for p in (err_status, err_msg) if p]
    if not parts:
        return ""
    return _SECRET_SCRUB_RE.sub("[REDACTED]", ": ".join(parts))[:200]


class TransientBatchError(RuntimeError):
    """Raised when an API call or JSON decode fails and should be retried."""


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    """Parsed batch response plus token accounting."""

    items: list[GeneratedUtterance]
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    latency_ms: float
    cost_usd: float | None


def _resolve_proxy_http_options(timeout_seconds: float) -> dict[str, Any]:
    """Build HttpOptions that safely handle desktop `socks://` proxy env vars.

    httpx2 raises ValueError on `ALL_PROXY=socks://...` (only accepting http/https/socks5/socks5h).
    When a `socks://` env var is present, explicitly configure the user's HTTPS proxy or
    rewrite `socks://` -> `socks5://` while preserving proxy routing.
    """
    opts: dict[str, Any] = {"timeout": int(timeout_seconds * 1000)}
    all_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy") or ""  # noqa: SIM112
    if all_proxy.startswith("socks://"):
        explicit_proxy = (
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")  # noqa: SIM112
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")  # noqa: SIM112
            or ("socks5://" + all_proxy.removeprefix("socks://"))
        )
        opts["client_args"] = {"trust_env": False, "proxy": explicit_proxy}
        opts["async_client_args"] = {"trust_env": False, "proxy": explicit_proxy}
    return opts


def build_genai_client(
    api_key: str | None = None,
    *,
    timeout_seconds: float = 600.0,
) -> genai.Client:
    """Create a configured google-genai Client."""
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key:
        raise ValueError(
            "Missing GEMINI_API_KEY. Set it in your environment or .env file."
        )
    return genai.Client(
        api_key=resolved_key,
        http_options=_resolve_proxy_http_options(timeout_seconds),
    )


def read_relay_token(token_file: Path) -> str:
    """Read and validate the local proxy relay token."""
    token = token_file.read_text(encoding="utf-8").strip()
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError("Invalid local relay token file.")
    return token


def build_interactions_client(settings: AppSettings) -> genai.Client:
    """Use the local authenticated relay when configured, or call Gemini directly."""
    if not settings.proxy_url:
        return build_genai_client(settings.gemini_api_key, timeout_seconds=settings.timeout_seconds)
    token = read_relay_token(settings.proxy_token_file)

    # Use only the private relay token and keep Docker traffic off system proxies.
    return genai.Client(
        vertexai=False,
        api_key=token,
        http_options={
            "base_url": settings.proxy_url.rstrip("/"),
            "api_version": "v1",
            "timeout": int(settings.timeout_seconds * 1000),
            "client_args": {"trust_env": False, "follow_redirects": False},
            "async_client_args": {"trust_env": False, "follow_redirects": False},
            "retry_options": {"attempts": 1},
        },
    )


def build_live_client(settings: AppSettings) -> genai.Client:
    """Build a v1beta genai.Client configured for Live WebSocket connections."""
    if not settings.proxy_url:
        resolved_key = (
            settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise ValueError("Missing GEMINI_API_KEY. Set it in your environment or .env file.")
        http_opts = _resolve_proxy_http_options(settings.timeout_seconds)
        http_opts["api_version"] = "v1beta"
        return genai.Client(api_key=resolved_key, http_options=http_opts)

    token = read_relay_token(settings.proxy_token_file)
    base_url = settings.proxy_url.rstrip("/")
    client = genai.Client(
        vertexai=False,
        api_key=token,
        http_options={
            "base_url": base_url,
            "api_version": "v1beta",
            "timeout": int(settings.timeout_seconds * 1000),
            "client_args": {"trust_env": False, "follow_redirects": False},
            "async_client_args": {"trust_env": False, "follow_redirects": False, "proxy": None},
            "retry_options": {"attempts": 1},
        },
    )

    # google-genai forces http:// -> wss:// and passes ssl=... which rejects ws:// local Docker relays.
    if base_url.startswith(("http://", "ws://")):
        ws_base = "ws://" + base_url.removeprefix("http://").removeprefix("ws://")
        api_client = getattr(client, "_api_client", None)
        if api_client is not None:
            api_client._websocket_base_url = lambda _opts=None, _ws_base=ws_base: _ws_base
            api_client._websocket_ssl_ctx = {"proxy": None}
    return client


def strip_json_fences(raw_text: str) -> str:
    """Remove accidental markdown fences if present around JSON output."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = _JSON_FENCE_RE.sub("", text).strip()
    return text


def compute_billable_output_tokens(
    in_tok: int,
    raw_out: int,
    thought_tok: int,
    total_tok: int | None,
) -> int:
    """Compute output+thought tokens without double-counting when total_tokens is provided."""
    return max(raw_out, int(total_tok) - in_tok) if total_tok is not None else raw_out + thought_tok


def extract_interaction_usage(interaction: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, billable_output_tokens, thought_tokens) without double-counting."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return 0, 0, 0
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    raw_out = int(getattr(usage, "total_output_tokens", 0) or 0)
    thought_tok = int(getattr(usage, "total_thought_tokens", 0) or 0)
    total_tok = getattr(usage, "total_tokens", None)
    billable_out = compute_billable_output_tokens(in_tok, raw_out, thought_tok, total_tok)
    return in_tok, billable_out, thought_tok


class AsyncRequestPacer:
    """Shared async request-start pacer with coordinated rate-limit cooldown."""

    def __init__(self, requests_per_minute: int | None = None) -> None:
        if requests_per_minute is not None and requests_per_minute < 1:
            raise ValueError("requests_per_minute must be positive")
        self._interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._start_lock = asyncio.Lock()
        self._next_start = 0.0

    async def wait_for_start(self) -> None:
        """Space starts across all workers and retries, leaving network I/O concurrent."""
        async with self._start_lock:
            while (delay := self._next_start - time.monotonic()) > 0:
                await asyncio.sleep(delay)
            self._next_start = time.monotonic() + self._interval

    def push_cooldown(self, delay_seconds: float) -> None:
        """Defer the next start across all workers when upstream throttles or degrades."""
        if delay_seconds > 0:
            self._next_start = max(self._next_start, time.monotonic() + delay_seconds)


class GeminiInteractionsClient:
    """Async batch generator wrapping `client.aio.interactions.create`."""

    def __init__(
        self,
        client: genai.Client,
        *,
        max_retries: int = 4,
        requests_per_minute: int | None = None,
    ) -> None:
        self._client = client
        self._max_retries = max_retries
        self._schema = GeneratedBatch.inline_json_schema()
        self._pacer = AsyncRequestPacer(requests_per_minute)

    @property
    def _next_start(self) -> float:
        return self._pacer._next_start

    @_next_start.setter
    def _next_start(self, value: float) -> None:
        self._pacer._next_start = value

    async def _wait_for_start(self) -> None:
        """Space starts across all workers and retries, leaving network I/O concurrent."""
        await self._pacer.wait_for_start()

    async def generate_batch(
        self,
        spec: BatchPromptSpec,
        *,
        model: str,
        mode: ExecutionMode = "flex",
        thinking_level: ThinkingLevel = "low",
    ) -> GenerationResponse:
        """Execute a single batch prompt and validate JSON structure."""
        service_tier = "flex" if mode == "flex" else "standard"

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(TransientBatchError),
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(initial=2.0, max=45.0),
            reraise=True,
        ):
            with attempt:
                await self._wait_for_start()
                t0 = time.perf_counter()
                try:
                    interaction = await self._client.aio.interactions.create(
                        model=model,
                        system_instruction=SYSTEM_PROMPT,
                        input=spec.user_prompt,
                        store=False,
                        service_tier=service_tier,
                        generation_config={"thinking_level": thinking_level},
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": self._schema,
                        },
                    )
                except Exception as exc:
                    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                    if status == 429:
                        # Pause other workers too when the project is throttled.
                        headers = getattr(getattr(exc, "response", None), "headers", {})
                        retry_after = headers.get("retry-after", "")
                        delay = int(retry_after) if str(retry_after).isdecimal() else 2.0
                        self._next_start = max(self._next_start, time.monotonic() + delay)
                    elif status in (500, 502, 503, 504):
                        self._next_start = max(self._next_start, time.monotonic() + 2.0)
                    detail = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
                    reason = _extract_safe_api_error_reason(exc)
                    message = f"Interactions API error: {detail}" + (f" ({reason})" if reason else "")
                    attempt_num = attempt.retry_state.attempt_number
                    if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                        logger.error("Permanent error batch=%s model=%s: %s", spec.batch_key, model, message)
                        raise RuntimeError(message) from None
                    logger.warning(
                        "Retryable error attempt %d/%d batch=%s model=%s: %s",
                        attempt_num,
                        self._max_retries,
                        spec.batch_key,
                        model,
                        message,
                    )
                    raise TransientBatchError(message) from None

                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw_output = getattr(interaction, "output_text", None)
                if not raw_output:
                    logger.warning(
                        "Empty output_text attempt %d/%d batch=%s model=%s",
                        attempt.retry_state.attempt_number,
                        self._max_retries,
                        spec.batch_key,
                        model,
                    )
                    raise TransientBatchError("Empty output_text returned from interaction")

                cleaned_json = strip_json_fences(raw_output)
                try:
                    batch = GeneratedBatch.model_validate_json(cleaned_json)
                except Exception as exc:
                    # Fallback in case model returned an array instead of {"items": [...]}
                    try:
                        parsed = json.loads(cleaned_json)
                        if isinstance(parsed, list):
                            batch = GeneratedBatch.model_validate({"items": parsed})
                        else:
                            raise
                    except Exception as inner_exc:
                        logger.warning(
                            "Invalid JSON attempt %d/%d batch=%s model=%s: %s",
                            attempt.retry_state.attempt_number,
                            self._max_retries,
                            spec.batch_key,
                            model,
                            inner_exc,
                        )
                        raise TransientBatchError(
                            f"Invalid structured JSON response: {inner_exc}"
                        ) from exc

                in_tok, billable_out, thought_tok = extract_interaction_usage(interaction)
                cost = estimate_cost_usd(model, in_tok, billable_out, mode)
                return GenerationResponse(
                    items=batch.items,
                    input_tokens=in_tok,
                    output_tokens=billable_out,
                    thought_tokens=thought_tok,
                    latency_ms=round(latency_ms, 2),
                    cost_usd=cost,
                )

        raise RuntimeError("Unreachable retry loop termination")
