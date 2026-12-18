"""Forward non-streaming model requests across balanced provider keys and sticky proxies."""

import json
import logging
import math
import re
import secrets
import time
from collections import Counter
from email.utils import parsedate_to_datetime

import httpx
from fastapi import APIRouter, HTTPException, Request, Response

from app.pool import key_fingerprint, sanitize_proxy_label

router = APIRouter()
logger = logging.getLogger("proxy_server.interactions")

DEFAULT_API_REVISION = "2026-05-20"
_SECRET_SCRUB_RE = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|Bearer\s+\S+|key=[^\s&]+)")


def _retry_seconds(value: str) -> int:
    try:
        if value.isdecimal():
            return max(1, int(value))
        return max(1, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError):
        return 2


def _classify_400_failover(content: bytes) -> str | None:
    """Return 'auth' or 'proxy' when HTTP 400 indicates a key or proxy-region failure."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return None
    err = data.get("error") if isinstance(data, dict) and isinstance(data.get("error"), dict) else data
    if not isinstance(err, dict):
        return None

    parts = [str(err.get("status") or ""), str(err.get("message") or "")]
    details = err.get("details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict) and "reason" in item:
                parts.append(str(item["reason"]))
    text = " ".join(parts).lower()

    if any(
        needle in text
        for needle in (
            "api_key_invalid",
            "api key not valid",
            "api key expired",
            "billing",
            "service_tier",
            "not enabled",
        )
    ):
        return "auth"
    if any(
        needle in text
        for needle in ("location is not supported", "failed_precondition", "unsupported region")
    ):
        return "proxy"
    return None


def _extract_error_snippet(content: bytes) -> str:
    """Extract sanitized upstream error summary suitable for logs."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        text = content.decode("utf-8", errors="replace").strip()
        if not text:
            return ""
        return _SECRET_SCRUB_RE.sub("[REDACTED]", " ".join(text.split()))[:180]

    err = data.get("error") if isinstance(data, dict) and isinstance(data.get("error"), dict) else data
    if isinstance(err, dict):
        code = str(err.get("status") or err.get("code") or err.get("type") or "").strip()
        msg = str(err.get("message") or err.get("detail") or "").strip()
        parts = [p for p in (code, msg) if p]
        if parts:
            return _SECRET_SCRUB_RE.sub("[REDACTED]", ": ".join(parts))[:180]
    return _SECRET_SCRUB_RE.sub("[REDACTED]", json.dumps(data, ensure_ascii=False))[:180]


def _record_proxy_error(state: object, label: str) -> None:
    counts = getattr(state, "error_counts", None)
    if not isinstance(counts, Counter):
        counts = Counter()
        state.error_counts = counts  # type: ignore[attr-defined]
    counts[label] += 1
    total = sum(counts.values())
    if total <= 3 or total % 10 == 0:
        logger.warning("Top proxy errors (%d total): %s", total, counts.most_common(5))


def _log_upstream_http_error(
    state: object,
    *,
    status_code: int,
    content: bytes,
    model: str,
    key_id: str,
    proxy_id: str,
    note: str = "",
) -> None:
    snippet = _extract_error_snippet(content)
    logger.warning(
        "Upstream HTTP %d model=%s key=%s proxy=%s%s detail=%s",
        status_code,
        model,
        key_id,
        proxy_id,
        f" ({note})" if note else "",
        snippet,
    )
    _record_proxy_error(state, f"HTTP {status_code}: {snippet}" if snippet else f"HTTP {status_code}")


@router.post("/v1/interactions")
async def create_interaction(request: Request) -> Response:
    state = request.app.state
    supplied = request.headers.get("x-goog-api-key", "")
    if not secrets.compare_digest(supplied.encode(), state.config.relay_token.encode()):
        raise HTTPException(401, "Invalid relay token")

    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Invalid JSON") from exc
    if not isinstance(body, dict) or body.get("stream") or body.get("store") is not False:
        raise HTTPException(400, "Expected a non-streaming interaction with store=false")
    if not isinstance(body.get("model"), str) or not body["model"].strip() or "input" not in body:
        raise HTTPException(400, "Expected a model and input")

    try:
        keys = state.config.provider_keys()
    except ValueError:
        _record_proxy_error(state, "HTTP 503: Provider key file unavailable")
        raise HTTPException(503, "Provider key file unavailable") from None

    pool = state.pool
    pool.sync_keys(keys)

    api_revision = request.headers.get("api-revision", "").strip()
    if not (api_revision and api_revision.isascii() and api_revision.isprintable() and " " not in api_revision):
        api_revision = DEFAULT_API_REVISION

    tried_keys: set[str] = set()
    last_upstream: httpx.Response | None = None
    last_error: tuple[int, str] | None = None
    saw_rate_limit = False
    model_name = body["model"].strip()

    while len(tried_keys) < len(keys):
        picked = pool.acquire_slot(exclude_keys=tried_keys)
        if picked is None:
            break
        slot, client = picked
        tried_keys.add(slot.key)
        key_id = key_fingerprint(slot.key)
        proxy_id = sanitize_proxy_label(slot.proxy_url)

        try:
            upstream = await client.post(
                "interactions",
                headers={"x-goog-api-key": slot.key, "Api-Revision": api_revision},
                json=body,
            )
        except httpx.TimeoutException:
            pool.mark_proxy_error(slot)
            last_error = (504, "Provider request timed out")
            logger.warning("Upstream timeout model=%s key=%s proxy=%s", model_name, key_id, proxy_id)
            _record_proxy_error(state, "timeout:504")
            continue
        except httpx.RequestError as exc:
            pool.mark_proxy_error(slot)
            last_error = (502, "Provider connection failed")
            logger.warning(
                "Upstream connection error model=%s key=%s proxy=%s err=%s",
                model_name,
                key_id,
                proxy_id,
                type(exc).__name__,
            )
            _record_proxy_error(state, f"connect:{type(exc).__name__}")
            continue
        finally:
            pool.release_slot(slot)

        if upstream.is_redirect:
            pool.mark_proxy_error(slot)
            last_error = (502, "Unexpected provider redirect")
            logger.warning("Upstream redirect model=%s key=%s proxy=%s", model_name, key_id, proxy_id)
            _record_proxy_error(state, "redirect:502")
            continue

        if upstream.status_code == 429:
            delay = _retry_seconds(upstream.headers.get("retry-after", ""))
            pool.mark_rate_limited(slot, delay)
            saw_rate_limit = True
            last_upstream = upstream
            _log_upstream_http_error(
                state,
                status_code=429,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
                note=f"retry_after={delay}s",
            )
            continue

        if upstream.status_code in (401, 403):
            pool.mark_auth_failed(slot)
            last_upstream = upstream
            _log_upstream_http_error(
                state,
                status_code=upstream.status_code,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
                note="quarantined key",
            )
            continue

        elif upstream.status_code == 400:
            kind = _classify_400_failover(upstream.content)
            _log_upstream_http_error(
                state,
                status_code=400,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
                note=f"kind={kind or 'payload'}",
            )
            if kind == "auth":
                pool.mark_auth_failed(slot)
                last_upstream = upstream
                continue
            if kind == "proxy":
                pool.mark_proxy_error(slot, penalty_seconds=300.0)
                last_upstream = upstream
                continue

        elif upstream.status_code in (500, 502, 503, 504):
            pool.mark_proxy_error(slot)
            last_upstream = upstream
            _log_upstream_http_error(
                state,
                status_code=upstream.status_code,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
            )
            continue

        elif upstream.status_code >= 400:
            _log_upstream_http_error(
                state,
                status_code=upstream.status_code,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
            )

        return Response(upstream.content, status_code=upstream.status_code, media_type="application/json")

    if (not tried_keys and pool.has_rate_limited_slots()) or (
        saw_rate_limit and last_error is None and (last_upstream is None or last_upstream.status_code == 429)
    ):
        wait = pool.min_retry_after_seconds()
        content = (
            last_upstream.content
            if (last_upstream is not None and last_upstream.status_code == 429)
            else b'{"error":"Provider is rate limited"}'
        )
        return Response(
            content,
            status_code=429,
            media_type="application/json",
            headers={"Retry-After": str(wait)},
        )

    if last_upstream is not None:
        return Response(last_upstream.content, status_code=last_upstream.status_code, media_type="application/json")

    if last_error is not None:
        raise HTTPException(last_error[0], last_error[1])

    _record_proxy_error(state, "HTTP 503: No healthy provider keys available")
    raise HTTPException(503, "No healthy provider keys available")
