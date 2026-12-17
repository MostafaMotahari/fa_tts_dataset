"""Forward non-streaming model requests across balanced provider keys and sticky proxies."""

import json
import math
import secrets
import time
from email.utils import parsedate_to_datetime

import httpx
from fastapi import APIRouter, HTTPException, Request, Response

router = APIRouter()

DEFAULT_API_REVISION = "2026-05-20"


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

    while len(tried_keys) < len(keys):
        picked = pool.acquire_slot(exclude_keys=tried_keys)
        if picked is None:
            break
        slot, client = picked
        tried_keys.add(slot.key)

        try:
            upstream = await client.post(
                "interactions",
                headers={"x-goog-api-key": slot.key, "Api-Revision": api_revision},
                json=body,
            )
        except httpx.TimeoutException:
            pool.mark_proxy_error(slot)
            last_error = (504, "Provider request timed out")
            continue
        except httpx.RequestError:
            pool.mark_proxy_error(slot)
            last_error = (502, "Provider connection failed")
            continue
        finally:
            pool.release_slot(slot)

        if upstream.is_redirect:
            pool.mark_proxy_error(slot)
            last_error = (502, "Unexpected provider redirect")
            continue

        if upstream.status_code == 429:
            delay = _retry_seconds(upstream.headers.get("retry-after", ""))
            pool.mark_rate_limited(slot, delay)
            saw_rate_limit = True
            last_upstream = upstream
            continue

        if upstream.status_code in (401, 403):
            pool.mark_auth_failed(slot)
            last_upstream = upstream
            continue

        if upstream.status_code == 400:
            kind = _classify_400_failover(upstream.content)
            if kind == "auth":
                pool.mark_auth_failed(slot)
                last_upstream = upstream
                continue
            if kind == "proxy":
                pool.mark_proxy_error(slot, penalty_seconds=300.0)
                last_upstream = upstream
                continue

        if upstream.status_code in (500, 502, 503, 504):
            pool.mark_proxy_error(slot)
            last_upstream = upstream
            continue

        return Response(upstream.content, status_code=upstream.status_code, media_type="application/json")

    # If every available key is currently in 429 cooldown (no transport/auth-only deadlock)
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

    raise HTTPException(503, "No healthy provider keys available")
