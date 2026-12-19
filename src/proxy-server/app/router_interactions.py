"""Forward non-streaming v1 and v1beta Interactions requests across balanced keys and sticky proxies."""

import logging
import secrets

import httpx
from fastapi import APIRouter, HTTPException, Request, Response

from app.errors import (
    classify_400_failover,
    log_upstream_http_error,
    record_proxy_error,
    retry_seconds,
)
from app.pool import key_fingerprint, sanitize_proxy_label

router = APIRouter()
logger = logging.getLogger("proxy_server.interactions")

DEFAULT_API_REVISION = "2026-05-20"


async def _proxy_interactions(request: Request, *, api_version: str) -> Response:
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
        record_proxy_error(state, logger, "HTTP 503: Provider key file unavailable")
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
    upstream_path = f"{api_version}/interactions"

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
                upstream_path,
                headers={"x-goog-api-key": slot.key, "Api-Revision": api_revision},
                json=body,
            )
        except httpx.TimeoutException:
            pool.mark_proxy_error(slot)
            last_error = (504, "Provider request timed out")
            logger.warning("Upstream timeout model=%s key=%s proxy=%s", model_name, key_id, proxy_id)
            record_proxy_error(state, logger, "timeout:504")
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
            record_proxy_error(state, logger, f"connect:{type(exc).__name__}")
            continue
        finally:
            pool.release_slot(slot)

        if upstream.is_redirect:
            pool.mark_proxy_error(slot)
            last_error = (502, "Unexpected provider redirect")
            logger.warning("Upstream redirect model=%s key=%s proxy=%s", model_name, key_id, proxy_id)
            record_proxy_error(state, logger, "redirect:502")
            continue

        if upstream.status_code == 429:
            delay = retry_seconds(upstream.headers.get("retry-after", ""))
            pool.mark_rate_limited(slot, delay)
            saw_rate_limit = True
            last_upstream = upstream
            log_upstream_http_error(
                state,
                logger,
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
            log_upstream_http_error(
                state,
                logger,
                status_code=upstream.status_code,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
                note="quarantined key",
            )
            continue

        if upstream.status_code == 400:
            kind = classify_400_failover(upstream.content)
            log_upstream_http_error(
                state,
                logger,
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
            log_upstream_http_error(
                state,
                logger,
                status_code=upstream.status_code,
                content=upstream.content,
                model=model_name,
                key_id=key_id,
                proxy_id=proxy_id,
            )
            continue

        elif upstream.status_code >= 400:
            log_upstream_http_error(
                state,
                logger,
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

    record_proxy_error(state, logger, "HTTP 503: No healthy provider keys available")
    raise HTTPException(503, "No healthy provider keys available")


@router.post("/v1/interactions")
async def create_interaction_v1(request: Request) -> Response:
    """Proxy v1 Interactions requests."""
    return await _proxy_interactions(request, api_version="v1")


@router.post("/v1beta/interactions")
async def create_interaction_v1beta(request: Request) -> Response:
    """Proxy v1beta Interactions requests (required for Gemini 3.8 TTS models)."""
    return await _proxy_interactions(request, api_version="v1beta")
