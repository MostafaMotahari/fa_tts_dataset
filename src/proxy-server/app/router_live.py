"""WebSocket relay for v1beta Gemini Live API across balanced keys and sticky proxies."""

import asyncio
import contextlib
import json
import logging
import secrets

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as websockets_connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus, ProxyError

from app.errors import (
    classify_400_failover,
    extract_error_snippet,
    log_upstream_http_error,
    record_proxy_error,
    retry_seconds,
    scrub_secrets,
)
from app.pool import KeySlot, key_fingerprint, sanitize_proxy_label

router = APIRouter()
logger = logging.getLogger("proxy_server.live")

_UNSENDABLE_CLOSE_CODES = frozenset({1004, 1005, 1006, 1015})
_WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


def _truncate_ws_reason(text: str, max_bytes: int = 120) -> str:
    """Truncate a WebSocket close reason so its UTF-8 encoding stays <= 123 bytes."""
    clean = scrub_secrets(" ".join(text.split()))
    encoded = clean.encode("utf-8")
    if len(encoded) <= max_bytes:
        return clean
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _safe_close_code(code: int | None) -> int:
    """Map pseudo or out-of-range WebSocket close codes to a wire-valid close code."""
    if code is None or code in _UNSENDABLE_CLOSE_CODES or not (1000 <= code <= 4999):
        return 1011
    return code


def _classify_ws_close_failure(code: int | None, reason: str) -> str:
    """Classify an early upstream WebSocket closure for pool cooldown/failover."""
    text = reason.lower()
    if code == 1007:
        return "payload"
    if code == 1013 or any(tok in text for tok in ("rate", "quota", "resource_exhausted", "429", "too many")):
        return "rate_limit"
    if any(tok in text for tok in ("api key", "api_key", "unauthorized", "permission", "billing", "401", "403")):
        return "auth"
    if any(tok in text for tok in ("location", "region", "failed_precondition", "unsupported")):
        return "proxy"
    if code in (1006, 1011, 1012, 1014) or not text:
        return "transient"
    return "auth"


async def _close_downstream(websocket: WebSocket, *, code: int, reason: str = "") -> None:
    with contextlib.suppress(Exception):
        await websocket.close(code=_safe_close_code(code), reason=_truncate_ws_reason(reason))


async def _relay_bidirectional(
    websocket: WebSocket,
    upstream_ws: object,
    *,
    model_name: str,
    key_id: str,
    proxy_id: str,
) -> tuple[int, str]:
    """Relay frames between downstream FastAPI WebSocket and upstream websockets connection."""

    async def client_to_upstream() -> None:
        while True:
            msg = await websocket.receive()
            msg_type = msg.get("type")
            if msg_type == "websocket.disconnect":
                return
            if msg.get("text") is not None:
                await upstream_ws.send(msg["text"])  # type: ignore[attr-defined]
            elif msg.get("bytes") is not None:
                await upstream_ws.send(msg["bytes"])  # type: ignore[attr-defined]

    async def upstream_to_client() -> tuple[int, str]:
        try:
            async for frame in upstream_ws:  # type: ignore[attr-defined]
                if isinstance(frame, bytes):
                    await websocket.send_bytes(frame)
                else:
                    await websocket.send_text(frame)
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd else 1006
            reason = exc.rcvd.reason if exc.rcvd else "Upstream closed unexpectedly"
            if code not in (1000, 1001):
                logger.warning(
                    "Upstream WS closed model=%s key=%s proxy=%s code=%s reason=%s",
                    model_name,
                    key_id,
                    proxy_id,
                    code,
                    scrub_secrets(reason)[:160],
                )
            return _safe_close_code(code), reason
        return 1000, ""

    c2u = asyncio.create_task(client_to_upstream())
    u2c = asyncio.create_task(upstream_to_client())
    try:
        done, pending = await asyncio.wait({c2u, u2c}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

        if u2c in done:
            try:
                return u2c.result()
            except WebSocketDisconnect:
                return 1000, ""
        return 1000, ""
    finally:
        for task in (c2u, u2c):
            if not task.done():
                task.cancel()


@router.websocket("/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
async def live_bidi_websocket(websocket: WebSocket) -> None:
    """Authenticate local client, fail over setup across provider keys, and relay Live audio."""
    state = websocket.app.state
    supplied = websocket.headers.get("x-goog-api-key", "")
    if not secrets.compare_digest(supplied.encode(), state.config.relay_token.encode()):
        await _close_downstream(websocket, code=1008, reason="Invalid relay token")
        return

    await websocket.accept()

    try:
        setup_raw = await asyncio.wait_for(websocket.receive_text(), timeout=15.0)
        setup_obj = json.loads(setup_raw)
    except (WebSocketDisconnect, TimeoutError, ValueError):
        await _close_downstream(websocket, code=1007, reason="Expected initial setup JSON message")
        return

    setup_block = setup_obj.get("setup") if isinstance(setup_obj, dict) else None
    raw_model = setup_block.get("model") if isinstance(setup_block, dict) else None
    if not isinstance(raw_model, str) or not raw_model.strip():
        await _close_downstream(websocket, code=1007, reason="Expected setup.model in initial message")
        return
    model_name = raw_model.strip().removeprefix("models/")

    try:
        keys = state.config.provider_keys()
    except ValueError:
        record_proxy_error(state, logger, "WS 503: Provider key file unavailable")
        await _close_downstream(websocket, code=1013, reason="Provider key file unavailable")
        return

    pool = state.pool
    pool.sync_keys(keys)

    tried_keys: set[str] = set()
    saw_rate_limit = False
    last_failure: tuple[int, str] | None = None
    active_slot: KeySlot | None = None
    upstream_ws = None
    first_msg: str | bytes | None = None

    while len(tried_keys) < len(keys):
        picked = pool.acquire_slot(exclude_keys=tried_keys)
        if picked is None:
            break
        slot, _ = picked
        tried_keys.add(slot.key)
        key_id = key_fingerprint(slot.key)
        proxy_id = sanitize_proxy_label(slot.proxy_url)

        candidate_ws = None
        try:
            candidate_ws = await websockets_connect(
                state.config.ws_live_url,
                additional_headers={"x-goog-api-key": slot.key},
                proxy=slot.proxy_url,
                open_timeout=15,
                ping_interval=20,
                ping_timeout=20,
                max_size=_WS_MAX_MESSAGE_BYTES,
            )
            await candidate_ws.send(setup_raw)
            first_msg = await asyncio.wait_for(candidate_ws.recv(), timeout=20.0)
            upstream_ws = candidate_ws
            active_slot = slot
            break
        except InvalidStatus as exc:
            resp = exc.response
            body_bytes = bytes(resp.body or b"")
            if resp.status_code == 429:
                delay = retry_seconds(resp.headers.get("retry-after", ""))
                pool.mark_rate_limited(slot, delay)
                saw_rate_limit = True
                last_failure = (1013, f"rate_limited:retry_after={delay}")
                log_upstream_http_error(
                    state,
                    logger,
                    status_code=429,
                    content=body_bytes,
                    model=model_name,
                    key_id=key_id,
                    proxy_id=proxy_id,
                    note=f"ws_retry_after={delay}s",
                )
            elif resp.status_code in (401, 403):
                pool.mark_auth_failed(slot)
                last_failure = (1008, f"HTTP {resp.status_code}: {extract_error_snippet(body_bytes)}")
                log_upstream_http_error(
                    state,
                    logger,
                    status_code=resp.status_code,
                    content=body_bytes,
                    model=model_name,
                    key_id=key_id,
                    proxy_id=proxy_id,
                    note="ws quarantined key",
                )
            elif resp.status_code == 400:
                kind = classify_400_failover(body_bytes)
                log_upstream_http_error(
                    state,
                    logger,
                    status_code=400,
                    content=body_bytes,
                    model=model_name,
                    key_id=key_id,
                    proxy_id=proxy_id,
                    note=f"ws kind={kind or 'payload'}",
                )
                if kind == "auth":
                    pool.mark_auth_failed(slot)
                    last_failure = (1008, extract_error_snippet(body_bytes))
                elif kind == "proxy":
                    pool.mark_proxy_error(slot, penalty_seconds=300.0)
                    last_failure = (1011, extract_error_snippet(body_bytes))
                else:
                    pool.release_slot(slot)
                    await _close_downstream(
                        websocket, code=1007, reason=extract_error_snippet(body_bytes) or "Invalid setup payload"
                    )
                    return
            elif resp.status_code in (500, 502, 503, 504):
                pool.mark_proxy_error(slot)
                last_failure = (1011, f"HTTP {resp.status_code}: {extract_error_snippet(body_bytes)}")
                log_upstream_http_error(
                    state,
                    logger,
                    status_code=resp.status_code,
                    content=body_bytes,
                    model=model_name,
                    key_id=key_id,
                    proxy_id=proxy_id,
                    note="ws",
                )
            else:
                pool.release_slot(slot)
                await _close_downstream(
                    websocket, code=1008, reason=extract_error_snippet(body_bytes) or f"HTTP {resp.status_code}"
                )
                return
            pool.release_slot(slot)
        except ConnectionClosed as exc:
            if candidate_ws is not None:
                with contextlib.suppress(Exception):
                    await candidate_ws.close()
            pool.release_slot(slot)
            code = exc.rcvd.code if exc.rcvd else 1006
            reason = exc.rcvd.reason if exc.rcvd else "Upstream closed during setup"
            kind = _classify_ws_close_failure(code, reason)
            clean_reason = scrub_secrets(reason)[:160]
            logger.warning(
                "Upstream WS setup closed model=%s key=%s proxy=%s code=%s kind=%s reason=%s",
                model_name,
                key_id,
                proxy_id,
                code,
                kind,
                clean_reason,
            )
            record_proxy_error(state, logger, f"WS {code}: {clean_reason}" if clean_reason else f"WS {code}")
            if kind == "payload":
                await _close_downstream(websocket, code=1007, reason=clean_reason or "Invalid setup payload")
                return
            if kind == "rate_limit":
                pool.mark_rate_limited(slot, 5)
                saw_rate_limit = True
                last_failure = (1013, f"rate_limited:{clean_reason}")
            elif kind == "auth":
                pool.mark_auth_failed(slot, cooldown_seconds=120.0)
                last_failure = (1008, clean_reason or f"WS {code}")
            elif kind == "proxy":
                pool.mark_proxy_error(slot, penalty_seconds=300.0)
                last_failure = (1011, clean_reason or f"WS {code}")
            else:
                pool.mark_proxy_error(slot)
                last_failure = (1011, clean_reason or f"WS {code}")
        except (TimeoutError, ProxyError, InvalidHandshake, OSError) as exc:
            if candidate_ws is not None:
                with contextlib.suppress(Exception):
                    await candidate_ws.close()
            pool.release_slot(slot)
            pool.mark_proxy_error(slot)
            err_name = type(exc).__name__
            logger.warning(
                "Upstream WS connection error model=%s key=%s proxy=%s err=%s",
                model_name,
                key_id,
                proxy_id,
                err_name,
            )
            record_proxy_error(state, logger, f"ws_connect:{err_name}")
            last_failure = (1011, f"Upstream WS {err_name}")

    if upstream_ws is None or active_slot is None or first_msg is None:
        if (not tried_keys and pool.has_rate_limited_slots()) or saw_rate_limit:
            wait = pool.min_retry_after_seconds()
            await _close_downstream(websocket, code=1013, reason=f"rate_limited:retry_after={wait}")
            return
        if last_failure is not None:
            await _close_downstream(websocket, code=last_failure[0], reason=last_failure[1])
            return
        record_proxy_error(state, logger, "WS 503: No healthy provider keys available")
        await _close_downstream(websocket, code=1013, reason="No healthy provider keys available")
        return

    key_id = key_fingerprint(active_slot.key)
    proxy_id = sanitize_proxy_label(active_slot.proxy_url)
    close_code = 1000
    close_reason = ""
    try:
        if isinstance(first_msg, bytes):
            await websocket.send_bytes(first_msg)
        else:
            await websocket.send_text(first_msg)
        close_code, close_reason = await _relay_bidirectional(
            websocket,
            upstream_ws,
            model_name=model_name,
            key_id=key_id,
            proxy_id=proxy_id,
        )
    except WebSocketDisconnect:
        close_code = 1000
    finally:
        pool.release_slot(active_slot)
        with contextlib.suppress(Exception):
            await upstream_ws.close()
        await _close_downstream(websocket, code=close_code, reason=close_reason)
