"""Shared upstream error scrubbing, classification, and proxy telemetry helpers."""

import json
import logging
import math
import re
import time
from collections import Counter
from email.utils import parsedate_to_datetime

_SECRET_SCRUB_RE = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|Bearer\s+\S+|key=[^\s&]+)")


def scrub_secrets(text: str) -> str:
    """Redact API keys, Bearer tokens, and query keys from log strings."""
    return _SECRET_SCRUB_RE.sub("[REDACTED]", text)


def retry_seconds(value: str) -> int:
    """Parse Retry-After header seconds or HTTP-date into a positive integer delay."""
    try:
        if value.isdecimal():
            return max(1, int(value))
        return max(1, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError):
        return 2


def classify_400_failover(content: bytes) -> str | None:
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


def extract_error_snippet(content: bytes) -> str:
    """Extract sanitized upstream error summary suitable for logs."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        text = content.decode("utf-8", errors="replace").strip()
        if not text:
            return ""
        return scrub_secrets(" ".join(text.split()))[:180]

    err = data.get("error") if isinstance(data, dict) and isinstance(data.get("error"), dict) else data
    if isinstance(err, dict):
        code = str(err.get("status") or err.get("code") or err.get("type") or "").strip()
        msg = str(err.get("message") or err.get("detail") or "").strip()
        parts = [p for p in (code, msg) if p]
        if parts:
            return scrub_secrets(": ".join(parts))[:180]
    return scrub_secrets(json.dumps(data, ensure_ascii=False))[:180]


def record_proxy_error(state: object, logger: logging.Logger, label: str) -> None:
    """Increment categorized proxy error counter and log compact periodic summaries."""
    counts = getattr(state, "error_counts", None)
    if not isinstance(counts, Counter):
        counts = Counter()
        state.error_counts = counts  # type: ignore[attr-defined]
    counts[label] += 1
    total = sum(counts.values())
    if total <= 3 or total % 10 == 0:
        logger.warning("Top proxy errors (%d total): %s", total, counts.most_common(5))


def log_upstream_http_error(
    state: object,
    logger: logging.Logger,
    *,
    status_code: int,
    content: bytes,
    model: str,
    key_id: str,
    proxy_id: str,
    note: str = "",
) -> None:
    """Log sanitized upstream HTTP failure and update error telemetry."""
    snippet = extract_error_snippet(content)
    logger.warning(
        "Upstream HTTP %d model=%s key=%s proxy=%s%s detail=%s",
        status_code,
        model,
        key_id,
        proxy_id,
        f" ({note})" if note else "",
        snippet,
    )
    record_proxy_error(state, logger, f"HTTP {status_code}: {snippet}" if snippet else f"HTTP {status_code}")
