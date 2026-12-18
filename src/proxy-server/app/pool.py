"""Sticky 1-to-1 key-to-proxy assignment and balanced slot scheduling."""

import hashlib
import logging
import math
import time
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("proxy_server.pool")


def key_fingerprint(key: str) -> str:
    """Return a non-reversible short identifier safe for logs."""
    return "key#" + hashlib.sha256(key.encode()).hexdigest()[:8]


def sanitize_proxy_label(proxy_url: str | None) -> str:
    """Return scheme://host:port without proxy credentials for safe logging."""
    if not proxy_url:
        return "direct"
    parts = urlsplit(proxy_url)
    return f"{parts.scheme}://{parts.hostname}:{parts.port}" if parts.hostname else "proxy"


def _hrw_score(key: str, proxy: str) -> bytes:
    """Deterministic Rendezvous (Highest Random Weight) score for key-proxy affinity."""
    return hashlib.sha256(f"{key}\x00{proxy}".encode()).digest()


def _key_sort_token(key: str) -> bytes:
    """Order-independent deterministic sort token for newly observed keys."""
    return hashlib.sha256(key.encode()).digest()


@dataclass(slots=True)
class KeySlot:
    """Runtime routing, concurrency, and health state for one upstream API key."""

    key: str
    proxy_url: str | None
    inflight: int = 0
    last_used_seq: int = 0
    cooldown_until: float = 0.0  # Upstream 429 Retry-After deadline
    auth_failed_until: float = 0.0  # Upstream 401/403 temporary quarantine
    proxy_error_until: float = 0.0  # Soft penalty on 502/504 transport failures


class KeyProxyPool:
    """Manages multiple upstream keys with sticky 1-to-1 proxy affinity and load balancing."""

    def __init__(
        self,
        clients_by_proxy: dict[str | None, httpx.AsyncClient],
        *,
        initial_keys: list[str] | None = None,
    ) -> None:
        if not clients_by_proxy:
            raise ValueError("At least one upstream client pool is required")
        self._clients_by_proxy = clients_by_proxy
        self._proxies: tuple[str | None, ...] = tuple(clients_by_proxy.keys())
        self._slots: dict[str, KeySlot] = {}
        self._last_key_tuple: tuple[str, ...] = ()
        self._seq: int = 0
        if initial_keys:
            self.sync_keys(initial_keys)

    @property
    def proxies(self) -> tuple[str | None, ...]:
        return self._proxies

    def _log_bindings(self, key_tuple: tuple[str, ...]) -> None:
        binding_summary = ", ".join(
            f"{key_fingerprint(k)}->{sanitize_proxy_label(self._slots[k].proxy_url)}" for k in key_tuple
        )
        logger.info(
            "Key/proxy pool synced: %d key(s) across %d proxy target(s) [%s]",
            len(key_tuple),
            len(self._proxies),
            binding_summary,
        )

    def sync_keys(self, keys: list[str]) -> None:
        """Reconcile active keys while preserving sticky key->proxy bindings as long as possible."""
        key_tuple = tuple(keys)
        if key_tuple == self._last_key_tuple:
            return

        active_set = set(key_tuple)
        # Drop removed keys so their proxies become available for future keys
        for stale in list(self._slots):
            if stale not in active_set:
                del self._slots[stale]

        # Direct or single-proxy mode: bind everything to that sole pool
        if len(self._proxies) == 1:
            sole_proxy = self._proxies[0]
            for key in key_tuple:
                if key not in self._slots:
                    self._slots[key] = KeySlot(key=key, proxy_url=sole_proxy)
                else:
                    self._slots[key].proxy_url = sole_proxy
            self._last_key_tuple = key_tuple
            self._log_bindings(key_tuple)
            return

        # Multi-proxy sticky matching:
        # 1. Keep existing bindings if they don't violate balanced capacity (1 key/proxy when possible).
        n_keys = len(key_tuple)
        n_proxies = len(self._proxies)
        base_cap, extra = divmod(n_keys, n_proxies)
        # When n_keys <= n_proxies, base_cap=0 and extra=n_keys -> max_cap=1 per proxy (strict 1-to-1)
        max_cap = base_cap + (1 if extra else 0)
        at_max_cap_limit = extra if extra else n_proxies

        proxy_holders: dict[str | None, list[str]] = {p: [] for p in self._proxies}
        unbound: list[str] = []

        for key in key_tuple:
            slot = self._slots.get(key)
            if slot is not None and slot.proxy_url in proxy_holders:
                proxy_holders[slot.proxy_url].append(key)
            else:
                unbound.append(key)

        # If a key was removed or new proxies exist, free surplus keys only when a proxy exceeds capacity
        kept_usage: Counter[str | None] = Counter()
        for proxy, holders in proxy_holders.items():
            if not holders:
                continue
            # Sort existing holders so the strongest HRW affinity stays pinned if any surplus must move
            holders_sorted = sorted(holders, key=lambda k: _hrw_score(k, str(proxy)), reverse=True)
            for idx, key in enumerate(holders_sorted):
                # Allow 1 key per proxy when n_keys <= n_proxies; otherwise balance within max_cap
                allowed_here = 1 if n_keys <= n_proxies else max_cap
                if idx < allowed_here and (
                    kept_usage[proxy] < base_cap
                    or (kept_usage[proxy] < max_cap and sum(1 for c in kept_usage.values() if c >= max_cap) < at_max_cap_limit)
                ):
                    kept_usage[proxy] += 1
                else:
                    unbound.append(key)

        # 2. Bind any unbound keys in order-independent hash order to the least-loaded highest-HRW proxy
        for key in sorted(unbound, key=_key_sort_token):
            min_load = min(kept_usage[p] for p in self._proxies)
            candidates = [p for p in self._proxies if kept_usage[p] == min_load]
            chosen = max(candidates, key=lambda p: _hrw_score(key, str(p)))
            kept_usage[chosen] += 1
            if key in self._slots:
                self._slots[key].proxy_url = chosen
            else:
                self._slots[key] = KeySlot(key=key, proxy_url=chosen)

        self._last_key_tuple = key_tuple
        self._log_bindings(key_tuple)

    def acquire_slot(
        self,
        *,
        exclude_keys: set[str] | None = None,
        now: float | None = None,
    ) -> tuple[KeySlot, httpx.AsyncClient] | None:
        """Select the best eligible key slot balancing inflight load and rotation fairness."""
        ts = time.monotonic() if now is None else now
        excluded = exclude_keys or set()
        candidates = [
            slot
            for slot in self._slots.values()
            if slot.key not in excluded and slot.cooldown_until <= ts and slot.auth_failed_until <= ts
        ]
        if not candidates:
            return None

        # Prefer slots with no recent proxy outage (soft penalty), then fewest inflight, then oldest used
        chosen = min(
            candidates,
            key=lambda s: (
                1 if s.proxy_error_until > ts else 0,
                s.inflight,
                s.last_used_seq,
            ),
        )
        self._seq += 1
        chosen.inflight += 1
        chosen.last_used_seq = self._seq
        return chosen, self._clients_by_proxy[chosen.proxy_url]

    def release_slot(self, slot: KeySlot) -> None:
        slot.inflight = max(0, slot.inflight - 1)

    def mark_rate_limited(self, slot: KeySlot, delay_seconds: int, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        slot.cooldown_until = max(slot.cooldown_until, ts + max(1, delay_seconds))

    def mark_auth_failed(self, slot: KeySlot, cooldown_seconds: float = 300.0, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        slot.auth_failed_until = max(slot.auth_failed_until, ts + cooldown_seconds)

    def mark_proxy_error(self, slot: KeySlot, penalty_seconds: float = 15.0, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        slot.proxy_error_until = max(slot.proxy_error_until, ts + penalty_seconds)

    def min_retry_after_seconds(self, *, now: float | None = None) -> int:
        """Return shortest remaining cooldown across slots when all keys are rate-limited."""
        ts = time.monotonic() if now is None else now
        waits = [
            math.ceil(slot.cooldown_until - ts)
            for slot in self._slots.values()
            if slot.cooldown_until > ts
        ]
        return max(1, min(waits)) if waits else 2

    def has_rate_limited_slots(self, *, now: float | None = None) -> bool:
        """Return True if at least one slot is currently in 429 cooldown."""
        ts = time.monotonic() if now is None else now
        return any(slot.cooldown_until > ts for slot in self._slots.values())

    def bindings_snapshot(self) -> dict[str, str | None]:
        """Return current key -> proxy mapping (intended for internal verification/tests)."""
        return {key: slot.proxy_url for key, slot in self._slots.items()}
