"""In-process relay tests. No account, database or external network required."""

import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from app.config import Settings
from app.main import app


class TestInteractionsRelay(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.response = httpx.Response(200, json={"id": "test"})
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.key = self.directory / "provider_key.txt"
        self.key.write_text("upstream-test\n")
        (self.directory / "relay_token.txt").write_text("local-test\n")
        self.proxy_file = self.directory / "proxy.txt"
        self.proxy_file.write_text("http://proxy.invalid:8001\n")
        self.enterContext(patch.dict(os.environ, PROVIDER_BASE_URL="https://example.invalid/api/v1/"))
        self.real_loader = Settings.load
        await self._start_relay()
        self.payload = {"model": "custom-model", "store": False, "input": "hello", "service_tier": "flex"}

    async def _start_relay(self, handler=None):
        config = self.real_loader(self.directory)
        self.enterContext(patch.object(Settings, "load", return_value=config))
        expected_proxies = list(config.proxy_urls) or [None]
        seen_proxies = []

        async def default_upstream(request):
            self.requests.append(request)
            await asyncio.sleep(0)
            return self.response

        active_handler = handler or default_upstream
        make_client = httpx.AsyncClient

        def make_upstream(**kwargs):
            proxy_arg = kwargs.pop("proxy", None)
            seen_proxies.append(proxy_arg)
            self.assertFalse(kwargs["trust_env"])

            async def wrapped(request):
                request.extensions["test_proxy"] = proxy_arg
                return await active_handler(request, proxy_arg) if handler else await active_handler(request)

            return make_client(transport=httpx.MockTransport(wrapped), **kwargs)

        with patch("app.main.httpx.AsyncClient", side_effect=make_upstream):
            await self.enterAsyncContext(app.router.lifespan_context(app))
        self.assertEqual(seen_proxies, expected_proxies)
        self.relay = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy-server:8000",
                headers={"x-goog-api-key": "local-test"},
            )
        )

    async def send(self):
        return await self.relay.post("/v1/interactions", json=self.payload)

    async def test_single_upstream_concurrency_and_key_replacement(self):
        results = await asyncio.gather(*(self.send() for _ in range(4)))
        self.assertTrue(all(r.json() == {"id": "test"} for r in results))
        self.assertEqual(len(self.requests), 4)
        for request in self.requests:
            self.assertEqual(str(request.url), "https://example.invalid/api/v1/interactions")
            self.assertEqual(request.headers["x-goog-api-key"], "upstream-test")
            self.assertEqual(json.loads(request.content), self.payload)
        replacement = self.directory / "new.txt"
        replacement.write_text("replacement")
        replacement.replace(self.key)
        await self.send()
        self.assertEqual(self.requests[-1].headers["x-goog-api-key"], "replacement")

    async def test_throttle_is_shared(self):
        self.response = httpx.Response(429, headers={"Retry-After": "45"}, json={"error": "slow down"})
        response = await self.send()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "45")
        self.assertEqual((await self.send()).status_code, 429)
        self.assertEqual(len(self.requests), 1)

    async def test_rejects_invalid_auth_and_unsupported_payloads_before_forwarding(self):
        bad_auth = await self.relay.post("/v1/interactions", headers={"x-goog-api-key": "wrong"}, json=self.payload)
        self.assertEqual(bad_auth.status_code, 401)
        for body in ({"store": True}, {"stream": True, "store": False}, {"store": False}):
            response = await self.relay.post("/v1/interactions", json=body)
            self.assertEqual(response.status_code, 400)
        self.key.write_text("")
        self.assertEqual((await self.send()).status_code, 503)
        self.assertFalse(self.requests)

    async def test_no_admin_database_or_extra_routes(self):
        for path in ("/v1/decisions", "/v1/chat/completions", "/v1/systemone", "/api/sections", "/proxy", "/docs"):
            self.assertEqual((await self.relay.post(path)).status_code, 404)
            self.assertEqual((await self.relay.get(path)).status_code, 404)
        self.assertEqual((await self.relay.get("/health")).status_code, 200)

    async def test_invalid_config_is_redacted(self):
        self.key.write_text("bad key\nsecond-key")
        with self.assertRaisesRegex(ValueError, "provider_key.txt") as error:
            self.real_loader(self.directory)
        self.assertNotIn("bad key", str(error.exception))


class TestMultiKeyStickyProxy(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events: list[tuple[str, str | None]] = []
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.key_file = self.directory / "provider_key.txt"
        self.proxy_file = self.directory / "proxy.txt"
        (self.directory / "relay_token.txt").write_text("local-test\n")
        self.enterContext(patch.dict(os.environ, PROVIDER_BASE_URL="https://example.invalid/api/v1/"))
        self.payload = {"model": "custom-model", "store": False, "input": "hello", "service_tier": "flex"}

    async def _boot(self, keys: list[str], proxies: list[str], handler):
        self.key_file.write_text("\n".join(keys) + "\n")
        self.proxy_file.write_text("\n".join(proxies) + ("\n" if proxies else ""))
        config = Settings.load(self.directory)
        self.enterContext(patch.object(Settings, "load", return_value=config))
        make_client = httpx.AsyncClient

        def make_upstream(**kwargs):
            proxy_arg = kwargs.pop("proxy", None)
            self.assertFalse(kwargs["trust_env"])

            async def wrapped(request):
                key = request.headers["x-goog-api-key"]
                self.events.append((key, proxy_arg))
                return await handler(request, key, proxy_arg)

            return make_client(transport=httpx.MockTransport(wrapped), **kwargs)

        with patch("app.main.httpx.AsyncClient", side_effect=make_upstream):
            await self.enterAsyncContext(app.router.lifespan_context(app))
        return await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy-server:8000",
                headers={"x-goog-api-key": "local-test"},
            )
        )

    async def test_1_to_1_sticky_proxies_and_balanced_keys(self):
        async def ok_handler(request, key, proxy):
            return httpx.Response(200, json={"key": key, "proxy": proxy})

        proxies = ["http://p1.invalid:8001", "http://p2.invalid:8002", "http://p3.invalid:8003"]
        keys = ["key-alpha", "key-beta", "key-gamma"]
        relay = await self._boot(keys, proxies, ok_handler)

        for _ in range(6):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)

        # Requests are evenly balanced across all 3 keys (2 each)
        counts = Counter(k for k, _ in self.events)
        self.assertEqual(counts, {"key-alpha": 2, "key-beta": 2, "key-gamma": 2})

        # Strictly 1 key per proxy, sticky across all requests
        initial_bindings = app.state.pool.bindings_snapshot()
        self.assertEqual(len(set(initial_bindings.values())), 3)
        for k, p in self.events:
            self.assertEqual(p, initial_bindings[k])

        # Remove key-alpha (friend's temporary key expired); surviving keys MUST stay on the same proxies!
        self.key_file.write_text("key-beta\nkey-gamma\n")
        for _ in range(4):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)

        updated_bindings = app.state.pool.bindings_snapshot()
        self.assertEqual(updated_bindings["key-beta"], initial_bindings["key-beta"])
        self.assertEqual(updated_bindings["key-gamma"], initial_bindings["key-gamma"])

        # Add a new friend key; it takes the newly freed proxy without disturbing existing keys
        self.key_file.write_text("key-beta\nkey-gamma\nkey-delta\n")
        res = await relay.post("/v1/interactions", json=self.payload)
        self.assertEqual(res.status_code, 200)
        final_bindings = app.state.pool.bindings_snapshot()
        self.assertEqual(final_bindings["key-beta"], initial_bindings["key-beta"])
        self.assertEqual(final_bindings["key-gamma"], initial_bindings["key-gamma"])
        self.assertEqual(final_bindings["key-delta"], initial_bindings["key-alpha"])

    async def test_more_keys_than_proxies_balances_proxies_evenly(self):
        async def ok_handler(request, key, proxy):
            return httpx.Response(200, json={"ok": True})

        proxies = ["http://p1.invalid:8001", "http://p2.invalid:8002"]
        keys = ["k1", "k2", "k3", "k4"]
        relay = await self._boot(keys, proxies, ok_handler)
        for _ in range(4):
            self.assertEqual((await relay.post("/v1/interactions", json=self.payload)).status_code, 200)

        bindings = app.state.pool.bindings_snapshot()
        proxy_load = Counter(bindings.values())
        self.assertEqual(proxy_load, {"http://p1.invalid:8001": 2, "http://p2.invalid:8002": 2})

    async def test_429_cooldown_per_key_and_failover(self):
        rate_limited = {"k1"}

        async def handler(request, key, proxy):
            if key in rate_limited:
                delay = "30" if key == "k1" else "15"
                return httpx.Response(429, headers={"Retry-After": delay}, json={"error": f"{key} limit"})
            return httpx.Response(200, json={"key": key})

        relay = await self._boot(
            ["k1", "k2"],
            ["http://p1.invalid:8001", "http://p2.invalid:8002"],
            handler,
        )
        # Send 2 requests so both k1 (429 -> failover to k2) and k2 are exercised regardless of hash order
        for _ in range(2):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["key"], "k2")

        # k1 is now in cooldown; subsequent calls go straight to k2 without touching k1
        self.events.clear()
        for _ in range(2):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)
        self.assertEqual(len(self.events), 2)
        self.assertTrue(all(k == "k2" for k, _ in self.events))

        # When k2 also hits 429, relay returns 429 with shortest remaining Retry-After (15s) and pauses
        rate_limited.add("k2")
        self.events.clear()
        res_limit = await relay.post("/v1/interactions", json=self.payload)
        self.assertEqual(res_limit.status_code, 429)
        self.assertEqual(res_limit.headers["retry-after"], "15")
        self.assertEqual((await relay.post("/v1/interactions", json=self.payload)).status_code, 429)
        self.assertEqual(len(self.events), 1)

    async def test_expired_friend_key_401_fails_over_and_recovers_on_replacement(self):
        async def handler(request, key, proxy):
            if key == "expired-key":
                return httpx.Response(401, json={"error": "revoked"})
            return httpx.Response(200, json={"key": key})

        relay = await self._boot(
            ["expired-key", "healthy-key"],
            ["http://p1.invalid:8001", "http://p2.invalid:8002"],
            handler,
        )
        # Send 2 calls so expired-key is hit at least once regardless of initial order
        for _ in range(2):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["key"], "healthy-key")

        # expired-key is quarantined; subsequent calls go directly to healthy-key
        self.events.clear()
        for _ in range(2):
            res2 = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res2.status_code, 200)
        self.assertEqual([k for k, _ in self.events], ["healthy-key", "healthy-key"])

        # Replacing expired-key with fresh-key puts fresh-key into rotation
        self.key_file.write_text("fresh-key\nhealthy-key\n")
        seen = set()
        for _ in range(4):
            r = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(r.status_code, 200)
            seen.add(r.json()["key"])
        self.assertEqual(seen, {"fresh-key", "healthy-key"})

    async def test_proxy_failure_does_not_reassign_or_fallback_direct(self):
        broken_proxy = "http://p1.invalid:8001"

        async def handler(request, key, proxy):
            if proxy == broken_proxy:
                raise httpx.ConnectError("proxy unreachable", request=request)
            return httpx.Response(200, json={"key": key, "proxy": proxy})

        relay = await self._boot(
            ["k1", "k2"],
            [broken_proxy, "http://p2.invalid:8002"],
            handler,
        )
        bindings_before = app.state.pool.bindings_snapshot()
        for _ in range(2):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["proxy"], "http://p2.invalid:8002")
        # Sticky affinity is preserved (no key migrated across proxies or fell back to direct)
        self.assertEqual(app.state.pool.bindings_snapshot(), bindings_before)

    async def test_503_from_one_slot_fails_over_to_other_healthy_key(self):
        failing_once = {"k1"}

        async def handler(request, key, proxy):
            if key in failing_once:
                failing_once.remove(key)
                return httpx.Response(503, json={"error": "overloaded"})
            return httpx.Response(200, json={"key": key, "proxy": proxy})

        relay = await self._boot(
            ["k1", "k2"],
            ["http://p1.invalid:8001", "http://p2.invalid:8002"],
            handler,
        )
        for _ in range(2):
            res = await relay.post("/v1/interactions", json=self.payload)
            self.assertEqual(res.status_code, 200)

    async def test_400_bad_key_and_geo_blocked_proxy_fail_over_and_forward_api_revision(self):
        seen_revisions = []

        async def handler(request, key, proxy):
            seen_revisions.append(request.headers.get("api-revision"))
            if key == "bad-key":
                return httpx.Response(
                    400,
                    json={"error": {"status": "INVALID_ARGUMENT", "message": "API key not valid."}},
                )
            if proxy == "http://geo.invalid:8002":
                return httpx.Response(
                    400,
                    json={"error": {"status": "FAILED_PRECONDITION", "message": "User location is not supported."}},
                )
            return httpx.Response(200, json={"key": key, "proxy": proxy})

        relay = await self._boot(
            ["bad-key", "geo-key", "good-key"],
            ["http://ok1.invalid:8001", "http://geo.invalid:8002", "http://ok3.invalid:8003"],
            handler,
        )
        for _ in range(3):
            res = await relay.post(
                "/v1/interactions",
                headers={"Api-Revision": "2026-05-20"},
                json=self.payload,
            )
            self.assertEqual(res.status_code, 200)
        self.assertTrue(all(rev == "2026-05-20" for rev in seen_revisions))

    async def test_400_payload_error_does_not_quarantine_keys(self):
        async def handler(request, key, proxy):
            return httpx.Response(
                400,
                json={"error": {"status": "INVALID_ARGUMENT", "message": "Unknown model name"}},
            )

        relay = await self._boot(
            ["k1", "k2"],
            ["http://p1.invalid:8001", "http://p2.invalid:8002"],
            handler,
        )
        res = await relay.post("/v1/interactions", json=self.payload)
        self.assertEqual(res.status_code, 400)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(app.state.error_counts["HTTP 400: INVALID_ARGUMENT: Unknown model name"], 1)

    async def test_v1beta_interactions_routing_and_failover(self):
        seen_urls = []

        async def handler(request, key, proxy):
            seen_urls.append((str(request.url), key, proxy))
            if key == "k1":
                return httpx.Response(429, headers={"Retry-After": "12"}, json={"error": "rate limit"})
            return httpx.Response(200, json={"id": "tts_ok", "status": "completed"})

        relay = await self._boot(
            ["k1", "k2"],
            ["http://p1.invalid:8001", "http://p2.invalid:8002"],
            handler,
        )
        tts_payload = {
            "model": "gemini-3.8-flash-tts",
            "store": False,
            "input": "سلام دنیا",
            "response_format": {"type": "audio"},
        }
        for _ in range(2):
            res = await relay.post("/v1beta/interactions", json=tts_payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["id"], "tts_ok")
        self.assertTrue(all(url == "https://example.invalid/api/v1beta/interactions" for url, _, _ in seen_urls))
        self.assertEqual(seen_urls[-1][1], "k2")
