"""In-process WebSocket relay tests for v1beta Gemini Live API forwarding and failover."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from app.config import Settings
from app.main import app
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Headers
from websockets.http11 import Response as WsResponse


class _FakeUpstreamWS:
    """Minimal in-memory upstream WebSocket connection matching websockets.ClientConnection."""

    def __init__(self, script):
        self.script = script
        self.sent: list[str | bytes] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | bytes | BaseException] = asyncio.Queue()
        self._responder_task: asyncio.Task | None = None

    async def send(self, data: str | bytes) -> None:
        self.sent.append(data)
        await self.script(self, data)

    async def recv(self) -> str | bytes:
        item = await self._incoming.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def __aiter__(self):
        return self

    async def __anext__(self) -> str | bytes:
        item = await self._incoming.get()
        if isinstance(item, StopAsyncIteration):
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(StopAsyncIteration())

    async def push(self, data: str | bytes) -> None:
        await self._incoming.put(data)

    async def fail(self, exc: BaseException) -> None:
        await self._incoming.put(exc)


class TestLiveWebSocketRelay(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.key_file = self.directory / "provider_key.txt"
        self.proxy_file = self.directory / "proxy.txt"
        (self.directory / "relay_token.txt").write_text("local-test\n")
        self.enterContext(patch.dict(os.environ, PROVIDER_BASE_URL="https://generativelanguage.googleapis.com"))
        self.ws_path = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

    def _boot_sync(self, keys: list[str], proxies: list[str], connect_factory):
        self.key_file.write_text("\n".join(keys) + "\n")
        self.proxy_file.write_text("\n".join(proxies) + ("\n" if proxies else ""))
        config = Settings.load(self.directory)
        self.assertEqual(
            config.ws_live_url,
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        )
        self.enterContext(patch.object(Settings, "load", return_value=config))
        make_client = httpx.AsyncClient

        def make_upstream(**kw):
            kw.pop("proxy", None)
            return make_client(transport=httpx.MockTransport(lambda _r: httpx.Response(200)), **kw)

        self.enterContext(patch("app.main.httpx.AsyncClient", side_effect=make_upstream))
        self.enterContext(patch("app.router_live.websockets_connect", side_effect=connect_factory))
        return TestClient(app)

    async def test_rejects_bad_relay_token(self):
        called = []

        def fake_connect(*args, **kwargs):
            called.append(args)
            raise AssertionError("Should not connect upstream on invalid token")

        with (
            self._boot_sync(["k1"], [], fake_connect) as client,
            self.assertRaises(WebSocketDisconnect),
            client.websocket_connect(self.ws_path, headers={"x-goog-api-key": "wrong"}),
        ):
            pass
        self.assertFalse(called)

    async def test_ws_failover_on_429_and_1008_and_sticky_proxy_relay(self):
        attempts: list[tuple[str, str | None]] = []

        def make_script(key: str):
            async def script(ws: _FakeUpstreamWS, data: str | bytes):
                msg = json.loads(data)
                if "setup" in msg:
                    if key == "bad-1008":
                        await ws.fail(ConnectionClosedError(Close(1008, "API key expired"), None))
                    else:
                        await ws.push(json.dumps({"setupComplete": {"sessionId": f"sess-{key}"}}))
                elif "client_content" in msg:
                    await ws.push(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": "AAAA"}}]}, "turnComplete": True}}))
                    await ws.close()

            return script

        async def fake_connect(uri, *, additional_headers=None, proxy=None, **kwargs):
            key = (additional_headers or {})["x-goog-api-key"]
            attempts.append((key, proxy))
            if key == "rate-429":
                resp = WsResponse(
                    429,
                    "Too Many Requests",
                    Headers([("Retry-After", "17")]),
                    b'{"error":{"message":"Quota exceeded"}}',
                )
                raise InvalidStatus(resp)
            return _FakeUpstreamWS(make_script(key))

        proxies = ["socks5h://p1.invalid:1080", "socks5h://p2.invalid:1080", "socks5h://p3.invalid:1080"]
        with self._boot_sync(["rate-429", "bad-1008", "good-key"], proxies, fake_connect) as client:
            bindings = app.state.pool.bindings_snapshot()
            with client.websocket_connect(self.ws_path, headers={"x-goog-api-key": "local-test"}) as ws:
                ws.send_text(json.dumps({"setup": {"model": "models/gemini-4-live"}}))
                setup_resp = json.loads(ws.receive_text())
                self.assertEqual(setup_resp["setupComplete"]["sessionId"], "sess-good-key")
                ws.send_text(json.dumps({"client_content": {"turns": [{"role": "user", "parts": [{"text": "سلام"}]}], "turn_complete": True}}))
                turn_resp = json.loads(ws.receive_text())
                self.assertTrue(turn_resp["serverContent"]["turnComplete"])

            # Verify every key tried used its exact sticky proxy
            self.assertTrue(attempts)
            for k, p in attempts:
                self.assertEqual(p, bindings[k])
            self.assertEqual(attempts[-1][0], "good-key")
            # Slot must be released once WS closes
            self.assertEqual(app.state.pool._slots["good-key"].inflight, 0)
            # Subsequent call skips rate-limited and quarantined keys and goes straight to good-key
            attempts.clear()
            with client.websocket_connect(self.ws_path, headers={"x-goog-api-key": "local-test"}) as ws:
                ws.send_text(json.dumps({"setup": {"model": "models/gemini-4-live"}}))
                setup_resp = json.loads(ws.receive_text())
                self.assertEqual(setup_resp["setupComplete"]["sessionId"], "sess-good-key")
            self.assertEqual(attempts, [("good-key", bindings["good-key"])])

    async def test_all_keys_rate_limited_closes_with_1013_retry_after(self):
        async def fake_connect(uri, *, additional_headers=None, proxy=None, **kwargs):
            resp = WsResponse(429, "Too Many Requests", Headers([("Retry-After", "23")]), b"{}")
            raise InvalidStatus(resp)

        with (
            self._boot_sync(["k1"], ["http://p1.invalid:8001"], fake_connect) as client,
            client.websocket_connect(self.ws_path, headers={"x-goog-api-key": "local-test"}) as ws,
        ):
            ws.send_text(json.dumps({"setup": {"model": "models/gemini-4-live"}}))
            with self.assertRaises(WebSocketDisconnect) as ctx:
                ws.receive_text()
            self.assertEqual(ctx.exception.code, 1013)
            self.assertIn("retry_after=23", ctx.exception.reason)
