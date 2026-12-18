"""Private, database-free relay for one Interactions-compatible provider."""

import logging
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI

from app.config import Settings
from app.pool import KeyProxyPool
from app.router_interactions import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("proxy_server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = Settings.load()
    proxy_targets: tuple[str | None, ...] = config.proxy_urls or (None,)
    clients_by_proxy: dict[str | None, httpx.AsyncClient] = {}

    # Each outbound proxy owns an isolated connection pool, pinned until restart.
    async with AsyncExitStack() as stack:
        for proxy_url in proxy_targets:
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url=config.base_url,
                    proxy=proxy_url,
                    timeout=httpx.Timeout(600, connect=15),
                    trust_env=False,
                    follow_redirects=False,
                )
            )
            clients_by_proxy[proxy_url] = client

        app.state.config = config
        app.state.error_counts = Counter()
        app.state.pool = KeyProxyPool(clients_by_proxy, initial_keys=config.provider_keys())
        logger.info("Relay ready: target=%s proxies=%d", config.base_url, len(clients_by_proxy))
        yield


app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)
app.include_router(router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
