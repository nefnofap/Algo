"""Deployable ASGI server entrypoint.

Builds a FastAPI application that owns the agent-pipeline lifecycle: the
orchestrator starts when the web server boots and stops cleanly on shutdown.
This is what the Docker image runs::

    uvicorn toxicity.server:app --host 0.0.0.0 --port 8000

Configuration is environment-driven (see ``.env.example``):

    TOX_SYMBOL     instrument to analyse           (default: BTCUSDT)
    TOX_EXCHANGE   binance | bybit                 (default: binance)
    TOX_EQUITY     starting equity for risk sizing (default: 100000)

Heavy/optional services (Redis, Postgres) are *not* required to boot; their
URLs are read from the environment and logged, and integration points are
clearly marked for when you wire persistence in.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator
from typing import Any

from toxicity.agents.orchestrator import Orchestrator
from toxicity.config import EngineConfig
from toxicity.data.base import AsyncExchangeClient
from toxicity.types import Trade
from toxicity.utils.logger import get_logger

_log = get_logger("server")


def _build_clients(symbol: str, exchange: str) -> list[AsyncExchangeClient[Trade]]:
    """Construct exchange clients for the requested venue."""
    exchange = exchange.lower()
    if exchange == "bybit":
        from toxicity.data.bybit_client import BybitClient

        return [BybitClient(symbols=[symbol])]
    from toxicity.data.binance_client import BinanceClient

    return [BinanceClient(symbols=[symbol])]


def build_orchestrator() -> Orchestrator:
    """Build an orchestrator from environment configuration."""
    symbol = os.environ.get("TOX_SYMBOL", "BTCUSDT")
    exchange = os.environ.get("TOX_EXCHANGE", "binance")
    equity = float(os.environ.get("TOX_EQUITY", "100000"))
    config = EngineConfig(symbol=symbol)
    clients = _build_clients(symbol, exchange)
    _log.info(
        "building orchestrator",
        extra={
            "symbol": symbol,
            "exchange": exchange,
            "equity": equity,
            "redis_url": os.environ.get("REDIS_URL", "<unset>"),
            "database_url": "<set>" if os.environ.get("DATABASE_URL") else "<unset>",
        },
    )
    return Orchestrator(config, clients, equity=equity)


def create_server_app() -> Any:
    """Create a FastAPI app that manages the orchestrator lifecycle.

    Returns:
        A FastAPI application; importing this requires the ``[live]`` extra.
    """
    from toxicity.api import create_app

    orchestrator = build_orchestrator()

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        _log.info("server startup: launching pipeline")
        await orchestrator.start()
        try:
            yield
        finally:
            _log.info("server shutdown: stopping pipeline")
            await orchestrator.stop()

    return create_app(orchestrator, lifespan=_lifespan)


# Module-level ASGI app for ``uvicorn toxicity.server:app``. Construction is
# deferred behind a guard so importing the module without FastAPI (e.g. during
# unit tests of unrelated code) does not explode.
app: Any
try:  # pragma: no cover - exercised only in a deployed/live environment
    import fastapi  # noqa: F401

    app = create_server_app()
except ImportError:  # pragma: no cover - FastAPI not installed
    app = None
