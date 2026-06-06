"""Data ingestion agent.

Consumes one or more exchange client streams and forwards normalised trades to
an output queue, also writing them into the shared cache. Fault tolerance lives
in the underlying :class:`AsyncExchangeClient` (reconnect/backoff/breaker); this
agent adds fan-in across multiple clients.
"""

from __future__ import annotations

import asyncio

from toxicity.agents.base import Agent
from toxicity.data.base import AsyncExchangeClient
from toxicity.data.cache import MarketDataCache
from toxicity.types import Trade
from toxicity.utils.metrics import MetricsRegistry


class DataAgent(Agent):
    """Fan-in trades from N exchange clients into a queue + cache."""

    def __init__(
        self,
        clients: list[AsyncExchangeClient[Trade]],
        out_queue: asyncio.Queue[Trade],
        cache: MarketDataCache,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__("data", metrics)
        self._clients = clients
        self._out = out_queue
        self._cache = cache

    async def _pump(self, client: AsyncExchangeClient[Trade]) -> None:
        async for trade in client.stream():
            if not self._running:
                break
            self._cache.add_trade(trade)
            self._metrics.inc("data_trades_total")
            await self._out.put(trade)

    async def run(self) -> None:
        """Pump every client concurrently until stopped."""
        await asyncio.gather(*(self._pump(c) for c in self._clients))
