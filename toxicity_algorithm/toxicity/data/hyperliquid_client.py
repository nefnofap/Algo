"""Hyperliquid client.

Hyperliquid exposes funding, open interest, and trades via a REST/WS hybrid.
This client focuses on funding + open-interest snapshots (REST poll) which feed
the funding-z and liquidation-cascade features. The poll cadence respects the
shared rate limiter.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from toxicity.data.base import AsyncExchangeClient
from toxicity.types import Funding

_INFO_URL = "https://api.hyperliquid.xyz/info"


class HyperliquidClient(AsyncExchangeClient[Funding]):
    """Polls Hyperliquid funding context and yields Funding observations."""

    name = "hyperliquid"

    def __init__(self, *, poll_interval: float = 30.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._poll_interval = poll_interval

    @staticmethod
    def parse_funding(symbol: str, ctx: dict[str, Any], ts: int) -> Funding:
        """Parse a Hyperliquid asset context into a Funding observation."""
        return Funding(timestamp=ts, rate=float(ctx.get("funding", 0.0)), symbol=symbol)

    async def _fetch_meta(self, session: Any) -> Any:  # pragma: no cover - live network
        async def _do() -> Any:
            async with session.post(_INFO_URL, json={"type": "metaAndAssetCtxs"}) as resp:
                resp.raise_for_status()
                return await resp.json()

        return await self._guarded(_do)

    async def _stream_impl(self) -> AsyncIterator[Funding]:  # pragma: no cover - live network
        import time

        import aiohttp

        wanted = {s.upper() for s in self.symbols}
        async with aiohttp.ClientSession() as session:
            while not self._stop.is_set():
                payload = await self._fetch_meta(session)
                universe = payload[0]["universe"]
                contexts = payload[1]
                now = int(time.time() * 1000)
                for asset, ctx in zip(universe, contexts, strict=False):
                    name = str(asset.get("name", "")).upper()
                    if not wanted or name in wanted:
                        yield self.parse_funding(name, ctx, now)
                await asyncio.sleep(self._poll_interval)
