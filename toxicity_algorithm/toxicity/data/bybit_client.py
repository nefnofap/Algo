"""Bybit v5 linear-perp client.

Streams public trade and liquidation topics. Bybit's ``publicTrade`` carries an
explicit side (``"Buy"``/``"Sell"``); ``allLiquidation`` carries forced-exit
prints used by the liquidation-cascade feature.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from toxicity.data.base import AsyncExchangeClient
from toxicity.types import Liquidation, Side, Trade

_WS_LINEAR = "wss://stream.bybit.com/v5/public/linear"


class BybitClient(AsyncExchangeClient[Trade]):
    """Async Bybit publicTrade -> Trade stream (with liquidation parsing)."""

    name = "bybit"

    @staticmethod
    def _side(raw: str) -> Side:
        return Side.BUY if raw.lower() == "buy" else Side.SELL

    @classmethod
    def parse_trade(cls, item: dict[str, Any]) -> Trade:
        """Parse one Bybit publicTrade entry into a Trade."""
        return Trade(
            timestamp=int(item["T"]),
            price=float(item["p"]),
            size=float(item["v"]),
            side=cls._side(str(item["S"])),
            symbol=str(item["s"]),
        )

    @classmethod
    def parse_liquidation(cls, item: dict[str, Any]) -> Liquidation:
        """Parse one Bybit liquidation entry into a Liquidation."""
        return Liquidation(
            timestamp=int(item["T"]),
            price=float(item["p"]),
            size=float(item["v"]),
            side=cls._side(str(item["S"])),
            symbol=str(item["s"]),
        )

    def _subscribe_args(self) -> list[str]:
        return [f"publicTrade.{s}" for s in self.symbols]

    async def _stream_impl(self) -> AsyncIterator[Trade]:  # pragma: no cover - live network
        import json

        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(_WS_LINEAR, heartbeat=20) as ws:
                await ws.send_json({"op": "subscribe", "args": self._subscribe_args()})
                self._log.info("connected", extra={"topics": self._subscribe_args()})
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        topic = payload.get("topic", "")
                        if topic.startswith("publicTrade"):
                            for item in payload.get("data", []):
                                yield self.parse_trade(item)
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        raise ConnectionError("bybit websocket closed")
