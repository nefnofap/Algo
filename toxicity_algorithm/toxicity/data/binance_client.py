"""Binance USD-M futures client.

Streams the combined aggTrade feed for the configured symbols over WebSocket
and normalises each message into a :class:`Trade`. Binance tags aggressor side
via the ``m`` flag (``m=True`` => buyer is the *maker*, i.e. the aggressor sold),
so we get true side labelling without BVC.

``aiohttp`` is imported lazily inside :meth:`_stream_impl`; importing this
module never requires it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from toxicity.data.base import AsyncExchangeClient
from toxicity.types import Side, Trade

_WS_BASE = "wss://fstream.binance.com/stream?streams="


class BinanceClient(AsyncExchangeClient[Trade]):
    """Async Binance aggTrade -> Trade stream."""

    name = "binance"

    def _stream_url(self) -> str:
        streams = "/".join(f"{s.lower()}@aggTrade" for s in self.symbols)
        return f"{_WS_BASE}{streams}"

    @staticmethod
    def parse_agg_trade(payload: dict[str, Any]) -> Trade:
        """Parse a Binance combined-stream aggTrade message into a Trade.

        Args:
            payload: The outer combined-stream object ``{"stream":..,"data":..}``
                or a bare aggTrade ``data`` object.

        Returns:
            A normalised :class:`Trade`.
        """
        data = payload.get("data", payload)
        is_buyer_maker = bool(data["m"])
        # If the buyer is the maker, the aggressor is the seller.
        side = Side.SELL if is_buyer_maker else Side.BUY
        return Trade(
            timestamp=int(data["T"]),
            price=float(data["p"]),
            size=float(data["q"]),
            side=side,
            symbol=str(data["s"]),
        )

    async def _stream_impl(self) -> AsyncIterator[Trade]:  # pragma: no cover - live network
        import aiohttp

        url = self._stream_url()
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(url, heartbeat=15) as ws:
                self._log.info("connected", extra={"url": url})
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        import json

                        yield self.parse_agg_trade(json.loads(msg.data))
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        raise ConnectionError("binance websocket closed")
