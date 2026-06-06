"""Tests for exchange-client message parsing (no network)."""

from __future__ import annotations

from toxicity.data.binance_client import BinanceClient
from toxicity.data.bybit_client import BybitClient
from toxicity.data.hyperliquid_client import HyperliquidClient
from toxicity.types import Side


def test_binance_parse_buyer_maker_is_sell() -> None:
    msg = {"data": {"T": 1700, "p": "50000.5", "q": "0.3", "m": True, "s": "BTCUSDT"}}
    t = BinanceClient.parse_agg_trade(msg)
    assert t.side is Side.SELL
    assert t.price == 50000.5
    assert t.size == 0.3
    assert t.symbol == "BTCUSDT"


def test_binance_parse_buyer_taker_is_buy() -> None:
    msg = {"T": 1700, "p": "50000.5", "q": "0.3", "m": False, "s": "ETHUSDT"}
    t = BinanceClient.parse_agg_trade(msg)
    assert t.side is Side.BUY


def test_bybit_parse_trade_and_liquidation() -> None:
    trade = BybitClient.parse_trade(
        {"T": 1700, "p": "100.0", "v": "2.0", "S": "Buy", "s": "BTCUSDT"}
    )
    assert trade.side is Side.BUY and trade.size == 2.0
    liq = BybitClient.parse_liquidation(
        {"T": 1701, "p": "99.0", "v": "5.0", "S": "Sell", "s": "BTCUSDT"}
    )
    assert liq.side is Side.SELL and liq.price == 99.0


def test_hyperliquid_parse_funding() -> None:
    f = HyperliquidClient.parse_funding("BTC", {"funding": "0.0001"}, ts=1700)
    assert f.symbol == "BTC"
    assert f.rate == 0.0001
