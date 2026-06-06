"""Tests for the deployable server entrypoint (no network)."""

from __future__ import annotations

import pytest

from toxicity.agents.orchestrator import Orchestrator

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import toxicity.server as server  # noqa: E402


def test_build_clients_selects_venue() -> None:
    from toxicity.data.binance_client import BinanceClient
    from toxicity.data.bybit_client import BybitClient

    assert isinstance(server._build_clients("BTCUSDT", "binance")[0], BinanceClient)
    assert isinstance(server._build_clients("BTCUSDT", "bybit")[0], BybitClient)
    # Unknown venue falls back to Binance.
    assert isinstance(server._build_clients("BTCUSDT", "unknown")[0], BinanceClient)


def test_build_orchestrator_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOX_SYMBOL", "ETHUSDT")
    monkeypatch.setenv("TOX_EXCHANGE", "bybit")
    monkeypatch.setenv("TOX_EQUITY", "250000")
    orch = server.build_orchestrator()
    assert isinstance(orch, Orchestrator)
    assert orch.config.symbol == "ETHUSDT"


def test_server_app_lifespan_and_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Avoid any network: run with zero exchange clients.
    monkeypatch.setattr(server, "_build_clients", lambda symbol, exchange: [])
    app = server.create_server_app()
    # Entering the TestClient context runs the lifespan (pipeline start/stop).
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        # No data has flowed yet, so the snapshot endpoint reports warming up.
        assert client.get("/toxicity").status_code == 503
        assert client.get("/metrics").status_code == 200
