"""API endpoint tests (FastAPI) + misc fallback/lifecycle coverage."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from toxicity.agents.base import Agent
from toxicity.agents.orchestrator import Orchestrator
from toxicity.config import EngineConfig, RiskConfig
from toxicity.features.pin import _log_factorial_fallback
from toxicity.risk.circuit_breaker import TradingCircuitBreaker

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def test_api_endpoints_warmup_and_metrics() -> None:
    orch = Orchestrator(EngineConfig(), clients=[])
    app = __import__("toxicity.api", fromlist=["create_app"]).create_app(orch)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    # Before any snapshot, /toxicity should report warming up (503).
    r = client.get("/toxicity")
    assert r.status_code == 503

    # Metrics endpoint renders Prometheus text.
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "# TYPE" in m.text or m.text.strip() == ""


def test_api_serves_snapshot_after_eval() -> None:
    from toxicity.engine import ToxicityEngine
    from toxicity.types import Side, Trade

    orch = Orchestrator(EngineConfig(), clients=[])
    # Inject a snapshot directly into the toxicity agent.
    engine = ToxicityEngine(EngineConfig())
    rng = np.random.default_rng(0)
    price = 50_000.0
    trades = []
    for i in range(400):
        price = max(1.0, price + rng.normal(0, 5))
        trades.append(Trade(timestamp=1_700_000_000_000 + i, price=price,
                             size=1.0, side=Side.BUY, symbol="BTCUSDT"))
    orch.toxicity_agent._latest = engine.evaluate(trades)

    app = __import__("toxicity.api", fromlist=["create_app"]).create_app(orch)
    client = TestClient(app)
    r = client.get("/toxicity")
    assert r.status_code == 200
    assert "toxicity_score" in r.json()


# --- PIN fallback log-factorial --------------------------------------------
def test_log_factorial_fallback_matches_math() -> None:
    import math

    out = _log_factorial_fallback(np.array([0.0, 1.0, 5.0]))
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(math.log(120.0))


# --- circuit breaker API-error trip + reset --------------------------------
def test_circuit_breaker_api_error_storm_and_reset() -> None:
    cb = TradingCircuitBreaker(RiskConfig(api_error_limit=3), suspend_steps=4)
    for _ in range(3):
        cb.record_api_error()
    assert cb.step() is True
    assert cb.last_trip_reason == "api_error_storm"
    cb.reset()
    assert not cb.suspended
    assert cb.last_trip_reason is None


# --- base agent lifecycle ---------------------------------------------------
async def test_agent_start_idempotent_and_stop() -> None:
    ticks = {"n": 0}

    class _Ticker(Agent):
        def __init__(self) -> None:
            super().__init__("ticker")

        async def run(self) -> None:
            while self._running:
                ticks["n"] += 1
                await asyncio.sleep(0.005)

    agent = _Ticker()
    t1 = agent.start()
    t2 = agent.start()  # idempotent: same task
    assert t1 is t2
    await asyncio.sleep(0.02)
    await agent.stop()
    assert ticks["n"] > 0
