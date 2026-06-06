"""Async integration test for the agent pipeline using a fake client."""

from __future__ import annotations

import asyncio

import numpy as np

from toxicity.agents.orchestrator import Orchestrator
from toxicity.config import EngineConfig
from toxicity.data.base import AsyncExchangeClient
from toxicity.types import Side, Trade


class FakeClient(AsyncExchangeClient[Trade]):
    """Yields a fixed deterministic burst of trades then stops."""

    name = "fake"

    def __init__(self, n: int) -> None:
        super().__init__(symbols=["BTCUSDT"])
        self._n = n

    async def _stream_impl(self):  # type: ignore[override]
        rng = np.random.default_rng(0)
        price = 50_000.0
        for i in range(self._n):
            price = max(1.0, price + rng.normal(0, 5))
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            yield Trade(
                timestamp=1_700_000_000_000 + i * 100,
                price=price,
                size=float(abs(rng.normal(1, 0.2)) + 0.1),
                side=side,
                symbol="BTCUSDT",
            )
            await asyncio.sleep(0)


async def test_pipeline_produces_snapshot() -> None:
    cfg = EngineConfig()
    orch = Orchestrator(cfg, [FakeClient(1200)])
    await orch.start()
    # Allow the pipeline to drain the burst.
    for _ in range(50):
        await asyncio.sleep(0.02)
        if orch.latest_snapshot is not None:
            break
    await orch.stop()
    snap = orch.latest_snapshot
    assert snap is not None
    assert 0.0 <= snap.toxicity_score <= 100.0
    assert orch.metrics.snapshot().get("data_trades_total", 0) > 0
