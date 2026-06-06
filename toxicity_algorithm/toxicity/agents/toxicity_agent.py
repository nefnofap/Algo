"""Toxicity detection agent.

Wraps the deterministic :class:`ToxicityEngine`. Pulls evaluation windows,
computes snapshots, publishes them to the output queue, and retains the latest
snapshot for the API/dashboard to read.
"""

from __future__ import annotations

import asyncio

from toxicity.agents.base import Agent
from toxicity.engine import ToxicityEngine
from toxicity.exceptions import InsufficientDataError
from toxicity.types import ToxicitySnapshot, Trade
from toxicity.utils.metrics import MetricsRegistry


class ToxicityAgent(Agent):
    """Evaluate toxicity windows into snapshots."""

    def __init__(
        self,
        engine: ToxicityEngine,
        in_queue: asyncio.Queue[list[Trade]],
        out_queue: asyncio.Queue[ToxicitySnapshot],
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__("toxicity", metrics)
        self._engine = engine
        self._in = in_queue
        self._out = out_queue
        self._latest: ToxicitySnapshot | None = None

    @property
    def latest(self) -> ToxicitySnapshot | None:
        """Most recent snapshot, or ``None`` before the first evaluation."""
        return self._latest

    async def run(self) -> None:
        """Evaluate each incoming window into a snapshot."""
        import time

        while self._running:
            try:
                window = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            start = time.perf_counter()
            try:
                snapshot = self._engine.evaluate(window)
            except InsufficientDataError:
                continue
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._metrics.observe("toxicity_eval_latency_ms", elapsed_ms)
            self._metrics.set_gauge("toxicity_score", snapshot.toxicity_score)
            self._latest = snapshot
            await self._out.put(snapshot)
