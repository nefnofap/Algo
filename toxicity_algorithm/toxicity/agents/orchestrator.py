"""Orchestrator: wires the agents into a pipeline and manages lifecycle.

    DataAgent -> q_trades -> FeatureAgent -> q_windows -> ToxicityAgent
        -> q_snapshots -> RiskAgent -> q_decisions -> MonitoringAgent

Provides a single ``start``/``stop`` surface and exposes the latest snapshot for
the API layer.
"""

from __future__ import annotations

import asyncio

from toxicity.agents.data_agent import DataAgent
from toxicity.agents.feature_agent import FeatureAgent
from toxicity.agents.monitoring_agent import MonitoringAgent
from toxicity.agents.risk_agent import RiskAgent, RiskDecision
from toxicity.agents.toxicity_agent import ToxicityAgent
from toxicity.config import EngineConfig
from toxicity.data.base import AsyncExchangeClient
from toxicity.data.cache import MarketDataCache
from toxicity.engine import ToxicityEngine
from toxicity.types import ToxicitySnapshot, Trade
from toxicity.utils.alerts import AlertManager
from toxicity.utils.logger import get_logger
from toxicity.utils.metrics import MetricsRegistry


class Orchestrator:
    """Builds and runs the full agent pipeline."""

    def __init__(
        self,
        config: EngineConfig,
        clients: list[AsyncExchangeClient[Trade]],
        *,
        equity: float = 100_000.0,
        alerts: AlertManager | None = None,
        queue_maxsize: int = 10_000,
    ) -> None:
        self.config = config
        self.metrics = MetricsRegistry()
        self.cache = MarketDataCache(capacity=config.history_size)
        self.engine = ToxicityEngine(config)
        self._log = get_logger("orchestrator")

        self._q_trades: asyncio.Queue[Trade] = asyncio.Queue(maxsize=queue_maxsize)
        self._q_windows: asyncio.Queue[list[Trade]] = asyncio.Queue(maxsize=queue_maxsize)
        self._q_snaps: asyncio.Queue[ToxicitySnapshot] = asyncio.Queue(maxsize=queue_maxsize)
        self._q_decisions: asyncio.Queue[RiskDecision] = asyncio.Queue(maxsize=queue_maxsize)

        self.data_agent = DataAgent(clients, self._q_trades, self.cache, self.metrics)
        self.feature_agent = FeatureAgent(
            self._q_trades, self._q_windows, self.cache, config.symbol, metrics=self.metrics
        )
        self.toxicity_agent = ToxicityAgent(
            self.engine, self._q_windows, self._q_snaps, self.metrics
        )
        self.risk_agent = RiskAgent(
            config.risk, self._q_snaps, self._q_decisions, equity, self.metrics
        )
        self.monitoring_agent = MonitoringAgent(self._q_decisions, alerts, self.metrics)

        self._agents = [
            self.data_agent,
            self.feature_agent,
            self.toxicity_agent,
            self.risk_agent,
            self.monitoring_agent,
        ]

    @property
    def latest_snapshot(self) -> ToxicitySnapshot | None:
        """Latest toxicity snapshot, for API/dashboard reads."""
        return self.toxicity_agent.latest

    async def start(self) -> None:
        """Start all agents."""
        self._log.info("orchestrator starting", extra={"agents": len(self._agents)})
        for agent in self._agents:
            agent.start()

    async def run_forever(self) -> None:
        """Start agents and block until cancelled."""
        await self.start()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Stop all clients and agents in reverse order."""
        for client in self.data_agent._clients:
            client.stop()
        for agent in reversed(self._agents):
            await agent.stop()
        self._log.info("orchestrator stopped")
