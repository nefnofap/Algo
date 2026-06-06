"""Monitoring agent.

Terminal sink of the pipeline. Logs each risk decision as structured JSON,
fires alerts on high-toxicity / anomaly / suspension transitions, and keeps a
small rolling performance summary the API can surface.
"""

from __future__ import annotations

import asyncio

from toxicity.agents.base import Agent
from toxicity.agents.risk_agent import RiskDecision
from toxicity.types import Recommendation, ToxicityLevel
from toxicity.utils.alerts import Alert, AlertManager, Severity
from toxicity.utils.metrics import MetricsRegistry


class MonitoringAgent(Agent):
    """Consumes risk decisions; logs, alerts, and tallies."""

    def __init__(
        self,
        in_queue: asyncio.Queue[RiskDecision],
        alerts: AlertManager | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__("monitoring", metrics)
        self._in = in_queue
        self._alerts = alerts or AlertManager()
        self._was_suspended = False
        self.decisions_seen = 0
        self.blocks = 0
        self.anomalies = 0

    async def run(self) -> None:
        """Process risk decisions until stopped."""
        while self._running:
            try:
                decision = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            await self._handle(decision)

    async def _handle(self, decision: RiskDecision) -> None:
        snap = decision.snapshot
        self.decisions_seen += 1
        if decision.recommendation is Recommendation.AVOID_TRADING:
            self.blocks += 1
        if snap.is_anomaly:
            self.anomalies += 1

        self._log.info(
            "decision",
            extra={
                "symbol": snap.symbol,
                "ti": round(snap.toxicity_score, 2),
                "level": snap.toxicity_level.value,
                "rec": decision.recommendation.value,
                "suspended": decision.suspended,
                "reasons": list(decision.reasons),
            },
        )

        if snap.toxicity_level is ToxicityLevel.EXTREME:
            await self._alerts.send(
                Alert(
                    severity=Severity.CRITICAL,
                    title=f"Toxicity EXTREME {snap.toxicity_score:.0f}/100",
                    body=f"{snap.symbol}: {decision.recommendation.value}",
                    symbol=snap.symbol,
                )
            )
        if snap.is_anomaly:
            await self._alerts.send(
                Alert(
                    severity=Severity.WARNING,
                    title="Toxicity anomaly detected",
                    body=f"{snap.symbol}: TI={snap.toxicity_score:.1f}",
                    symbol=snap.symbol,
                )
            )
        if decision.suspended and not self._was_suspended:
            await self._alerts.send(
                Alert(
                    severity=Severity.CRITICAL,
                    title="Trading suspended (circuit breaker)",
                    body=f"{snap.symbol}: reasons={list(decision.reasons)}",
                    symbol=snap.symbol,
                )
            )
        self._was_suspended = decision.suspended
