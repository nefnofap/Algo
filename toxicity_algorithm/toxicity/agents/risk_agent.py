"""Risk management agent.

Consumes toxicity snapshots, advances the trading circuit breaker, and emits a
trade directive (or a block) based on pre-trade checks. It is intentionally
conservative: any unmet gate yields ``AVOID_TRADING``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from toxicity.agents.base import Agent
from toxicity.config import RiskConfig
from toxicity.risk.circuit_breaker import TradingCircuitBreaker
from toxicity.risk.pre_trade import PreTradeRiskChecker
from toxicity.types import Recommendation, ToxicitySnapshot
from toxicity.utils.metrics import MetricsRegistry


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Risk agent output: the vetted directive plus context."""

    snapshot: ToxicitySnapshot
    recommendation: Recommendation
    suspended: bool
    reasons: tuple[str, ...]


class RiskAgent(Agent):
    """Gate toxicity snapshots through pre-trade risk + circuit breaker."""

    def __init__(
        self,
        config: RiskConfig,
        in_queue: asyncio.Queue[ToxicitySnapshot],
        out_queue: asyncio.Queue[RiskDecision],
        equity: float = 100_000.0,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__("risk", metrics)
        self._cfg = config
        self._in = in_queue
        self._out = out_queue
        self._checker = PreTradeRiskChecker(config)
        self._breaker = TradingCircuitBreaker(config)
        self._equity = equity
        self._daily_pnl_pct = 0.0

    def set_equity(self, equity: float) -> None:
        """Update tracked equity (e.g. from the execution venue)."""
        self._equity = equity

    def set_daily_pnl_pct(self, pct: float) -> None:
        """Update tracked daily PnL percentage."""
        self._daily_pnl_pct = pct

    async def run(self) -> None:
        """Gate each snapshot, emitting a :class:`RiskDecision`."""
        while self._running:
            try:
                snap = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            self._breaker.record_toxicity(snap.toxicity_score)
            suspended = self._breaker.step()

            decision = self._checker.check(
                equity=self._equity,
                price=1.0,  # notional sizing handled by execution; gate-only here
                toxicity_score=snap.toxicity_score,
                current_position_notional=0.0,
                intended_notional=0.0,
                daily_pnl_pct=self._daily_pnl_pct,
                suspended=suspended,
            )
            rec = snap.recommendation if decision.approved else Recommendation.AVOID_TRADING
            if not decision.approved:
                self._metrics.inc("risk_blocks_total")
            await self._out.put(
                RiskDecision(
                    snapshot=snap,
                    recommendation=rec,
                    suspended=suspended,
                    reasons=decision.reasons,
                )
            )
