"""Unit coverage for monitoring/risk agents, alerts, config validation, types."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from toxicity.agents.monitoring_agent import MonitoringAgent
from toxicity.agents.risk_agent import RiskAgent, RiskDecision
from toxicity.config import CompositeWeights, EngineConfig, ThresholdConfig
from toxicity.types import (
    Quote,
    Recommendation,
    ToxicityComponents,
    ToxicityLevel,
    ToxicitySnapshot,
)
from toxicity.utils.alerts import Alert, AlertManager, LogSink, Severity


def _snapshot(score: float, *, anomaly: bool = False) -> ToxicitySnapshot:
    comps = ToxicityComponents(
        vpin=0.1, vpin_z=1.0, fti=score, ofi=0.2, pin=0.3,
        cvd_divergence=0.0, funding_z=0.0, liquidation_cascade=0.0, large_order=0.0,
    )
    return ToxicitySnapshot(
        timestamp=1_700_000_000_000,
        symbol="BTCUSDT",
        toxicity_score=score,
        toxicity_level=ToxicityLevel.from_score(score),
        recommendation=Recommendation.AVOID_TRADING if score >= 80 else Recommendation.HOLD,
        threshold=75.0,
        is_anomaly=anomaly,
        components=comps,
    )


# --- types ------------------------------------------------------------------
def test_toxicity_level_bands() -> None:
    assert ToxicityLevel.from_score(10) is ToxicityLevel.LOW
    assert ToxicityLevel.from_score(45) is ToxicityLevel.MODERATE
    assert ToxicityLevel.from_score(65) is ToxicityLevel.HIGH
    assert ToxicityLevel.from_score(85) is ToxicityLevel.EXTREME


def test_quote_properties() -> None:
    q = Quote(timestamp=1, bid=100.0, ask=102.0)
    assert q.mid == 101.0
    assert q.spread == 2.0
    assert q.relative_spread == pytest.approx(2.0 / 101.0)
    assert Quote(timestamp=1, bid=0.0, ask=0.0).relative_spread == 0.0


# --- config validation ------------------------------------------------------
def test_weights_zero_sum_rejected() -> None:
    with pytest.raises(ValidationError):
        CompositeWeights(
            vpin=0, fti=0, ofi=0, pin=0, cvd=0, funding=0, cascade=0, large_order=0
        )


def test_threshold_ordering_enforced() -> None:
    with pytest.raises(ValidationError):
        ThresholdConfig(base=90, floor=95, ceiling=99)  # floor > base


def test_engine_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOX_SYMBOL", "ETHUSDT")
    assert EngineConfig.from_env().symbol == "ETHUSDT"


# --- alerts -----------------------------------------------------------------
async def test_alert_manager_dedup() -> None:
    class CountingSink:
        def __init__(self) -> None:
            self.count = 0

        async def emit(self, alert: Alert) -> None:
            self.count += 1

    sink = CountingSink()
    mgr = AlertManager(sinks=[sink], dedup_window=2)
    a = Alert(Severity.INFO, "same", "body", "BTC")
    await mgr.send(a)
    await mgr.send(a)  # suppressed
    await mgr.send(a)  # suppressed
    assert sink.count == 1
    await mgr.send(Alert(Severity.INFO, "different", "b", "BTC"))
    assert sink.count == 2


async def test_log_sink_and_add_sink() -> None:
    mgr = AlertManager()  # defaults to LogSink
    mgr.add_sink(LogSink())
    await mgr.send(Alert(Severity.WARNING, "t", "b", "BTC"))


# --- monitoring agent -------------------------------------------------------
async def test_monitoring_handles_extreme_and_anomaly_and_suspension() -> None:
    q: asyncio.Queue[RiskDecision] = asyncio.Queue()
    mon = MonitoringAgent(q)
    # Extreme toxicity + anomaly + first-time suspension all fire alerts.
    dec = RiskDecision(
        snapshot=_snapshot(92.0, anomaly=True),
        recommendation=Recommendation.AVOID_TRADING,
        suspended=True,
        reasons=("toxicity_persistence",),
    )
    await mon._handle(dec)
    assert mon.decisions_seen == 1
    assert mon.blocks == 1
    assert mon.anomalies == 1
    # A benign follow-up should not increment blocks/anomalies.
    await mon._handle(
        RiskDecision(
            snapshot=_snapshot(10.0),
            recommendation=Recommendation.HOLD,
            suspended=False,
            reasons=(),
        )
    )
    assert mon.blocks == 1


# --- risk agent gating ------------------------------------------------------
async def test_risk_agent_blocks_on_daily_loss() -> None:
    cfg = EngineConfig()
    qin: asyncio.Queue[ToxicitySnapshot] = asyncio.Queue()
    qout: asyncio.Queue[RiskDecision] = asyncio.Queue()
    agent = RiskAgent(cfg.risk, qin, qout, equity=100_000)
    agent.set_daily_pnl_pct(-10.0)  # beyond the 5% kill
    agent._running = True
    await qin.put(_snapshot(10.0))
    task = asyncio.create_task(agent.run())
    decision = await asyncio.wait_for(qout.get(), timeout=2.0)
    agent._running = False
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert decision.recommendation is Recommendation.AVOID_TRADING
    assert "daily_loss" in decision.reasons


def test_risk_agent_set_equity() -> None:
    cfg = EngineConfig()
    agent = RiskAgent(cfg.risk, asyncio.Queue(), asyncio.Queue())
    agent.set_equity(250_000)
    assert agent._equity == 250_000
