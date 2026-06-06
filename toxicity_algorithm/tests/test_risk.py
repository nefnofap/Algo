"""Tests for the risk engine: pre-trade, post-trade, circuit breaker."""

from __future__ import annotations

from toxicity.config import RiskConfig
from toxicity.risk.circuit_breaker import TradingCircuitBreaker
from toxicity.risk.post_trade import PostTradeManager
from toxicity.risk.pre_trade import PreTradeRiskChecker
from toxicity.types import Side


# --- pre-trade --------------------------------------------------------------
def test_pre_trade_blocks_high_toxicity() -> None:
    checker = PreTradeRiskChecker(RiskConfig(toxicity_block=80))
    d = checker.check(
        equity=100_000, price=50_000, toxicity_score=85,
        current_position_notional=0, intended_notional=1000,
        daily_pnl_pct=0.0, suspended=False,
    )
    assert not d.approved
    assert "toxicity" in d.reasons


def test_pre_trade_blocks_daily_loss() -> None:
    checker = PreTradeRiskChecker(RiskConfig(max_daily_loss_pct=5))
    d = checker.check(
        equity=100_000, price=50_000, toxicity_score=10,
        current_position_notional=0, intended_notional=1000,
        daily_pnl_pct=-6.0, suspended=False,
    )
    assert "daily_loss" in d.reasons


def test_pre_trade_position_and_leverage_limits() -> None:
    checker = PreTradeRiskChecker(RiskConfig(max_position_pct=10, max_leverage=3))
    d = checker.check(
        equity=100_000, price=50_000, toxicity_score=10,
        current_position_notional=0, intended_notional=50_000,  # 50% > 10% cap
        daily_pnl_pct=0.0, suspended=False,
    )
    assert "position_limit" in d.reasons


def test_pre_trade_clean_approve_and_status() -> None:
    checker = PreTradeRiskChecker(RiskConfig())
    d = checker.check(
        equity=100_000, price=50_000, toxicity_score=10,
        current_position_notional=0, intended_notional=1000,
        daily_pnl_pct=1.0, suspended=False,
    )
    assert d.approved
    status = d.as_status()
    assert status["pre_trade_block"] is False
    assert status["daily_loss_ok"] is True


def test_size_position_fixed_fractional() -> None:
    checker = PreTradeRiskChecker(RiskConfig(risk_per_trade_pct=0.5))
    qty = checker.size_position(equity=100_000, stop_distance=100.0)
    assert qty == 500.0 / 100.0  # risk $500 / $100 stop = 5 units


# --- post-trade -------------------------------------------------------------
def test_initial_levels_long() -> None:
    mgr = PostTradeManager(RiskConfig(stop_loss_pct=2, take_profit_pct=4))
    lv = mgr.initial_levels(entry_price=100.0, side=Side.BUY, volatility=1.0)
    assert lv.stop_loss < 100.0 < lv.take_profit
    assert lv.take_profit == 104.0
    assert lv.stop_loss == 98.0


def test_trailing_stop_ratchets_up_only() -> None:
    mgr = PostTradeManager(RiskConfig(trailing_pct=1.5))
    t1 = mgr.advance_trailing(side=Side.BUY, extreme_price=110.0, current_trail=95.0)
    assert t1 > 95.0
    # A lower extreme must not lower the trail.
    t2 = mgr.advance_trailing(side=Side.BUY, extreme_price=105.0, current_trail=t1)
    assert t2 == t1


def test_should_exit_long_on_stop() -> None:
    mgr = PostTradeManager(RiskConfig())
    lv = mgr.initial_levels(entry_price=100.0, side=Side.BUY, volatility=1.0)
    assert mgr.should_exit(side=Side.BUY, price=lv.stop_loss - 1, levels=lv)


# --- circuit breaker --------------------------------------------------------
def test_circuit_breaker_consecutive_losses() -> None:
    cb = TradingCircuitBreaker(RiskConfig(consecutive_loss_limit=3), suspend_steps=5)
    for _ in range(3):
        cb.record_trade_result(-10.0)
    assert cb.step() is True
    assert cb.suspended
    assert cb.last_trip_reason == "consecutive_losses"


def test_circuit_breaker_toxicity_persistence() -> None:
    cfg = RiskConfig(toxicity_persist_level=90, toxicity_persist_count=3)
    cb = TradingCircuitBreaker(cfg, suspend_steps=4)
    for _ in range(3):
        cb.record_toxicity(95.0)
    assert cb.step() is True
    assert cb.last_trip_reason == "toxicity_persistence"


def test_circuit_breaker_recovers_after_suspension() -> None:
    cb = TradingCircuitBreaker(RiskConfig(consecutive_loss_limit=2), suspend_steps=2)
    cb.record_trade_result(-1.0)
    cb.record_trade_result(-1.0)
    assert cb.step() is True   # trips, suspended=2
    assert cb.step() is True   # 1 remaining
    assert cb.step() is False  # recovered
