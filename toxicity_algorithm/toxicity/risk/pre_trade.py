"""Pre-trade risk checks.

Every prospective order passes a battery of gates. The checker returns a
structured decision listing *which* gates failed, so the caller can log and
alert with precision rather than a boolean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from toxicity.config import RiskConfig


@dataclass(frozen=True, slots=True)
class PreTradeDecision:
    """Outcome of the pre-trade battery."""

    approved: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)
    max_qty: float = 0.0

    def as_status(self) -> dict[str, bool]:
        """Boolean status map for the API ``risk_status`` block."""
        blocked = set(self.reasons)
        return {
            "pre_trade_block": not self.approved,
            "toxicity_ok": "toxicity" not in blocked,
            "position_limit_ok": "position_limit" not in blocked,
            "leverage_ok": "leverage" not in blocked,
            "daily_loss_ok": "daily_loss" not in blocked,
            "suspended_ok": "suspended" not in blocked,
        }


class PreTradeRiskChecker:
    """Applies position, leverage, loss, and toxicity gates before entry."""

    def __init__(self, config: RiskConfig) -> None:
        self._cfg = config

    def check(
        self,
        *,
        equity: float,
        price: float,
        toxicity_score: float,
        current_position_notional: float,
        intended_notional: float,
        daily_pnl_pct: float,
        suspended: bool,
    ) -> PreTradeDecision:
        """Run all pre-trade gates.

        Args:
            equity: Current account equity (quote currency).
            price: Reference price for sizing.
            toxicity_score: Composite TI in ``[0, 100]``.
            current_position_notional: Absolute notional already held.
            intended_notional: Absolute notional of the prospective order.
            daily_pnl_pct: Realised + unrealised PnL today as % of equity.
            suspended: Whether a circuit breaker has suspended trading.

        Returns:
            A :class:`PreTradeDecision`.
        """
        cfg = self._cfg
        reasons: list[str] = []

        if suspended:
            reasons.append("suspended")
        if toxicity_score >= cfg.toxicity_block:
            reasons.append("toxicity")
        if daily_pnl_pct <= -cfg.max_daily_loss_pct:
            reasons.append("daily_loss")

        # Resulting exposure must respect the position-notional cap.
        max_position_notional = equity * cfg.max_position_pct / 100.0
        projected = current_position_notional + intended_notional
        if projected > max_position_notional + 1e-9:
            reasons.append("position_limit")

        # Gross-leverage cap.
        max_notional_by_lev = equity * cfg.max_leverage
        if projected > max_notional_by_lev + 1e-9:
            reasons.append("leverage")

        # Headroom available for sizing, respecting both caps.
        headroom = max(
            0.0,
            min(max_position_notional, max_notional_by_lev) - current_position_notional,
        )
        max_qty = headroom / price if price > 0 else 0.0

        approved = not reasons
        return PreTradeDecision(approved=approved, reasons=tuple(reasons), max_qty=max_qty)

    def size_position(self, *, equity: float, stop_distance: float) -> float:
        """Volatility-targeted position size from fixed-fractional risk.

        ``qty = (equity * risk_per_trade_pct/100) / stop_distance``.
        Returns 0 when the stop distance is non-positive.
        """
        if stop_distance <= 0.0:
            return 0.0
        risk_dollars = equity * self._cfg.risk_per_trade_pct / 100.0
        return risk_dollars / stop_distance
