"""Post-trade management: stop-loss, take-profit, and trailing stops.

Computes static SL/TP at entry and advances a trailing stop as the position
moves favourably. All levels are volatility-scaled (caller passes a volatility
fraction, typically ATR/price).
"""

from __future__ import annotations

from dataclasses import dataclass

from toxicity.config import RiskConfig
from toxicity.types import Side


@dataclass(frozen=True, slots=True)
class ExitLevels:
    """Computed exit levels for an open position."""

    stop_loss: float
    take_profit: float
    trailing_stop: float


class PostTradeManager:
    """Derives and advances exit levels for an open position."""

    def __init__(self, config: RiskConfig) -> None:
        self._cfg = config

    def initial_levels(
        self, *, entry_price: float, side: Side, volatility: float
    ) -> ExitLevels:
        """Compute SL/TP and the initial trailing stop at entry.

        Args:
            entry_price: Fill price.
            side: ``Side.BUY`` (long) or ``Side.SELL`` (short).
            volatility: Volatility fraction (e.g. ATR/price), >= 0.

        Returns:
            :class:`ExitLevels`.
        """
        cfg = self._cfg
        # Scale the percentage stops by realised volatility (normalised so a
        # volatility of 1.0 reproduces the raw configured percentages).
        vol_scale = max(volatility, 0.0) if volatility > 0.0 else 1.0
        sl_move = entry_price * cfg.stop_loss_pct / 100.0 * vol_scale
        tp_move = entry_price * cfg.take_profit_pct / 100.0 * vol_scale
        if side is Side.BUY:
            sl = entry_price - sl_move
            tp = entry_price + tp_move
            trail = sl
        else:
            sl = entry_price + sl_move
            tp = entry_price - tp_move
            trail = sl
        return ExitLevels(stop_loss=sl, take_profit=tp, trailing_stop=trail)

    def advance_trailing(
        self, *, side: Side, extreme_price: float, current_trail: float
    ) -> float:
        """Ratchet the trailing stop in the favourable direction only.

        Args:
            side: Position side.
            extreme_price: Best price seen since entry (high for long, low for short).
            current_trail: Current trailing-stop level.

        Returns:
            The updated (monotonic) trailing-stop level.
        """
        trail_move = extreme_price * self._cfg.trailing_pct / 100.0
        if side is Side.BUY:
            candidate = extreme_price - trail_move
            return max(current_trail, candidate)
        candidate = extreme_price + trail_move
        return min(current_trail, candidate)

    def should_exit(self, *, side: Side, price: float, levels: ExitLevels) -> bool:
        """True if price has breached stop/trailing or hit the target."""
        if side is Side.BUY:
            if price <= levels.trailing_stop or price <= levels.stop_loss:
                return True
            return price >= levels.take_profit
        if price >= levels.trailing_stop or price >= levels.stop_loss:
            return True
        return price <= levels.take_profit
