"""Trading-level circuit breaker.

Distinct from the *transport* circuit breaker in ``utils``: this one suspends
*trading* (not API calls) when risk conditions trip:

  * N consecutive losing trades
  * toxicity persistently at/above a critical level
  * API error storms

Once tripped it stays suspended for ``suspend_bars`` evaluation steps.
"""

from __future__ import annotations

from toxicity.config import RiskConfig


class TradingCircuitBreaker:
    """Stateful trading suspension controller."""

    def __init__(self, config: RiskConfig, suspend_steps: int = 20) -> None:
        self._cfg = config
        self._suspend_steps = suspend_steps
        self._consec_losses = 0
        self._tox_streak = 0
        self._api_errors = 0
        self._suspended_remaining = 0
        self._last_trip_reason: str | None = None

    @property
    def suspended(self) -> bool:
        """Whether trading is currently suspended."""
        return self._suspended_remaining > 0

    @property
    def last_trip_reason(self) -> str | None:
        """Reason for the most recent trip, if any."""
        return self._last_trip_reason

    def record_trade_result(self, pnl: float) -> None:
        """Update the consecutive-loss counter from a closed trade."""
        if pnl < 0.0:
            self._consec_losses += 1
        else:
            self._consec_losses = 0

    def record_toxicity(self, score: float) -> None:
        """Update the toxicity-persistence streak."""
        if score >= self._cfg.toxicity_persist_level:
            self._tox_streak += 1
        else:
            self._tox_streak = 0

    def record_api_error(self) -> None:
        """Increment the API-error counter (reset on :meth:`step`)."""
        self._api_errors += 1

    def step(self) -> bool:
        """Advance one evaluation step; evaluate trips; return ``suspended``.

        Call once per engine evaluation. Decrements the suspension timer and
        trips a fresh suspension if any condition is met.
        """
        if self._suspended_remaining > 0:
            self._suspended_remaining -= 1

        reason: str | None = None
        if self._consec_losses >= self._cfg.consecutive_loss_limit:
            reason = "consecutive_losses"
        elif self._tox_streak >= self._cfg.toxicity_persist_count:
            reason = "toxicity_persistence"
        elif self._api_errors >= self._cfg.api_error_limit:
            reason = "api_error_storm"

        if reason is not None:
            self._suspended_remaining = self._suspend_steps
            self._last_trip_reason = reason
            self._consec_losses = 0
            self._tox_streak = 0

        # API error counter resets every step (it is a per-window rate).
        self._api_errors = 0
        return self.suspended

    def reset(self) -> None:
        """Clear all state (e.g. at session start)."""
        self._consec_losses = 0
        self._tox_streak = 0
        self._api_errors = 0
        self._suspended_remaining = 0
        self._last_trip_reason = None
