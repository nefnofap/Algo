"""Custom exception hierarchy.

All package exceptions derive from :class:`ToxicityError` so callers can catch
the whole family with a single ``except ToxicityError``.
"""

from __future__ import annotations


class ToxicityError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(ToxicityError):
    """Invalid or inconsistent configuration."""


class DataError(ToxicityError):
    """Malformed, missing, or out-of-order market data."""


class InsufficientDataError(DataError):
    """A calculation was requested before enough samples were accumulated."""


class FeatureError(ToxicityError):
    """A feature computation failed in an unrecoverable way."""


class ConnectionError_(ToxicityError):
    """Network/transport failure talking to an exchange."""


class CircuitOpenError(ToxicityError):
    """A circuit breaker is open and is short-circuiting the call."""


class RateLimitError(ToxicityError):
    """A rate limiter rejected or timed out a call."""


class RiskViolation(ToxicityError):
    """A pre-trade or post-trade risk check rejected an action."""
