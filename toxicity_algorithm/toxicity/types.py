"""Core immutable data types shared across the stack.

These are deliberately plain ``@dataclass(frozen=True, slots=True)`` objects
rather than Pydantic models: they sit on the hot path (millions per session),
so we avoid validation overhead here and validate only at ingress boundaries.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field


class Side(enum.Enum):
    """Aggressor side of a trade."""

    BUY = "buy"
    SELL = "sell"
    UNKNOWN = "unknown"


class ToxicityLevel(enum.Enum):
    """Discrete toxicity bands derived from the composite index."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    EXTREME = "EXTREME"

    @classmethod
    def from_score(cls, score: float) -> ToxicityLevel:
        """Map a 0-100 score onto a band. Boundaries are inclusive-low."""
        if score >= 80.0:
            return cls.EXTREME
        if score >= 60.0:
            return cls.HIGH
        if score >= 40.0:
            return cls.MODERATE
        return cls.LOW


class Recommendation(enum.Enum):
    """Trading directive emitted by the engine."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    AVOID_TRADING = "AVOID_TRADING"


@dataclass(frozen=True, slots=True)
class Trade:
    """A single executed trade.

    Attributes:
        timestamp: Unix epoch milliseconds.
        price: Execution price (quote currency).
        size: Executed size (base currency), strictly positive.
        side: Aggressor side if known by the venue; ``UNKNOWN`` triggers BVC.
        symbol: Instrument identifier, e.g. ``"BTCUSDT"``.
    """

    timestamp: int
    price: float
    size: float
    side: Side = Side.UNKNOWN
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class Quote:
    """Top-of-book snapshot."""

    timestamp: int
    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0
    symbol: str = ""

    @property
    def mid(self) -> float:
        """Mid price."""
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> float:
        """Absolute bid-ask spread."""
        return self.ask - self.bid

    @property
    def relative_spread(self) -> float:
        """Spread as a fraction of mid; 0 if mid is non-positive."""
        m = self.mid
        return (self.ask - self.bid) / m if m > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class Funding:
    """Funding-rate observation for a perpetual."""

    timestamp: int
    rate: float
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class Liquidation:
    """A forced-liquidation print."""

    timestamp: int
    price: float
    size: float
    side: Side
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class ToxicityComponents:
    """Normalised [0, 1] components feeding the composite index."""

    vpin: float
    vpin_z: float
    fti: float
    ofi: float
    pin: float
    cvd_divergence: float
    funding_z: float
    liquidation_cascade: float
    large_order: float

    def as_dict(self) -> Mapping[str, float]:
        """Flat mapping for serialisation/telemetry."""
        return {
            "VPIN": self.vpin,
            "VPIN_z": self.vpin_z,
            "FTI": self.fti,
            "OFI": self.ofi,
            "PIN": self.pin,
            "CVD_divergence": self.cvd_divergence,
            "funding_z": self.funding_z,
            "liquidation_cascade_risk": self.liquidation_cascade,
            "large_order_probability": self.large_order,
        }


@dataclass(frozen=True, slots=True)
class ToxicitySnapshot:
    """The complete output of one engine evaluation."""

    timestamp: int
    symbol: str
    toxicity_score: float
    toxicity_level: ToxicityLevel
    recommendation: Recommendation
    threshold: float
    is_anomaly: bool
    components: ToxicityComponents
    predictions: Mapping[str, float] = field(default_factory=dict)
    risk_status: Mapping[str, bool] = field(default_factory=dict)

    def to_api(self) -> dict[str, object]:
        """Render the spec's JSON API response shape."""
        from datetime import datetime, timezone

        iso = datetime.fromtimestamp(self.timestamp / 1000.0, tz=timezone.utc).isoformat()
        return {
            "timestamp": iso,
            "symbol": self.symbol,
            "toxicity_score": round(self.toxicity_score, 2),
            "toxicity_level": self.toxicity_level.value,
            "recommendation": self.recommendation.value,
            "threshold": round(self.threshold, 2),
            "is_anomaly": self.is_anomaly,
            "metrics": {k: round(v, 6) for k, v in self.components.as_dict().items()},
            "predictions": {k: round(v, 2) for k, v in self.predictions.items()},
            "risk_status": dict(self.risk_status),
        }
