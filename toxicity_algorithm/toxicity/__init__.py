"""Institutional order-flow toxicity detection and trading stack.

Public surface:
    >>> from toxicity import ToxicityEngine, EngineConfig
    >>> engine = ToxicityEngine(EngineConfig())
    >>> snapshot = engine.ingest_trades(trades)
"""

from __future__ import annotations

from toxicity.config import EngineConfig
from toxicity.engine import ToxicityEngine
from toxicity.types import (
    Funding,
    Liquidation,
    ToxicityComponents,
    ToxicitySnapshot,
    Trade,
)

__all__ = [
    "EngineConfig",
    "ToxicityEngine",
    "ToxicitySnapshot",
    "ToxicityComponents",
    "Trade",
    "Funding",
    "Liquidation",
]

__version__ = "2.0.0"
