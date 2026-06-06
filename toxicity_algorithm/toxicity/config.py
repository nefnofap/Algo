"""Typed, validated configuration.

Every tunable lives here. Pydantic enforces ranges so an out-of-domain weight
or threshold fails fast at construction rather than producing silent garbage
deep in a hot loop.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field, model_validator


class VPINConfig(BaseModel):
    """VPIN / bulk-volume-classification parameters."""

    bucket_volume: float = Field(default=1000.0, gt=0)
    num_buckets: int = Field(default=50, ge=5, le=1000)
    sigma_window: int = Field(default=50, ge=5)
    zscore_window: int = Field(default=200, ge=20)


class FTIConfig(BaseModel):
    """Flow Toxicity Index weights (renormalised internally)."""

    alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    beta: float = Field(default=0.3, ge=0.0, le=1.0)
    gamma: float = Field(default=0.3, ge=0.0, le=1.0)
    spread_window: int = Field(default=200, ge=20)


class PINConfig(BaseModel):
    """EM estimation controls for the structural PIN model."""

    max_iter: int = Field(default=200, ge=10, le=5000)
    tol: float = Field(default=1e-6, gt=0)
    seed: int = Field(default=7, ge=0)


class CompositeWeights(BaseModel):
    """Weights for the composite Toxicity Index. Renormalised to sum to 1."""

    vpin: float = Field(default=0.20, ge=0.0)
    fti: float = Field(default=0.20, ge=0.0)
    ofi: float = Field(default=0.10, ge=0.0)
    pin: float = Field(default=0.10, ge=0.0)
    cvd: float = Field(default=0.10, ge=0.0)
    funding: float = Field(default=0.10, ge=0.0)
    cascade: float = Field(default=0.10, ge=0.0)
    large_order: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _non_zero_total(self) -> CompositeWeights:
        total = (
            self.vpin + self.fti + self.ofi + self.pin + self.cvd
            + self.funding + self.cascade + self.large_order
        )
        if total <= 0:
            raise ValueError("composite weights must sum to a positive value")
        return self


class ThresholdConfig(BaseModel):
    """Adaptive threshold controls."""

    base: float = Field(default=75.0, ge=10.0, le=99.0)
    floor: float = Field(default=50.0, ge=1.0, le=99.0)
    ceiling: float = Field(default=95.0, ge=1.0, le=99.0)
    volatility_weight: float = Field(default=0.20, ge=0.0, le=2.0)
    volume_weight: float = Field(default=0.20, ge=0.0, le=2.0)
    anomaly_z: float = Field(default=3.0, ge=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> ThresholdConfig:
        if not (self.floor <= self.base <= self.ceiling):
            raise ValueError("require floor <= base <= ceiling")
        return self


class RiskConfig(BaseModel):
    """Pre/post-trade risk limits and circuit-breaker thresholds."""

    max_position_pct: float = Field(default=10.0, gt=0, le=100)
    max_leverage: float = Field(default=3.0, ge=1.0)
    max_daily_loss_pct: float = Field(default=5.0, gt=0, le=100)
    risk_per_trade_pct: float = Field(default=0.5, gt=0, le=100)
    toxicity_block: float = Field(default=80.0, ge=0, le=100)
    stop_loss_pct: float = Field(default=2.0, gt=0)
    take_profit_pct: float = Field(default=4.0, gt=0)
    trailing_pct: float = Field(default=1.5, gt=0)
    consecutive_loss_limit: int = Field(default=3, ge=1)
    toxicity_persist_level: float = Field(default=90.0, ge=0, le=100)
    toxicity_persist_count: int = Field(default=5, ge=1)
    api_error_limit: int = Field(default=10, ge=1)


class LiquidationConfig(BaseModel):
    """Liquidation-cascade proxy controls."""

    window: int = Field(default=100, ge=10)
    stretch_atr_mult: float = Field(default=2.0, gt=0)
    cascade_threshold: float = Field(default=0.30, gt=0, le=1.0)


class LargeOrderConfig(BaseModel):
    """Large-order detection controls."""

    window: int = Field(default=100, ge=10)
    size_multiple: float = Field(default=5.0, gt=1.0)
    probability_threshold: float = Field(default=0.10, gt=0, le=1.0)


class CVDConfig(BaseModel):
    """CVD divergence controls."""

    lookback: int = Field(default=20, ge=2)
    sigma_window: int = Field(default=200, ge=20)
    k_sigma: float = Field(default=2.0, gt=0)


class FundingConfig(BaseModel):
    """Funding z-score controls."""

    window: int = Field(default=21, ge=3)
    z_threshold: float = Field(default=2.5, gt=0)


class EngineConfig(BaseModel):
    """Top-level configuration aggregating all sub-configs."""

    symbol: str = Field(default="BTCUSDT")
    vpin: VPINConfig = Field(default_factory=VPINConfig)
    fti: FTIConfig = Field(default_factory=FTIConfig)
    pin: PINConfig = Field(default_factory=PINConfig)
    cvd: CVDConfig = Field(default_factory=CVDConfig)
    funding: FundingConfig = Field(default_factory=FundingConfig)
    liquidation: LiquidationConfig = Field(default_factory=LiquidationConfig)
    large_order: LargeOrderConfig = Field(default_factory=LargeOrderConfig)
    weights: CompositeWeights = Field(default_factory=CompositeWeights)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    history_size: int = Field(default=5000, ge=100)

    @classmethod
    def from_env(cls) -> EngineConfig:
        """Build a config, overriding ``symbol`` from ``TOX_SYMBOL`` if set."""
        symbol = os.environ.get("TOX_SYMBOL", "BTCUSDT")
        return cls(symbol=symbol)
