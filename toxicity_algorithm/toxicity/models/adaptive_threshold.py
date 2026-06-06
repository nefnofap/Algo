"""Adaptive toxicity threshold.

The block threshold is not static: it widens in high-volatility / high-volume
regimes (where elevated toxicity is expected and less informative) and tightens
in calm regimes. Mirrors the Pine layer's adaptive logic::

    threshold = base * (1 + w_vol*(vol_regime - 1) + w_vlm*(vlm_regime - 1))

clamped to ``[floor, ceiling]``. ``vol_regime`` / ``vlm_regime`` are the ratio
of short-window to long-window means (1.0 == neutral).
"""

from __future__ import annotations

from toxicity.config import ThresholdConfig


class AdaptiveThreshold:
    """Stateless adaptive threshold calculator."""

    def __init__(self, config: ThresholdConfig) -> None:
        self._cfg = config

    def compute(self, volatility_regime: float, volume_regime: float) -> float:
        """Return the current block threshold on a 0-100 scale.

        Args:
            volatility_regime: short/long volatility ratio (1.0 == neutral).
            volume_regime: short/long volume ratio (1.0 == neutral).

        Returns:
            Threshold clamped to ``[floor, ceiling]``.
        """
        cfg = self._cfg
        raw = cfg.base * (
            1.0
            + cfg.volatility_weight * (volatility_regime - 1.0)
            + cfg.volume_weight * (volume_regime - 1.0)
        )
        return float(min(cfg.ceiling, max(cfg.floor, raw)))
