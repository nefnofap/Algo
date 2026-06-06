"""Deterministic toxicity engine.

This is the synchronous, side-effect-free heart of the system. Given a stream
of trades (and optional funding / liquidation context) it produces a fully
populated :class:`ToxicitySnapshot`. Determinism is a hard invariant: identical
input sequences yield identical snapshots, which is what makes the agents,
backtester, and live system reconcilable.

The async agents in :mod:`toxicity.agents` are thin wrappers that feed this
engine; all numeric truth lives here.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from toxicity.config import EngineConfig
from toxicity.exceptions import InsufficientDataError
from toxicity.features import (
    classify_volume,
    composite_toxicity_index,
    cumulative_volume_delta,
    cvd_divergence,
    flow_toxicity_index,
    funding_zscore,
    large_order_probability,
    order_flow_imbalance,
)
from toxicity.features.liquidation import cascade_proxy, liquidation_cascade_risk
from toxicity.features.vpin import vpin_series, vpin_zscore
from toxicity.models.adaptive_threshold import AdaptiveThreshold
from toxicity.models.anomaly import AnomalyDetector
from toxicity.models.forecaster import ToxicityForecaster
from toxicity.types import (
    Recommendation,
    ToxicityComponents,
    ToxicityLevel,
    ToxicitySnapshot,
    Trade,
)

FloatArray = npt.NDArray[np.float64]

# VPIN typically saturates well below 1; 0.3 maps a "very toxic" VPIN to ~1.0.
_VPIN_SATURATION = 0.30
# Divergence saturates at 3 sigma for the [0,1] component.
_DIV_SATURATION = 3.0
# VPIN z-score saturates at 3 sigma for the [0,1] component.
_VPIN_Z_SATURATION = 3.0


class ToxicityEngine:
    """Compute toxicity snapshots from market data, deterministically."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._threshold = AdaptiveThreshold(self.config.threshold)
        self._anomaly = AnomalyDetector(z_threshold=self.config.threshold.anomaly_z)
        self._forecaster = ToxicityForecaster()
        self._ti_history: list[float] = []
        # Trailing funding-rate buffer (fed externally; optional).
        self._funding: list[float] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update_funding(self, rate: float) -> None:
        """Append a funding-rate observation to the trailing buffer."""
        self._funding.append(float(rate))
        cap = max(self.config.funding.window * 4, 100)
        if len(self._funding) > cap:
            self._funding = self._funding[-cap:]

    def evaluate(
        self,
        trades: list[Trade],
        *,
        liquidation_volume: float | None = None,
        open_interest: float | None = None,
        avg_leverage: float | None = None,
    ) -> ToxicitySnapshot:
        """Evaluate toxicity over a trade window.

        Args:
            trades: Chronologically ordered trades for a single symbol.
            liquidation_volume: Optional real liquidation notional in window.
            open_interest: Optional open interest (required for direct cascade).
            avg_leverage: Optional average leverage (required for direct cascade).

        Returns:
            A fully populated :class:`ToxicitySnapshot`.

        Raises:
            InsufficientDataError: if fewer than 2 trades are supplied.
        """
        if len(trades) < 2:
            raise InsufficientDataError("evaluate needs >= 2 trades")

        symbol = trades[-1].symbol or self.config.symbol
        ts = trades[-1].timestamp

        prices = np.fromiter((t.price for t in trades), dtype=np.float64, count=len(trades))
        sizes = np.fromiter((t.size for t in trades), dtype=np.float64, count=len(trades))

        buy_vol, sell_vol = self._classified_volume(trades, prices, sizes)

        components = self._compute_components(
            prices=prices,
            sizes=sizes,
            buy_vol=buy_vol,
            sell_vol=sell_vol,
            liquidation_volume=liquidation_volume,
            open_interest=open_interest,
            avg_leverage=avg_leverage,
        )

        score = composite_toxicity_index(
            self._component_unit_map(components), self._weight_map()
        )

        # Adaptive threshold from volatility / volume regimes.
        threshold = self._threshold.compute(*self._regimes(prices, sizes))

        # Anomaly detection on the TI history (include the fresh score).
        self._ti_history.append(score)
        if len(self._ti_history) > self.config.history_size:
            self._ti_history = self._ti_history[-self.config.history_size :]
        is_anomaly = self._anomaly.is_anomaly(np.asarray(self._ti_history, dtype=np.float64))

        predictions = self._forecaster.predict(
            np.asarray(self._ti_history, dtype=np.float64)
        )

        recommendation = self._recommend(score, threshold, components, is_anomaly)
        risk_status = {
            "toxicity_block": score >= self.config.risk.toxicity_block,
            "threshold_block": score >= threshold,
            "anomaly": is_anomaly,
        }

        return ToxicitySnapshot(
            timestamp=ts,
            symbol=symbol,
            toxicity_score=score,
            toxicity_level=ToxicityLevel.from_score(score),
            recommendation=recommendation,
            threshold=threshold,
            is_anomaly=is_anomaly,
            components=components,
            predictions=predictions,
            risk_status=risk_status,
        )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _classified_volume(
        self, trades: list[Trade], prices: FloatArray, sizes: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Use venue-tagged sides when present, else BVC."""
        from toxicity.types import Side

        all_tagged = all(t.side is not Side.UNKNOWN for t in trades)
        if all_tagged:
            buy = np.fromiter(
                (t.size if t.side is Side.BUY else 0.0 for t in trades),
                dtype=np.float64,
                count=len(trades),
            )
            sell = sizes - buy
            return buy, sell
        return classify_volume(prices, sizes, self.config.vpin.sigma_window)

    def _compute_components(
        self,
        *,
        prices: FloatArray,
        sizes: FloatArray,
        buy_vol: FloatArray,
        sell_vol: FloatArray,
        liquidation_volume: float | None,
        open_interest: float | None,
        avg_leverage: float | None,
    ) -> ToxicityComponents:
        cfg = self.config

        # VPIN + z-score.
        vpin_val, vpin_z = self._vpin(buy_vol, sell_vol)

        # OFI.
        ofi = order_flow_imbalance(buy_vol, sell_vol, window=None)

        # FTI from normalised inputs.
        spread_norm = self._spread_norm(prices)
        vpin_norm = min(1.0, vpin_val / _VPIN_SATURATION)
        fti = flow_toxicity_index(
            vpin_norm, spread_norm, abs(ofi),
            alpha=cfg.fti.alpha, beta=cfg.fti.beta, gamma=cfg.fti.gamma,
        )

        # PIN (structural MLE) on coarse buy/sell counts.
        pin_val = self._pin(buy_vol, sell_vol)

        # CVD divergence.
        cvd = cumulative_volume_delta(buy_vol, sell_vol)
        div_mag, _ = cvd_divergence(
            cvd, prices, cfg.cvd.lookback, cfg.cvd.sigma_window, cfg.cvd.k_sigma
        )

        # Funding z-score (0 if no funding data buffered).
        fund_z = funding_zscore(
            np.asarray(self._funding, dtype=np.float64), cfg.funding.window
        ) if self._funding else 0.0

        # Liquidation cascade: direct when feed present, else proxy.
        cascade = self._cascade(prices, sizes, liquidation_volume, open_interest, avg_leverage)

        # Large-order probability.
        large = large_order_probability(
            sizes, cfg.large_order.window, cfg.large_order.size_multiple
        )

        return ToxicityComponents(
            vpin=vpin_val,
            vpin_z=vpin_z,
            fti=fti,
            ofi=ofi,
            pin=pin_val,
            cvd_divergence=div_mag,
            funding_z=fund_z,
            liquidation_cascade=cascade,
            large_order=large,
        )

    def _vpin(self, buy_vol: FloatArray, sell_vol: FloatArray) -> tuple[float, float]:
        cfg = self.config.vpin
        series = vpin_series(buy_vol, sell_vol, cfg.bucket_volume, cfg.num_buckets)
        if series.size == 0:
            return 0.0, 0.0
        return float(series[-1]), vpin_zscore(series, cfg.zscore_window)

    def _pin(self, buy_vol: FloatArray, sell_vol: FloatArray) -> float:
        """Estimate PIN on integerised per-bar buy/sell counts.

        Falls back to the steady-state imbalance ratio when the MLE has too
        few periods to estimate (keeps the component populated and bounded).
        """
        from toxicity.features.pin import estimate_pin

        buys = np.rint(buy_vol).astype(np.int64)
        sells = np.rint(sell_vol).astype(np.int64)
        try:
            result = estimate_pin(
                buys, sells,
                max_iter=self.config.pin.max_iter,
                tol=self.config.pin.tol,
                seed=self.config.pin.seed,
            )
            return float(min(1.0, max(0.0, result.pin)))
        except InsufficientDataError:
            num = abs(float(np.sum(buy_vol - sell_vol)))
            den = float(np.sum(buy_vol + sell_vol))
            return num / den if den > 0 else 0.0

    def _cascade(
        self,
        prices: FloatArray,
        sizes: FloatArray,
        liquidation_volume: float | None,
        open_interest: float | None,
        avg_leverage: float | None,
    ) -> float:
        if (
            liquidation_volume is not None
            and open_interest is not None
            and avg_leverage is not None
        ):
            return liquidation_cascade_risk(liquidation_volume, open_interest, avg_leverage)
        # Proxy from synthetic OHLC: use price as close, rolling hi/lo over a
        # small window to approximate bar range from tick prices.
        window = min(self.config.liquidation.window, prices.size)
        highs = _rolling_max(prices, 3)
        lows = _rolling_min(prices, 3)
        return cascade_proxy(
            highs, lows, prices, sizes, window, self.config.liquidation.stretch_atr_mult
        )

    def _spread_norm(self, prices: FloatArray) -> float:
        """Normalised relative-spread proxy from tick price dispersion."""
        window = min(self.config.fti.spread_window, prices.size)
        tail = prices[-window:]
        if tail.size < 2:
            return 0.0
        rng = float(np.max(tail) - np.min(tail))
        ref = float(np.mean(tail))
        if ref <= 0.0:
            return 0.0
        rel = rng / ref
        # Map a 2% dispersion to ~1.0; clip.
        return float(min(1.0, rel / 0.02))

    def _regimes(self, prices: FloatArray, sizes: FloatArray) -> tuple[float, float]:
        """Return ``(volatility_regime, volume_regime)`` ratios."""
        short, long = 20, min(200, prices.size)
        if prices.size < short + 2:
            return 1.0, 1.0
        rets = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
        vol_short = float(np.std(rets[-short:]))
        vol_long = float(np.std(rets[-long:])) if rets.size >= long else float(np.std(rets))
        vlm_short = float(np.mean(sizes[-short:]))
        vlm_long = float(np.mean(sizes[-long:])) if sizes.size >= long else float(np.mean(sizes))
        vol_regime = vol_short / vol_long if vol_long > 0 else 1.0
        vlm_regime = vlm_short / vlm_long if vlm_long > 0 else 1.0
        return vol_regime, vlm_regime

    def _component_unit_map(self, c: ToxicityComponents) -> dict[str, float]:
        """Map raw components to the [0,1] space the composite index expects."""
        return {
            "vpin": min(1.0, max(0.0, c.vpin_z) / _VPIN_Z_SATURATION),
            "fti": c.fti / 100.0,
            "ofi": min(1.0, abs(c.ofi)),
            "pin": min(1.0, max(0.0, c.pin)),
            "cvd": min(1.0, c.cvd_divergence / _DIV_SATURATION),
            "funding": min(1.0, abs(c.funding_z) / 3.0),
            "cascade": min(1.0, max(0.0, c.liquidation_cascade)),
            "large_order": min(
                1.0, c.large_order / max(self.config.large_order.probability_threshold * 2, 0.02)
            ),
        }

    def _weight_map(self) -> dict[str, float]:
        w = self.config.weights
        return {
            "vpin": w.vpin,
            "fti": w.fti,
            "ofi": w.ofi,
            "pin": w.pin,
            "cvd": w.cvd,
            "funding": w.funding,
            "cascade": w.cascade,
            "large_order": w.large_order,
        }

    def _recommend(
        self,
        score: float,
        threshold: float,
        components: ToxicityComponents,
        is_anomaly: bool,
    ) -> Recommendation:
        """Translate toxicity + flow direction into a directive."""
        if is_anomaly or score >= self.config.risk.toxicity_block or score >= threshold:
            return Recommendation.AVOID_TRADING
        if score >= threshold * 0.85:
            return Recommendation.HOLD
        # Below caution band: lean on OFI direction.
        if components.ofi > 0.1:
            return Recommendation.BUY
        if components.ofi < -0.1:
            return Recommendation.SELL
        return Recommendation.HOLD


def _rolling_max(values: FloatArray, window: int) -> FloatArray:
    """Causal rolling max (expanding during warm-up)."""
    n = values.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - window + 1)
        out[i] = float(np.max(values[lo : i + 1]))
    return out


def _rolling_min(values: FloatArray, window: int) -> FloatArray:
    """Causal rolling min (expanding during warm-up)."""
    n = values.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - window + 1)
        out[i] = float(np.min(values[lo : i + 1]))
    return out
