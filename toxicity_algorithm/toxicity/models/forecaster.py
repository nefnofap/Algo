"""Toxicity forecaster.

Predicts toxicity at +1, +5, and +60 step horizons. Two backends:

* **LSTM (PyTorch)** — used when ``torch`` is importable. A small sequence
  model regressing the next-horizon toxicity from a window of recent features.
* **Deterministic fallback** — when torch is absent, a Holt-style double
  exponential smoother (level + trend) extrapolated to each horizon. This keeps
  the whole stack runnable and *deterministic* on any machine, which is exactly
  the reproducibility guarantee the spec demands.

The public API is identical regardless of backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# Horizon labels and their step counts.
_HORIZONS: dict[str, int] = {"1min": 1, "5min": 5, "1hr": 60}


class ToxicityForecaster:
    """Forecast future toxicity. Backend chosen at construction time."""

    def __init__(self, prefer_torch: bool = True) -> None:
        self._backend = "fallback"
        # Holds a torch model when the torch backend is active; Any avoids
        # leaking an optional-torch type into the static graph.
        self._model: Any = None
        if prefer_torch:
            try:
                import torch  # noqa: F401

                self._backend = "torch"
            except ImportError:
                self._backend = "fallback"

    @property
    def backend(self) -> str:
        """Active backend: ``"torch"`` or ``"fallback"``."""
        return self._backend

    def predict(self, history: FloatArray) -> dict[str, float]:
        """Predict toxicity at each configured horizon.

        Args:
            history: Recent toxicity values (most recent last), 0-100 scale.

        Returns:
            Mapping of horizon label -> predicted toxicity in ``[0, 100]``.
        """
        history = np.asarray(history, dtype=np.float64)
        if history.size == 0:
            return {label: 0.0 for label in _HORIZONS}
        if history.size < 3:
            last = float(history[-1])
            return {label: _clip(last) for label in _HORIZONS}
        if self._backend == "torch" and self._model is not None:
            return self._predict_torch(history)
        return self._predict_holt(history)

    # --- deterministic backend ---------------------------------------------
    def _predict_holt(self, history: FloatArray) -> dict[str, float]:
        """Holt double-exponential smoothing (level + trend) extrapolation."""
        alpha, beta = 0.4, 0.2
        level = float(history[0])
        trend = float(history[1] - history[0])
        for value in history[1:]:
            prev_level = level
            level = alpha * float(value) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * trend
        return {label: _clip(level + trend * steps) for label, steps in _HORIZONS.items()}

    # --- torch backend ------------------------------------------------------
    def train_torch(
        self,
        sequences: FloatArray,
        targets: FloatArray,
        epochs: int = 50,
        seed: int = 0,
    ) -> bool:  # pragma: no cover - requires torch
        """Train the LSTM backend. No-op returning False if torch is absent.

        Args:
            sequences: ``(n, seq_len, n_features)`` float array.
            targets: ``(n, n_horizons)`` float array, 0-100 scale.
            epochs: Training epochs.
            seed: RNG seed for reproducibility.

        Returns:
            True if trained, False if torch is unavailable.
        """
        try:
            import torch
            from torch import nn
        except ImportError:
            return False

        torch.manual_seed(seed)
        np.random.seed(seed)
        seq = torch.tensor(np.asarray(sequences), dtype=torch.float32)
        tgt = torch.tensor(np.asarray(targets), dtype=torch.float32)
        n_features = seq.shape[-1]
        n_out = tgt.shape[-1]

        class _LSTM(nn.Module):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(n_features, 32, batch_first=True)
                self.head = nn.Linear(32, n_out)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        model = _LSTM()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = model(seq)
            loss = loss_fn(pred, tgt)
            loss.backward()
            opt.step()
        model.eval()
        self._model = model
        return True

    def _predict_torch(self, history: FloatArray) -> dict[str, float]:  # pragma: no cover - torch
        import torch

        model = self._model
        seq = torch.tensor(history.reshape(1, -1, 1), dtype=torch.float32)
        with torch.no_grad():
            out = model(seq).numpy().ravel()
        labels = list(_HORIZONS.keys())
        return {labels[i]: _clip(float(out[i])) for i in range(min(len(labels), out.size))}


def _clip(x: float) -> float:
    return float(min(100.0, max(0.0, x)))
