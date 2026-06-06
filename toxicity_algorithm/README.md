# Toxicity Sentinel — Python Stack (Phase 2)

Institutional-grade order-flow **toxicity detection and trading stack** for crypto
perpetuals. This is the Python counterpart to the TradingView Pine strategy
(`../toxicity_sentinel.pine`); both layers share identical metric definitions so
their signals reconcile.

## Design guarantees

- **Deterministic core.** The entire numeric engine (`toxicity/engine.py` plus
  `toxicity/features/`) is pure and side-effect free. Identical input sequences
  yield bit-identical snapshots — the property that makes backtests, live runs,
  and unit tests reconcilable.
- **Runs anywhere.** Core depends only on `numpy` + `pydantic`. Heavy/▲optional
  pieces (PyTorch LSTM, scikit-learn Isolation Forest, Redis, FastAPI, aiohttp)
  degrade gracefully: the system stays fully functional with deterministic
  fallbacks when they are absent.
- **Type-safe & linted.** `mypy --strict` passes with zero errors; `ruff` clean.
- **Tested.** 112 tests, **95% line coverage**. Network/GPU-only branches are
  marked `# pragma: no cover` and documented as such.

## Install

```bash
cd toxicity_algorithm
python -m pip install -e .            # core (numpy + pydantic)
python -m pip install -e '.[dev]'     # + pytest, mypy, ruff
python -m pip install -e '.[live]'    # + aiohttp, fastapi, uvicorn, redis
python -m pip install -e '.[ml]'      # + torch, scikit-learn
```

## Run it (no credentials, no network)

```bash
# Evaluate one synthetic window and print the JSON API response.
python -m toxicity.main selftest          # benign flow
python -m toxicity.main selftest --toxic  # one-sided informed flow

# Deterministic rolling simulation.
python -m toxicity.main simulate --steps 2000 --toxic
```

`selftest --toxic` produces a markedly higher Toxicity Index, FTI, OFI, and PIN
than the benign case — the discriminator works end to end.

## Run it live (needs `[live]` extra)

```bash
TOX_SYMBOL=BTCUSDT python -m toxicity.main live --symbol BTCUSDT
```

This starts the async agent pipeline against Binance USD-M futures:

```
DataAgent ─trades→ FeatureAgent ─windows→ ToxicityAgent
   ─snapshots→ RiskAgent ─decisions→ MonitoringAgent
```

## HTTP API (needs `[live]` extra)

```python
from toxicity.agents.orchestrator import Orchestrator
from toxicity.config import EngineConfig
from toxicity.data.binance_client import BinanceClient
from toxicity.api import create_app

cfg = EngineConfig(symbol="BTCUSDT")
orch = Orchestrator(cfg, [BinanceClient(symbols=["BTCUSDT"])])
app = create_app(orch)   # serve with: uvicorn module:app
```

| Route        | Description                                  |
|--------------|----------------------------------------------|
| `GET /health`    | Liveness probe.                          |
| `GET /toxicity`  | Latest snapshot (the spec's JSON shape). |
| `GET /metrics`   | Prometheus text exposition.              |

Example `/toxicity` payload:

```json
{
  "timestamp": "2026-06-06T17:41:00+00:00",
  "symbol": "BTCUSDT",
  "toxicity_score": 78.0,
  "toxicity_level": "HIGH",
  "recommendation": "AVOID_TRADING",
  "threshold": 75.0,
  "is_anomaly": false,
  "metrics": { "VPIN": 0.12, "VPIN_z": 2.3, "FTI": 76.0, "OFI": 0.72,
               "PIN": 0.52, "CVD_divergence": 0.85, "funding_z": 2.8,
               "liquidation_cascade_risk": 0.35, "large_order_probability": 0.12 },
  "predictions": { "1min": 82.0, "5min": 79.0, "1hr": 75.0 },
  "risk_status": { "toxicity_block": true, "threshold_block": true, "anomaly": false }
}
```

## Metrics implemented

| Metric | Module | Method |
|--------|--------|--------|
| BVC (buy/sell split) | `features/bvc.py` | Easley–Lopez de Prado–O'Hara normal-CDF classifier |
| VPIN + z-score | `features/vpin.py` | equal-volume bucketisation |
| Order Flow Imbalance | `features/ofi.py` | signed volume-normalised pressure |
| Flow Toxicity Index | `features/fti.py` | convex VPIN/spread/OFI blend (0–100) |
| **PIN (structural)** | `features/pin.py` | **real MLE** of the EHO model via self-contained Nelder-Mead |
| CVD divergence | `features/cvd.py` | σ-standardised price/flow opposition |
| Funding z-score | `features/funding.py` | trailing-window standardisation |
| Liquidation cascade | `features/liquidation.py` | direct (feed) or OHLCV proxy |
| Large-order toxicity | `features/large_order.py` | rolling-median multiple |
| Composite TI | `features/composite.py` | renormalised weighted blend |

> The Pine layer could only approximate PIN with a steady-state ratio. Here PIN
> is estimated by **maximum likelihood** on the structural Easley-Hara model.

## Models

- `models/adaptive_threshold.py` — volatility/volume-regime-aware block threshold.
- `models/anomaly.py` — robust median/MAD z-score (default) or Isolation Forest (`[ml]`).
- `models/forecaster.py` — Holt double-exponential forecaster (default) or LSTM (`[ml]`).

## Risk

- `risk/pre_trade.py` — toxicity / position / leverage / daily-loss gates + sizing.
- `risk/post_trade.py` — ATR/percentage SL, TP, and monotonic trailing stop.
- `risk/circuit_breaker.py` — suspends trading on loss streaks, persistent
  toxicity, or API-error storms.

## Testing

```bash
python -m pytest                         # 115 tests
python -m pytest --cov=toxicity --cov-report=term-missing
mypy --strict toxicity                   # zero errors
ruff check toxicity                      # clean
```

## Deployment (Docker Compose)

From the repository root (one level up from this package):

```bash
cp toxicity_algorithm/.env.example .env
docker compose up --build
```

This brings up four services:

| Service | Image | Role |
|---------|-------|------|
| `app` | built from `toxicity_algorithm/Dockerfile` | FastAPI server + agent pipeline (`toxicity.server:app`) |
| `redis` | `redis:7-alpine` | real-time cache / cross-process buffer |
| `postgres` | `postgres:16-alpine` | historical snapshot persistence |
| `prometheus` | `prom/prometheus` | scrapes `app:8000/metrics` |

The image is multi-stage (build wheels, run slim), runs as a non-root user, and
declares a `/health` healthcheck. The server entrypoint (`toxicity/server.py`)
reads `TOX_SYMBOL`, `TOX_EXCHANGE`, `TOX_EQUITY`, `REDIS_URL`, and
`DATABASE_URL` from the environment.

## Scope honesty

What is **real** here (vs. the Pine layer): structural-MLE PIN, async
multi-venue ingestion with reconnect/backoff/circuit-breaker, true buy/sell
side tagging from venue flags, Prometheus metrics, FastAPI surface, and an LSTM
backend when torch is present. What still needs **your** infrastructure to be
production-live: real exchange credentials, a Redis/Postgres deployment for
cross-process persistence, and a trained LSTM checkpoint (the deterministic
forecaster ships as the default so nothing is blocked).
