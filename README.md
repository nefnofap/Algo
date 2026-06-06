# Algo — Order-Flow Toxicity Detection & Trading

Two deliverables, sharing identical metric definitions so they reconcile:

1. **`toxicity_sentinel.pine`** — a single-file TradingView **Pine v6 strategy**.
   Paste it into the TradingView Pine Editor and click "Add to chart". No install.

2. **`toxicity_algorithm/`** — the full **Python stack** (async multi-agent
   pipeline, structural-MLE PIN, adaptive thresholds, anomaly detection, risk
   engine, FastAPI surface). Runs with only `numpy` + `pydantic`; heavy/optional
   pieces (PyTorch, scikit-learn, Redis, FastAPI, aiohttp) degrade gracefully.

## Quick start

### TradingView (easiest, no install)
1. Open the [TradingView](https://tradingview.com) Pine Editor.
2. Paste the contents of `toxicity_sentinel.pine`.
3. Click **Add to chart**, then use the **Strategy Tester** tab to review.

### Python (no credentials needed)
```bash
cd toxicity_algorithm
python -m pip install -e .
python -m toxicity.main selftest --toxic
python -m toxicity.main simulate --steps 2000 --toxic
```

See [`toxicity_algorithm/README.md`](toxicity_algorithm/README.md) for full docs,
the metric table, the HTTP API, and testing instructions.

## Quality gates (Python stack)

- `mypy --strict` — clean
- `ruff check` — clean
- `pytest` — 112 tests, **95% coverage**
- Deterministic core: identical inputs produce identical outputs.

## Risk notice

This is research/educational trading software. A toxicity score indicates when
informed flow is likely active — it does **not** guarantee profit. Backtest
thoroughly and never risk capital you can't afford to lose.
