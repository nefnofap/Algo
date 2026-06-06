"""Toxicity Sentinel — marketing / docs website with Discord-gated access.

Public routes:
    /login, /auth/start, /auth/callback, /logout, /healthz

Member-only routes (must be in the configured Discord server):
    /, /api/snapshot

    python app.py            # http://127.0.0.1:5000
    PORT=8080 python app.py  # custom port
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template

import auth as auth_module

# Load .env BEFORE we read any config.
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "dev-only-do-not-use-in-prod-please-set-FLASK_SECRET_KEY",
)
app.register_blueprint(auth_module.bp)

# Make a couple of helpers available to every template.
app.jinja_env.globals.update(
    current_user=auth_module.current_user,
    avatar_url=auth_module.avatar_url,
)


# ----- content (single source of truth, mirrors toxicity_algorithm/README) ----

METRICS = [
    {"name": "BVC", "module": "features/bvc.py",
     "method": "Easley-Lopez de Prado-O'Hara normal-CDF buy/sell classifier"},
    {"name": "VPIN + z", "module": "features/vpin.py",
     "method": "Equal-volume bucketisation of order-flow imbalance"},
    {"name": "OFI", "module": "features/ofi.py",
     "method": "Signed, volume-normalised order-flow pressure"},
    {"name": "FTI", "module": "features/fti.py",
     "method": "Convex VPIN / spread / OFI blend, scaled 0-100"},
    {"name": "PIN", "module": "features/pin.py",
     "method": "Real MLE of the structural EHO model (Nelder-Mead)"},
    {"name": "CVD divergence", "module": "features/cvd.py",
     "method": "Sigma-standardised price vs. flow opposition"},
    {"name": "Funding z", "module": "features/funding.py",
     "method": "Trailing-window standardised funding rate"},
    {"name": "Liquidation cascade", "module": "features/liquidation.py",
     "method": "Direct feed or OHLCV proxy cascade risk"},
    {"name": "Large-order toxicity", "module": "features/large_order.py",
     "method": "Rolling-median multiple of trade size"},
    {"name": "Composite TI", "module": "features/composite.py",
     "method": "Renormalised weighted blend of all signals"},
]

TICKER = [
    {"label": "VPIN", "value": "0.12", "delta": "up"},
    {"label": "VPIN_z", "value": "2.30", "delta": "up"},
    {"label": "FTI", "value": "76.0", "delta": "up"},
    {"label": "OFI", "value": "0.72", "delta": "up"},
    {"label": "PIN", "value": "0.52", "delta": "flat"},
    {"label": "CVD_DIV", "value": "0.85", "delta": "up"},
    {"label": "FUNDING_z", "value": "2.80", "delta": "up"},
    {"label": "LIQ_RISK", "value": "0.35", "delta": "down"},
    {"label": "TOXICITY", "value": "78.0", "delta": "up"},
    {"label": "LEVEL", "value": "HIGH", "delta": "up"},
    {"label": "REC", "value": "AVOID", "delta": "down"},
    {"label": "THRESH", "value": "75.0", "delta": "flat"},
]

PIPELINE = [
    {"agent": "DataAgent", "edge": "trades"},
    {"agent": "FeatureAgent", "edge": "windows"},
    {"agent": "ToxicityAgent", "edge": "snapshots"},
    {"agent": "RiskAgent", "edge": "decisions"},
    {"agent": "MonitoringAgent", "edge": None},
]

INSTRUMENTS = [
    {
        "id": "SYS_01",
        "name": "toxicity_sentinel.pine",
        "kind": "TradingView Pine v6 strategy",
        "blurb": "A single-file strategy. Paste it into the Pine Editor and "
                 "click Add to chart. No install, no credentials.",
        "tags": ["pine v6", "strategy tester", "zero install"],
    },
    {
        "id": "SYS_02",
        "name": "toxicity_algorithm/",
        "kind": "Python multi-agent stack",
        "blurb": "Async ingestion, structural-MLE PIN, adaptive thresholds, "
                 "anomaly detection, a risk engine and a FastAPI surface. Core "
                 "runs on just numpy + pydantic.",
        "tags": ["asyncio", "numpy", "fastapi", "112 tests / 95%"],
    },
]

SAMPLE_PAYLOAD = {
    "timestamp": "2026-06-06T17:41:00+00:00",
    "symbol": "BTCUSDT",
    "toxicity_score": 78.0,
    "toxicity_level": "HIGH",
    "recommendation": "AVOID_TRADING",
    "threshold": 75.0,
    "is_anomaly": False,
    "metrics": {"VPIN": 0.12, "VPIN_z": 2.3, "FTI": 76.0, "OFI": 0.72,
                "PIN": 0.52, "CVD_divergence": 0.85, "funding_z": 2.8,
                "liquidation_cascade_risk": 0.35, "large_order_probability": 0.12},
    "predictions": {"1min": 82.0, "5min": 79.0, "1hr": 75.0},
    "risk_status": {"toxicity_block": True, "threshold_block": True, "anomaly": False},
}


# ----- routes -----------------------------------------------------------------

@app.route("/")
@auth_module.requires_member
def index() -> str:
    return render_template(
        "index.html",
        metrics=METRICS,
        ticker=TICKER,
        pipeline=PIPELINE,
        instruments=INSTRUMENTS,
    )


@app.route("/api/snapshot")
@auth_module.requires_member
def snapshot():
    """A static example of the stack's /toxicity payload (demo only)."""
    return jsonify(SAMPLE_PAYLOAD)


@app.route("/healthz")
def healthz():
    """Public liveness probe — fine for uptime monitors."""
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
