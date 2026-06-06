"""Command-line entrypoint.

Subcommands:
  * ``live``     — connect to venues and run the agent pipeline (needs [live]).
  * ``simulate`` — run a deterministic synthetic session offline (no network).
  * ``selftest`` — evaluate one synthetic window and print the JSON snapshot.

``simulate`` and ``selftest`` require only numpy + pydantic, so the system is
demonstrable on any machine without credentials or extra services.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import numpy as np

from toxicity.config import EngineConfig
from toxicity.engine import ToxicityEngine
from toxicity.types import Side, Trade


def _synthetic_trades(n: int, seed: int = 0, toxic: bool = False) -> list[Trade]:
    """Generate a deterministic synthetic trade sequence.

    When ``toxic`` is True the flow is heavily one-sided with a price drift and
    fat-tailed sizes, which should drive toxicity high.
    """
    rng = np.random.default_rng(seed)
    price = 50_000.0
    trades: list[Trade] = []
    ts = 1_700_000_000_000
    for i in range(n):
        if toxic:
            drift = 8.0
            side = Side.BUY if rng.random() < 0.85 else Side.SELL
            size = float(abs(rng.standard_t(2.0)) * 3.0 + 0.5)
        else:
            drift = 0.0
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            size = float(abs(rng.normal(1.0, 0.3)) + 0.1)
        shock = rng.normal(drift, 5.0)
        price = max(1.0, price + shock)
        trades.append(
            Trade(timestamp=ts + i * 100, price=price, size=size, side=side, symbol="BTCUSDT")
        )
    return trades


def _demo_config() -> EngineConfig:
    """Config tuned for the synthetic (size ~1) flow so VPIN buckets fill."""
    cfg = EngineConfig()
    cfg.vpin.bucket_volume = 20.0
    cfg.vpin.num_buckets = 20
    return cfg


def _run_selftest(toxic: bool) -> int:
    engine = ToxicityEngine(_demo_config())
    trades = _synthetic_trades(800, seed=42, toxic=toxic)
    snapshot = engine.evaluate(trades)
    print(json.dumps(snapshot.to_api(), indent=2))
    return 0


def _run_simulate(steps: int, toxic: bool) -> int:
    engine = ToxicityEngine(_demo_config())
    all_trades = _synthetic_trades(steps, seed=7, toxic=toxic)
    window = 500
    for end in range(window, len(all_trades), 50):
        snap = engine.evaluate(all_trades[end - window : end])
        print(
            f"t={snap.timestamp} TI={snap.toxicity_score:6.2f} "
            f"[{snap.toxicity_level.value:8s}] thr={snap.threshold:5.1f} "
            f"rec={snap.recommendation.value} anomaly={snap.is_anomaly}"
        )
    return 0


async def _run_live(symbol: str) -> int:  # pragma: no cover - live network
    from toxicity.agents.orchestrator import Orchestrator
    from toxicity.data.binance_client import BinanceClient

    config = EngineConfig(symbol=symbol)
    client: BinanceClient = BinanceClient(symbols=[symbol])
    orch = Orchestrator(config, [client])
    try:
        await orch.run_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        await orch.stop()
    return 0


def cli(argv: list[str] | None = None) -> int:
    """Parse args and dispatch. Returns a process exit code."""
    parser = argparse.ArgumentParser(prog="toxicity", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_self = sub.add_parser("selftest", help="evaluate one synthetic window")
    p_self.add_argument("--toxic", action="store_true", help="use toxic flow")

    p_sim = sub.add_parser("simulate", help="deterministic offline session")
    p_sim.add_argument("--steps", type=int, default=2000)
    p_sim.add_argument("--toxic", action="store_true")

    p_live = sub.add_parser("live", help="connect to Binance and run the pipeline")
    p_live.add_argument("--symbol", default="BTCUSDT")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        return _run_selftest(args.toxic)
    if args.command == "simulate":
        return _run_simulate(args.steps, args.toxic)
    if args.command == "live":
        return asyncio.run(_run_live(args.symbol))
    return 1


if __name__ == "__main__":
    sys.exit(cli())
