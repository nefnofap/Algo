"""Tests for the CLI entrypoint and the API dependency-guard."""

from __future__ import annotations

import pytest

from toxicity.agents.orchestrator import Orchestrator
from toxicity.config import EngineConfig
from toxicity.main import _synthetic_trades, cli


def test_synthetic_trades_deterministic() -> None:
    a = _synthetic_trades(100, seed=1, toxic=True)
    b = _synthetic_trades(100, seed=1, toxic=True)
    assert [t.price for t in a] == [t.price for t in b]


def test_cli_selftest_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(["selftest"]) == 0
    out = capsys.readouterr().out
    assert "toxicity_score" in out


def test_cli_selftest_toxic_runs() -> None:
    assert cli(["selftest", "--toxic"]) == 0


def test_cli_simulate_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(["simulate", "--steps", "700"]) == 0
    out = capsys.readouterr().out
    assert "TI=" in out


def test_api_requires_fastapi() -> None:
    """Without FastAPI installed, create_app must raise a clear RuntimeError."""
    try:
        import fastapi  # noqa: F401
    except ImportError:
        from toxicity.api import create_app

        orch = Orchestrator(EngineConfig(), clients=[])
        with pytest.raises(RuntimeError, match="FastAPI not installed"):
            create_app(orch)
    else:  # pragma: no cover - exercised only when fastapi present
        from toxicity.api import create_app

        orch = Orchestrator(EngineConfig(), clients=[])
        app = create_app(orch)
        assert app is not None
