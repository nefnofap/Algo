"""HTTP API surface.

Exposes the latest toxicity snapshot, Prometheus metrics, and a health check.
FastAPI is an optional dependency (``pip install '.[live]'``); importing this
module without it raises a clear, actionable error only when you try to build
the app, never at package import time.
"""

from __future__ import annotations

from typing import Any

from toxicity.agents.orchestrator import Orchestrator


def create_app(orchestrator: Orchestrator) -> Any:
    """Build a FastAPI app bound to a running orchestrator.

    Args:
        orchestrator: A constructed (ideally running) orchestrator.

    Returns:
        A FastAPI application instance.

    Raises:
        RuntimeError: if FastAPI is not installed.
    """
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse, PlainTextResponse
    except ImportError as exc:  # pragma: no cover - optional dep
        raise RuntimeError(
            "FastAPI not installed. Install with: pip install 'toxicity-algorithm[live]'"
        ) from exc

    app = FastAPI(title="Toxicity Sentinel API", version="2.0.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/toxicity")
    async def toxicity() -> Any:
        snap = orchestrator.latest_snapshot
        if snap is None:
            return JSONResponse(status_code=503, content={"detail": "warming up"})
        return snap.to_api()

    @app.get("/metrics")
    async def metrics() -> Any:
        return PlainTextResponse(orchestrator.metrics.render())

    return app
