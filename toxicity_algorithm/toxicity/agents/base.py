"""Base async agent.

Defines the lifecycle (``start`` / ``run`` / ``stop``) and a structured logger.
Agents are cooperative: ``run`` should periodically check ``self._running`` and
honour cancellation.
"""

from __future__ import annotations

import abc
import asyncio

from toxicity.utils.logger import get_logger
from toxicity.utils.metrics import MetricsRegistry


class Agent(abc.ABC):
    """Abstract cooperative async agent."""

    def __init__(self, name: str, metrics: MetricsRegistry | None = None) -> None:
        self.name = name
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._metrics = metrics or MetricsRegistry()
        self._log = get_logger(f"agent.{name}")

    @abc.abstractmethod
    async def run(self) -> None:
        """Main loop. Implementations must respect cancellation."""
        raise NotImplementedError

    def start(self) -> asyncio.Task[None]:
        """Schedule :meth:`run` on the running loop."""
        if self._task is not None:
            return self._task
        self._running = True
        self._log.info("starting")
        self._task = asyncio.create_task(self._wrapped_run(), name=self.name)
        return self._task

    async def _wrapped_run(self) -> None:
        try:
            await self.run()
        except asyncio.CancelledError:
            self._log.info("cancelled")
            raise
        except Exception as exc:  # surface but don't crash the whole loop silently
            self._metrics.inc(f"agent_{self.name}_crash_total")
            self._log.error("agent crashed", extra={"error": str(exc)})
            raise

    async def stop(self) -> None:
        """Signal shutdown and await task completion."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._log.info("stopped")
