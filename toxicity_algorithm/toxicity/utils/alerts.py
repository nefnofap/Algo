"""Alert routing.

A small pub/sub abstraction. The default :class:`LogSink` writes structured
alerts to the logger; :class:`TelegramSink` posts to a bot if ``aiohttp`` and
credentials are available. Sinks never raise into the caller's hot path.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Protocol

from toxicity.utils.logger import get_logger

_log = get_logger("alerts")


class Severity(enum.Enum):
    """Alert severity."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class Alert:
    """A single alert message."""

    severity: Severity
    title: str
    body: str
    symbol: str = ""


class AlertSink(Protocol):
    """Anything that can receive an alert."""

    async def emit(self, alert: Alert) -> None:  # pragma: no cover - protocol
        ...


class LogSink:
    """Default sink: structured log line. Always available."""

    async def emit(self, alert: Alert) -> None:
        _log.warning(
            alert.title,
            extra={
                "severity": alert.severity.value,
                "body": alert.body,
                "symbol": alert.symbol,
            },
        )


class TelegramSink:
    """Posts alerts to a Telegram bot. No-ops if aiohttp is unavailable."""

    def __init__(self, token: str, chat_id: str) -> None:
        self._token = token
        self._chat_id = chat_id

    async def emit(self, alert: Alert) -> None:  # pragma: no cover - requires network/telegram
        try:
            import aiohttp
        except ImportError:
            _log.info("telegram sink skipped: aiohttp not installed")
            return
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        text = f"[{alert.severity.value}] {alert.title}\n{alert.body}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url, json={"chat_id": self._chat_id, "text": text}
                ) as resp:
                    if resp.status != 200:
                        _log.warning("telegram non-200", extra={"status": resp.status})
        except Exception as exc:  # never propagate into hot path
            _log.warning("telegram emit failed", extra={"error": str(exc)})


class AlertManager:
    """Fan-out alerts to all registered sinks, de-duplicating bursts."""

    def __init__(self, sinks: list[AlertSink] | None = None, dedup_window: int = 0) -> None:
        self._sinks: list[AlertSink] = sinks or [LogSink()]
        self._dedup_window = dedup_window
        self._last_key: tuple[str, str] | None = None
        self._last_count = 0

    def add_sink(self, sink: AlertSink) -> None:
        """Register an additional sink."""
        self._sinks.append(sink)

    async def send(self, alert: Alert) -> None:
        """Emit an alert to every sink. Suppresses immediate duplicates."""
        key = (alert.title, alert.symbol)
        if self._dedup_window and key == self._last_key:
            self._last_count += 1
            if self._last_count <= self._dedup_window:
                return
        self._last_key = key
        self._last_count = 0
        for sink in self._sinks:
            await sink.emit(alert)
