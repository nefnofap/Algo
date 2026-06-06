"""Structured JSON logging.

Emits one JSON object per line (newline-delimited JSON) so logs are trivially
ingestible by Loki/ELK/CloudWatch without a parsing grok. Stdlib only.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import sys
from typing import Any


class JSONFormatter(logging.Formatter):
    """Render a :class:`logging.LogRecord` as a compact JSON line."""

    _RESERVED = frozenset(
        vars(logging.makeLogRecord({})).keys()
    ) | {"message", "asctime", "taskName"}

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _dt.datetime.fromtimestamp(
                record.created, tz=_dt.timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # Promote any structured extras attached via ``logger.info(..., extra=...)``.
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value
        return json.dumps(payload, separators=(",", ":"), default=str)


_CONFIGURED = False


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a process-wide configured logger.

    Idempotent: repeated calls do not stack handlers.
    """
    global _CONFIGURED
    root = logging.getLogger("toxicity")
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(JSONFormatter())
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("toxicity") else f"toxicity.{name}")
