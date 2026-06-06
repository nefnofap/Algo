"""Minimal Prometheus-compatible metrics registry (stdlib only).

Supports counters, gauges, and histograms and renders the Prometheus text
exposition format. Avoids a hard dependency on ``prometheus_client`` while
remaining scrape-compatible.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

# Default histogram buckets in milliseconds — tuned for sub-second latencies.
_DEFAULT_BUCKETS: tuple[float, ...] = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500)


@dataclass
class _Histogram:
    buckets: tuple[float, ...]
    counts: list[int] = field(default_factory=list)
    total: float = 0.0
    n: int = 0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * (len(self.buckets) + 1)

    def observe(self, value: float) -> None:
        self.total += value
        self.n += 1
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                self.counts[i] += 1
                return
        self.counts[-1] += 1


class MetricsRegistry:
    """Thread-safe metric store with Prometheus text rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, _Histogram] = {}

    def inc(self, name: str, amount: float = 1.0) -> None:
        """Increment a counter (monotonic)."""
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + amount

    def set_gauge(self, name: str, value: float) -> None:
        """Set a gauge to an absolute value."""
        with self._lock:
            self._gauges[name] = value

    def observe(self, name: str, value: float) -> None:
        """Record an observation into a histogram."""
        with self._lock:
            hist = self._histograms.get(name)
            if hist is None:
                hist = _Histogram(buckets=_DEFAULT_BUCKETS)
                self._histograms[name] = hist
            hist.observe(value)

    def snapshot(self) -> dict[str, float]:
        """Return a flat view of counters and gauges (for tests/dashboards)."""
        with self._lock:
            out = dict(self._counters)
            out.update(self._gauges)
            for name, h in self._histograms.items():
                out[f"{name}_avg"] = h.total / h.n if h.n else 0.0
                out[f"{name}_count"] = float(h.n)
            return out

    def render(self) -> str:
        """Render Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            for name, val in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {val}")
            for name, val in sorted(self._gauges.items()):
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {val}")
            for name, h in sorted(self._histograms.items()):
                lines.append(f"# TYPE {name} histogram")
                cumulative = 0
                for i, edge in enumerate(h.buckets):
                    cumulative += h.counts[i]
                    lines.append(f'{name}_bucket{{le="{edge}"}} {cumulative}')
                cumulative += h.counts[-1]
                lines.append(f'{name}_bucket{{le="+Inf"}} {cumulative}')
                lines.append(f"{name}_sum {h.total}")
                lines.append(f"{name}_count {h.n}")
        return "\n".join(lines) + "\n"
