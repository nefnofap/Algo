# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Toxicity Sentinel — production image.
# Multi-stage: build wheels in a fat image, run in a slim one.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Copy only what is needed to resolve and build the package.
COPY pyproject.toml README.md ./
COPY toxicity ./toxicity

# Build a wheel with the [live] extra so the web server + clients are present.
RUN pip install --upgrade pip build \
    && pip wheel --wheel-dir /wheels ".[live]"

# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Run as a non-root user.
RUN useradd --create-home --uid 10001 sentinel

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TOX_SYMBOL=BTCUSDT \
    TOX_EXCHANGE=binance

# Install prebuilt wheels (no build toolchain in the runtime image).
COPY --from=builder /wheels /wheels
COPY pyproject.toml README.md ./
COPY toxicity ./toxicity
RUN pip install --no-index --find-links=/wheels ".[live]" && rm -rf /wheels

USER sentinel
EXPOSE 8000

# Container healthcheck hits the liveness endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200 else 1)"

CMD ["uvicorn", "toxicity.server:app", "--host", "0.0.0.0", "--port", "8000"]
