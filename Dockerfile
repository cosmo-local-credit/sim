# syntax=docker/dockerfile:1@sha256:ecfaec9ed6d810b56388c508f4121597bfbba70d41a6dfeee4d8cad5f295fc32

FROM python:3.12-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f

ARG UV_VERSION=0.12.19

RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}"

WORKDIR /app

ENV PATH="/app/.venv/bin:${PATH}" \
    CLC_SIM_MAX_RUNS=20 \
    CLC_SIM_MAX_TICKS=520 \
    CLC_SIM_OUTPUT_ROOT=/app/analysis/runtime \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md LICENSE ./
COPY app.py ./
COPY sim ./sim
COPY scripts ./scripts
COPY docs/provenance ./docs/provenance
COPY analysis ./analysis

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/analysis/runtime/monte_carlo \
    && cp -a /app/analysis/sarafu_calibrated /app/analysis/runtime/sarafu_calibrated \
    && chown -R appuser:appuser /app/analysis/runtime

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
