# syntax=docker/dockerfile:1
# Build context is the repository root (see docker-compose.yml).

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
# Bake the embedding model into the image so containers start offline (Req. 5.4).
RUN /opt/venv/bin/python -c "import sys; from fastembed import TextEmbedding; TextEmbedding(sys.argv[1], cache_dir='/opt/models')" "$EMBEDDING_MODEL"

FROM python:3.12-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/srv \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HUB_OFFLINE=1
# reports/ is writable so `docker compose exec api python -m scripts.run_evals` can save reports.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /srv/reports \
    && chown app:app /srv/reports
WORKDIR /srv
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/models /opt/models
COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY scripts ./scripts
COPY data ./data
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=12 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
# Migrate, seed idempotently, then serve; a failing step stops the container (Req. 1.3, 1.8).
CMD ["sh", "-c", "alembic upgrade head && python -m scripts.seed_db && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
