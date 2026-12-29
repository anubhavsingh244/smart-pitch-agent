# Smart Pitch Agent

Compliant, cited product pitches for financial and insurance advisors, built on 100% synthetic data. Deterministic Python rules decide eligibility, an agentic RAG workflow (LangGraph over pgvector) drafts a pitch that quotes brochure clauses, deterministic compliance checks gate every draft and every advisor edit, and an advisor approves the result. Every finished run is recorded for audit. The whole stack runs locally with Docker Compose at no cost; the LLM provider, model, and key are supplied per request.

> **Status:** Pass 1 of the implementation plan is done: project scaffold, database schema and migrations, the eligibility engine, synthetic data, and idempotent seeding. The workflow, APIs, Advisor UI, and evaluation harness come next. See the [spec](.kiro/specs/smart-pitch-agent/) for requirements, design, and the task list. The full README (architecture diagram, pgvector tradeoffs, provider quickstart) is task 19.

## Run what exists today

```bash
cp .env.example .env
docker compose up --build
curl http://127.0.0.1:8000/health
```

The `api` container applies the Alembic migrations, seeds 4 advisors, 60 customers, 12 products, their policies, and 84 brochure chunks embedded locally with FastEmbed, then serves `GET /health`. Re-running it changes nothing, because seeding is idempotent. All ports bind to `127.0.0.1`; there is no authentication, so do not expose the stack publicly.

## Develop

```bash
uv sync
docker compose up -d postgres redis
docker compose exec postgres createdb -U pitch pitch_test
export TEST_DATABASE_URL=postgresql+asyncpg://pitch:pitch_local@localhost:5432/pitch_test
export TEST_REDIS_URL=redis://localhost:6379/15
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests that need PostgreSQL or Redis are skipped when those variables are unset. Use a separate test database: the tests truncate application tables. No LLM key is needed to run the suite.

## Synthetic data

`scripts/generate_synthetic_data.py` uses only the standard library and writes `data/seed_data.json`, `data/seed_brochures/*.md`, and `data/eval_dataset.json` (50 cases with expected eligibility from an independent reference oracle). Output is byte-identical for a given seed. The `Generate artifacts` workflow regenerates and commits these files, and `uv.lock`, whenever the generator or `pyproject.toml` changes.

```bash
python scripts/generate_synthetic_data.py --seed 42 --as-of 2025-01-01 --out data
uv run python -m scripts.seed_db
```
