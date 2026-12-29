# Smart Pitch Agent

[![CI](https://github.com/anubhavsingh244/smart-pitch-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anubhavsingh244/smart-pitch-agent/actions/workflows/ci.yml)

Compliant, cited product pitches for financial and insurance advisors, built on 100% synthetic data.

- **Deterministic eligibility.** Plain Python rules (age, income, held products, conflicting cover, risk tier) decide which products a customer may be offered. The LLM never decides eligibility.
- **Eligibility-filtered RAG.** Brochure clauses are retrieved from pgvector with the eligible product IDs in the SQL `WHERE` clause, so text about other products never leaves the database.
- **Cited drafts with a compliance gate.** The model must quote retrieved clauses verbatim. Deterministic checks reject prohibited claims ("guaranteed returns", "risk-free"), invented quotes, figures that are not in the sources, and ineligible products. A failed draft is regenerated up to 2 times.
- **Human approval.** LangGraph pauses the run with `interrupt`. The advisor approves the draft or edits it, and an edit passes the same checks before it is saved; a non-compliant edit returns `422 edited_pitch_noncompliant`.
- **Audit trail.** Every finished run writes one record: `approved` (with the `advisor_edited` flag and an edit diff), `rejected_compliance`, or `no_eligible_products`.
- **Keys per request.** The provider, model, and API key arrive as HTTP headers on each generate request. The server stores no credentials, and the key never reaches workflow state, checkpoints, the database, or logs.

Everything runs locally with Docker Compose at no cost apart from your LLM usage, which free tiers cover. See the [spec](.kiro/specs/smart-pitch-agent/) for requirements, design, and the task list, and the [interview walkthrough](docs/INTERVIEW_WALKTHROUGH.md) for the main design tradeoffs.

## Architecture

```mermaid
flowchart LR
    advisor([Advisor]) --> ui["Advisor UI<br/>Streamlit :8501"]
    ui -- "REST: generate, approve<br/>X-LLM-* headers" --> rest
    ui -- "GraphQL: customers,<br/>eligibility, history" --> gql
    subgraph api ["API service: FastAPI :8000"]
        rest["REST routes"] --> service["PitchService"]
        gql["GraphQL<br/>Strawberry + DataLoaders"] --> service
        gql --> rules["Eligibility engine<br/>pure Python"]
        service --> workflow["LangGraph workflow"]
        workflow --> rules
        workflow --> embedder["FastEmbed<br/>bge-small-en-v1.5, CPU"]
        workflow --> checker["Compliance checker"]
    end
    workflow -- "eligible product IDs in WHERE" --> pg[("PostgreSQL 16 + pgvector<br/>customers, products,<br/>chunks, pitch records")]
    gql --> pg
    workflow -- "checkpoints" --> redis[("Redis Stack<br/>RedisJSON + RediSearch")]
    workflow -- "prompt with eligible data only" --> llm{{"LLM provider<br/>Groq, Gemini,<br/>OpenAI, Azure OpenAI"}}
```

The workflow:

```mermaid
stateDiagram-v2
    [*] --> analyze_profile
    analyze_profile --> check_eligibility
    check_eligibility --> retrieve_clauses: eligible products
    check_eligibility --> record_outcome: none eligible
    retrieve_clauses --> generate_pitch
    generate_pitch --> compliance_check
    compliance_check --> human_approval: passed
    compliance_check --> generate_pitch: failed, retries left
    compliance_check --> record_outcome: failed 3 times
    human_approval --> [*]: approved record
    record_outcome --> [*]: rejected_compliance or no_eligible_products record
```

- The chat model reaches the graph through LangGraph's runtime context, not `config["configurable"]`, because checkpointers copy configurable values into checkpoint metadata.
- `human_approval` calls `interrupt()` before doing anything else, because LangGraph re-runs an interrupted node from its first line on resume. Paused threads live in Redis, so they survive an API restart.
- The `api` container runs `alembic upgrade head`, then the idempotent seeder, then Uvicorn. At startup it loads the FastEmbed model baked into the image, checks that the model's dimension matches the `vector(384)` column, and sets up the Redis checkpointer; any mismatch stops the container.

## Quickstart

You need Docker with Compose v2.

```bash
git clone https://github.com/anubhavsingh244/smart-pitch-agent.git
cd smart-pitch-agent
cp .env.example .env
docker compose up --build
```

The first start migrates the database and seeds 4 advisors, 60 customers, 12 products, their policies, and 84 brochure chunks embedded on your CPU. Later starts change nothing. Then open:

- Advisor UI: http://127.0.0.1:8501
- OpenAPI docs: http://127.0.0.1:8000/docs
- GraphiQL: http://127.0.0.1:8000/graphql
- Health: http://127.0.0.1:8000/health

### Free-tier API keys

| Provider | Get a key | `X-LLM-Provider` | Example `X-LLM-Model` |
|---|---|---|---|
| Groq | [console.groq.com/keys](https://console.groq.com/keys) | `groq` | `openai/gpt-oss-120b` |
| Google Gemini | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `gemini` (or `google_genai`) | `gemini-3.8-flash` |
| OpenAI | platform.openai.com | `openai` | any chat model |
| Azure OpenAI | your Azure resource | `azure` (or `azure_openai`) | your deployment name, plus `X-LLM-Azure-Endpoint` |

Model names and free-tier quotas change often; check the provider's console. Free tiers limit requests per minute and per day.

### Use the Advisor UI

1. In the sidebar, pick a provider, keep or change the suggested model, and paste your key. The key stays in your browser session and is sent only with generate requests.
2. Select a customer to see the profile, policies, and the eligible and ineligible products with reasons.
3. On the **Pitch** tab, click **Generate pitch**. You get the draft, each citation with its source clause (product, section, similarity score, full text), the compliance attempts, and latency, tokens, and estimated cost.
4. Edit the text if you like, then click **Approve**. A non-compliant edit is rejected with the list of issues, and your text stays in the editor so you can fix it. Approval is disabled for `rejected_compliance` and `no_eligible_products` runs.
5. The **History** tab lists every record for the customer, including rejected and no-eligible-product runs.

### Generate and approve with curl

Keep the key out of your shell history by reading it into a variable:

```bash
read -rs GROQ_API_KEY   # paste the key and press Enter

CUSTOMER_ID=$(curl -s http://127.0.0.1:8000/graphql -H 'Content-Type: application/json' \
  -d '{"query": "{ customers(limit: 100) { id customerRef } }"}' \
  | jq -r '.data.customers[] | select(.customerRef == "CUST-0037") | .id')

curl -s http://127.0.0.1:8000/pitches/generate \
  -H 'Content-Type: application/json' \
  -H 'X-LLM-Provider: groq' \
  -H 'X-LLM-Model: openai/gpt-oss-120b' \
  -H "X-LLM-API-Key: $GROQ_API_KEY" \
  -d "{\"customer_id\": $CUSTOMER_ID}" | tee pitch.json \
  | jq '{thread_id, status, attempts: .compliance.attempts, draft: .draft.body}'
```

With Gemini, change three headers:

```bash
read -rs GEMINI_API_KEY
curl -s http://127.0.0.1:8000/pitches/generate \
  -H 'Content-Type: application/json' \
  -H 'X-LLM-Provider: gemini' \
  -H 'X-LLM-Model: gemini-3.8-flash' \
  -H "X-LLM-API-Key: $GEMINI_API_KEY" \
  -d "{\"customer_id\": $CUSTOMER_ID}" | jq '{thread_id, status}'
```

Approval needs no LLM headers, because no model call happens after it:

```bash
THREAD_ID=$(jq -r .thread_id pitch.json)

# Approve the draft as it is
curl -s -X POST "http://127.0.0.1:8000/pitches/$THREAD_ID/approve" \
  -H 'Content-Type: application/json' -d '{}'

# Or approve an edit; it is held to the same compliance checks
curl -s -X POST "http://127.0.0.1:8000/pitches/$THREAD_ID/approve" \
  -H 'Content-Type: application/json' \
  -d '{"edited_pitch": "This plan offers guaranteed returns."}'
```

The second call returns HTTP 422 and leaves the thread paused, so you can approve a corrected text:

```json
{
  "error": {
    "code": "edited_pitch_noncompliant",
    "message": "The edited pitch failed compliance checks.",
    "request_id": "...",
    "details": [{"code": "PROHIBITED_CLAIM", "detail": "..."}]
  }
}
```

### GraphQL

```graphql
query Customer($id: ID!) {
  customer(id: $id) {
    customerRef fullName age riskTier
    advisor { advisorCode }
    policies { status product { code } }
  }
  recommendedProducts(customerId: $id) {
    asOf
    eligible { code name }
    ineligible { product { code } failures { code message } }
  }
  pitchHistory(customerId: $id, limit: 5) {
    status advisorEdited complianceAttempts complianceIssues createdAt
  }
}
```

```graphql
mutation Approve($threadId: ID!, $edit: String) {
  approvePitch(threadId: $threadId, editedPitch: $edit) {
    id status advisorEdited finalText advisorEditDiff
  }
}
```

Errors carry `extensions.code`: `NOT_FOUND`, `BAD_USER_INPUT` (including non-compliant edits, with `extensions.issues`), `CONFLICT`, or `INTERNAL_SERVER_ERROR`. Queries deeper than 10 levels are rejected.

## REST API

| Endpoint | Purpose |
|---|---|
| `POST /pitches/generate` | Body `{"customer_id": N}` plus the LLM headers. Runs the workflow until it pauses for approval or ends, and returns the thread ID, status, eligibility, draft, sources, compliance history, and metrics. |
| `POST /pitches/{thread_id}/approve` | Body `{}` or `{"edited_pitch": "..."}` (1 to 10,000 characters). Returns the record ID, status, `advisor_edited`, and final text. |
| `GET /health` | Checks PostgreSQL, the `vector` extension, Redis, and the embedder; 200 or 503. |

| Header | Required | Notes |
|---|---|---|
| `X-LLM-Provider` | yes | `groq`, `google_genai` (alias `gemini`), `openai`, `azure_openai` (alias `azure`) |
| `X-LLM-Model` | yes | Model name, or the deployment name for Azure OpenAI |
| `X-LLM-API-Key` | yes | Used for this request only |
| `X-LLM-Azure-Endpoint` | Azure only | For example `https://<resource>.openai.azure.com` |
| `X-LLM-Azure-API-Version` | no | Defaults to `AZURE_OPENAI_DEFAULT_API_VERSION` |

Every error has the shape `{"error": {"code", "message", "request_id", "details"?}}`. Codes: `missing_llm_headers` and `unsupported_llm_provider` (400), `customer_not_found` and `thread_not_found` (404), `not_awaiting_approval` (409), `validation_error` and `edited_pitch_noncompliant` (422), `llm_rate_limited` (429, with `Retry-After`), `llm_auth_failed` and `llm_provider_error` (502), `dependency_unavailable` (503), and `internal_error` (500). Every response carries `X-Request-ID`.

## How the API key is protected

- The header value is wrapped in `SecretStr` and registered with a request-scoped redactor before anything else runs. Every log line is JSON, and values of sensitive keys, registered secrets, and strings shaped like `sk-`, `gsk_`, or `AIza` keys are replaced with `[REDACTED]`, including inside tracebacks.
- A new chat model is built for each request with the key passed explicitly, so provider SDKs never fall back to environment variables. The model travels in LangGraph's runtime context, which is never checkpointed.
- Tests assert that the key is absent from workflow state, every checkpoint, every Redis key and value, the `pitches` table, API responses, and captured logs.
- The Advisor UI keeps the key in Streamlit session state only, and no cached function receives it. The eval harness reads it from `LLM_API_KEY` or a hidden prompt and never accepts it as an argument.

## Evaluation

`scripts/run_evals.py` runs the real workflow over the 50 cases in `data/eval_dataset.json` with an in-memory checkpointer and `persist=False`, so it never writes pitch records. It reports:

- **Eligibility accuracy:** the share of cases whose eligible products and per-product failed rules exactly match the expected values.
- **Retrieval precision:** the mean share of retrieved chunks that belong to the case's expected eligible products, over cases with at least one, plus the count of retrieved chunks from ineligible products.
- **Goal-topic coverage:** whether the retrieved chunks are about what the customer wants, not only about products they may buy. Each financial goal in the synthetic data has topic and clause keywords (`GOAL_KEYWORDS` in `scripts/run_evals.py`); "cover hospital costs", for example, matches words starting with "hospital", "surg", "intensive care", "day-care", or "treatment". A goal is covered when one of the top-k chunks contains one of its keywords. Goals that no eligible product's brochure mentions are left out, and each chunk's own product name is ignored, so "IncomeShield Disability Cover" in a disclosure does not count as disability content.
- **Latency:** mean, p50, and p95 (nearest rank).
- **With an LLM:** the compliance pass rate, the first-attempt pass rate, generation latency, tokens, and estimated cost.

It writes `reports/eval_report.md` and `reports/eval_report.json` with per-case results, every mismatch, and every missed goal, and exits 1 if eligibility accuracy is below 100% or any chunk of an ineligible product was retrieved. Goal-topic coverage is a heuristic, so it is reported but never fails a run. `reports/` is git-ignored: CI regenerates both reports on every push, uploads them as the `eval-report` artifact, and shows the Markdown report as notices on the run page.

```bash
# Offline: eligibility, retrieval, goal topics, and latency; no key needed
docker compose exec api python -m scripts.run_evals
docker compose cp api:/srv/reports/. reports/

# With an LLM: also compliance pass rates and generation latency
read -rs LLM_API_KEY && export LLM_API_KEY
docker compose exec -e LLM_API_KEY api python -m scripts.run_evals \
  --provider groq --model openai/gpt-oss-120b --delay 3
```

`--delay` spaces out the LLM cases to stay under free-tier rate limits, and `--limit N` evaluates the first N cases.

Results from CI on a fresh stack, with the real FastEmbed model and `top_k` 6:

| Metric | Result |
|---|---|
| Eligibility accuracy | 100% (50 of 50 cases) |
| Retrieval precision | 100% over the 46 cases with an eligible product |
| Retrieved chunks from ineligible products | 0 of 276 |
| Goal-topic coverage | 75.0% (57 of 76 goals, in 43 cases); every goal covered in 25 of the 43 cases |
| Run latency without an LLM, mean / p50 / p95 | 27.2 / 28.7 / 33.3 ms |
| Compliance pass rate, first-attempt pass rate, generation latency | not measured in CI, which has no LLM key; run the second command above |

Retrieval precision here measures the eligibility filter: 100% means no retrieved clause came from a product the customer cannot be offered. Goal-topic coverage measures relevance inside that filter. The 46 cases with an eligible product list 92 goals; 16 of them appear in no eligible brochure and are left out. Of the other 76, the top 6 chunks miss 19, spread over six goals; "protect family income" accounts for 7 of them. The rubric is a keyword heuristic, not a human judgment. Run latency covers loading the profile, running the rules, embedding the query, and the pgvector search on a GitHub-hosted runner.

## Why pgvector

| | pgvector (used here) | Qdrant | Pinecone |
|---|---|---|---|
| Deployment | An extension in the PostgreSQL that already holds customers, products, and audit records | A separate service, self-hosted or managed | Managed service only |
| Eligibility filter | `WHERE product_id = ANY(...)` in the same SQL statement as the similarity search; `hnsw.iterative_scan = strict_order` keeps filtered results at `top_k` | Payload filters with payload indexes, applied during the HNSW search | Metadata filters on queries |
| Consistency | Chunks, products, and records commit in one ACID transaction; the seeder upserts them together | A second store to keep in sync with PostgreSQL | A second store to keep in sync, over the network |
| Cost and setup here | None beyond the existing database | One more container | An account, network access, and paid usage beyond the free tier |
| Where it fits less well | Very large collections or high query rates, where ANN tuning and memory compete with transactional work | Needs its own operations and backups | Data leaves your environment |

With 84 chunks and a filter that must be exact, keeping vectors next to the relational data is the simplest correct design. Moving to a dedicated vector store would make sense at millions of chunks or heavy query load; the retriever is a single module (`app/rag/retriever.py`), so the change stays contained.

## Develop and test

```bash
uv sync --group ui
docker compose up -d postgres redis
docker compose exec postgres createdb -U pitch pitch_test
export TEST_DATABASE_URL=postgresql+asyncpg://pitch:pitch_local@localhost:5432/pitch_test
export TEST_REDIS_URL=redis://localhost:6379/0
uv run --group ui pytest
uv run ruff check . && uv run ruff format --check .
```

- The suite needs no LLM key or network access to a provider: a scripted fake chat model drives the workflow, and a hash-seeded fake embedder replaces FastEmbed.
- Tests that need PostgreSQL or Redis are skipped when those variables are unset. Use a separate test database, because the tests truncate application tables. Redis must be database 0, because RediSearch indexes exist only there.
- The Advisor UI tests use Streamlit's `AppTest` and need the `ui` dependency group.
- To run the UI outside Docker against a local API: `uv run --group ui streamlit run ui/app.py` (it reads `API_BASE_URL`, default `http://localhost:8000`).

CI (`.github/workflows/ci.yml`) runs on every push to `main` and every pull request, with read-only permissions and no secrets:

1. `ruff check` and `ruff format --check`.
2. The full pytest suite against `pgvector/pgvector:0.8.0-pg16` and `redis/redis-stack:latest`, with 100% line and branch coverage required for `app/eligibility.py`.
3. A check that the committed `data/` matches the generator's output, builds of both images, and `docker compose up` from empty volumes.
4. `scripts/stack_smoke.sh`, which:
   - checks health, Redis modules, and the startup sequence;
   - restarts the API and confirms the seeder changes nothing;
   - approves a thread that was paused before the restart;
   - rejects a non-compliant edit with 422 and a second approval with 409.
5. The offline evaluation inside the API container.

Every step runs bash with `pipefail`, and dependencies install with `uv sync --locked`.

## Synthetic data

`scripts/generate_synthetic_data.py` uses only the standard library and writes `data/seed_data.json`, `data/seed_brochures/*.md`, and `data/eval_dataset.json`. The 50 eval cases get their expected eligibility from an independent reference oracle that does not import the application. Output is byte-identical for a given seed, and generation fails if the cases stop covering every rule boundary. After changing the generator, regenerate and commit `data/`:

```bash
python scripts/generate_synthetic_data.py --seed 42 --as-of 2025-01-01 --out data
uv run python -m scripts.seed_db
```

`.env.example` sets `ELIGIBILITY_AS_OF=2025-01-01`, so ages in the UI match the eval dataset; leave it empty to use today's date.

## Security note

The stack has no authentication. Every port binds to `127.0.0.1`; do not expose it on a network. Cost estimates come from a static USD list-price table in `app/observability.py`. It covers the default models: `openai/gpt-oss-120b` on Groq at $0.33 / $0.71 per million input / output tokens, and `gemini-3.8-flash` at $1.50 / $7.50, Google's paid-tier price from 1 January 2027 (the free tier costs nothing). Models missing from the table report `pricing_known: false`.
