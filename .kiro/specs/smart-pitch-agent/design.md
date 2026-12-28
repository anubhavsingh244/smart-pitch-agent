# Design Document: Smart Pitch Agent

## Overview

The Smart Pitch Agent turns a customer record into a compliant, cited product pitch that an advisor approves before it is saved. Every run follows the same path:

1. `app/eligibility.py` applies deterministic Python rules to decide which products the customer may be offered.
2. The Retriever searches brochure chunks in pgvector, restricted in SQL to the eligible product IDs.
3. A chat model built from the request's LLM headers drafts a pitch that quotes the retrieved clauses.
4. The Compliance_Checker rejects prohibited claims, unverifiable quotes, unsupported figures, and ineligible products. A failed draft is regenerated at most twice.
5. LangGraph pauses the run with `interrupt`. The advisor approves or edits through REST, GraphQL, or Streamlit, and the final pitch is written to Postgres with citations, latency, token usage, and the edit diff.

Design goals:

- **The model cannot widen eligibility.** It sees only eligible products and their chunks, and compliance rejects drafts that recommend or name any other product.
- **Deterministic wherever possible.** Eligibility, filtering, compliance, routing, and persistence are plain Python or SQL, tested without an LLM. Only the prose is generated.
- **Credentials live only in the request.** The key arrives in a header, is held as `SecretStr`, reaches the model through LangGraph's runtime context, and is never stored or logged.
- **One-command local stack.** `docker compose up --build` starts everything, migrates, and seeds.

### Key Decisions

| Area | Decision | Reason |
|---|---|---|
| Vector store | pgvector in the same PostgreSQL 16 database | One ACID store for metadata and embeddings; `product_id` filtering in SQL; no extra service. |
| ANN index | HNSW (`vector_cosine_ops`) plus a B-tree on `product_id` | HNSW needs no training data, so the migration can create it before seeding. IVFFlat would be built on an empty table. |
| Filtered search | `SET LOCAL hnsw.iterative_scan = strict_order` (pgvector 0.8+) | Plain HNSW filters after the index scan and can return fewer than `top_k` rows. |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` (384-d, ONNX, CPU), baked into the image | Zero cost, offline start. |
| LLM injection | `init_chat_model` per request; model passed via LangGraph `context` | Checkpointers copy primitive `config["configurable"]` values into checkpoint metadata, so a key placed there would land in Redis. Runtime context is never checkpointed. |
| Checkpointing | `langgraph-checkpoint-redis` `AsyncRedisSaver` on Redis 8 | Required by the spec; Redis 8 bundles the JSON and Query Engine modules the saver needs. |
| Compliance | Deterministic checks only | Reproducible, testable without keys, auditable. An LLM judge would make the gate non-deterministic. |
| Citations | Structured output with chunk IDs and verbatim quotes, referenced inline as `[n]` | Every cited fact can be verified by substring match. |
| Brochures | Markdown with YAML front matter | No PDF parsing; `##` headings give chunk boundaries. |
| Packaging | `uv` with committed `uv.lock`; dependency groups `dev` and `ui` | Fast, reproducible installs in Docker and CI. |
| Startup | `api` container runs `alembic upgrade head`, then the Seeder, then Uvicorn | Meets the one-command goal with four services. Multi-replica deployments would move this to a one-shot job. |
| Demo date | `.env.example` sets `ELIGIBILITY_AS_OF=2025-01-01` | Ages in the UI match the eval dataset. Unset means current UTC date. |

### Additions to the Required Folder Structure

| Path | Purpose |
|---|---|
| `app/api/routes.py` | REST endpoints, header dependency, error handlers |
| `app/schemas.py` | Pydantic request and response models |
| `app/pitch_service.py` | Generate and approve logic shared by REST and the GraphQL mutation |
| `app/observability.py` | structlog setup, secret redaction, request-ID middleware, pricing table |
| `app/agent/compliance.py` | Pure compliance checks |
| `app/agent/prompts.py` | Prompt templates |
| `app/rag/chunker.py` | Pure Markdown chunker used by the Seeder |
| `data/seed_data.json` | Generated advisors, products, customers, policies |
| `reports/` | Eval output (git-ignored except `.gitkeep`) |
| `tests/conftest.py`, `tests/fakes.py` | Fixtures, scripted fake chat model, fake embedder |
| `tests/test_compliance.py`, `test_api.py`, `test_llm_factory.py`, `test_seeding.py`, `test_observability.py` | Tests for the added modules |

## Architecture

### Component View

```mermaid
flowchart LR
    UI["Advisor UI<br/>Streamlit :8501"]
    CLI["curl / scripts"]
    subgraph api["api container: FastAPI :8000"]
        REST["REST<br/>/pitches/generate<br/>/pitches/{id}/approve<br/>/health"]
        GQL["Strawberry GraphQL<br/>/graphql"]
        SVC["PitchService"]
        WF["LangGraph Pitch_Workflow"]
        ELIG["Eligibility_Engine<br/>pure Python"]
        COMP["Compliance_Checker<br/>pure Python"]
        RET["Retriever"]
        EMB["Embedder<br/>FastEmbed CPU"]
        LLMF["LLM_Factory<br/>init_chat_model"]
    end
    PG[("PostgreSQL 16 + pgvector")]
    RD[("Redis 8<br/>checkpoints + embedding cache")]
    LLM[["LLM provider<br/>Groq / Gemini / OpenAI / Azure"]]

    UI -->|GraphQL| GQL
    UI -->|"REST + X-LLM-* headers"| REST
    CLI --> REST
    REST --> SVC
    GQL -->|approvePitch| SVC
    GQL -->|recommendedProducts| ELIG
    GQL --> PG
    SVC --> LLMF
    SVC --> WF
    WF --> ELIG
    WF --> RET
    RET --> EMB
    EMB <-->|query vector cache| RD
    RET -->|"filtered vector search"| PG
    WF --> COMP
    WF -->|structured output| LLM
    WF <-->|checkpoint per node| RD
    WF -->|"profile, policies, pitches"| PG
```

### Pitch Workflow Graph

```mermaid
stateDiagram-v2
    [*] --> analyze_profile
    analyze_profile --> check_eligibility
    check_eligibility --> retrieve_clauses: eligible set not empty
    check_eligibility --> [*]: no_eligible_products
    retrieve_clauses --> generate_pitch
    generate_pitch --> compliance_check
    compliance_check --> human_approval: passed
    compliance_check --> generate_pitch: failed, fewer than 3 attempts
    compliance_check --> [*]: failed 3 times, compliance_failed
    human_approval --> [*]: approved or edited, Pitch_Record saved
```

### Generate and Approve Sequences

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI
    participant S as PitchService
    participant W as Pitch_Workflow
    participant P as Postgres
    participant R as Redis
    participant L as LLM
    C->>A: POST /pitches/generate {customer_id} + X-LLM-* headers
    A->>A: validate headers (400)
    A->>S: generate(customer_id, LLMRequestConfig)
    S->>P: customer exists? (404)
    S->>W: ainvoke(inputs, thread_id, context with chat model)
    W->>P: analyze_profile, check_eligibility
    W->>P: retrieve_clauses (WHERE product_id = ANY(eligible))
    loop at most 3 attempts
        W->>L: generate_pitch
        W->>W: compliance_check
    end
    W->>R: checkpoint after every node
    W-->>A: interrupt payload or terminal status
    A-->>C: 200 {thread_id, status, draft, sources, metrics}
    C->>A: POST /pitches/{thread_id}/approve {edited_pitch?}
    A->>S: approve(thread_id, edited_pitch)
    S->>R: aget_state (404 none, 409 not paused)
    S->>W: ainvoke(Command(resume=...), context without model)
    W->>P: INSERT pitches ON CONFLICT (thread_id) DO NOTHING
    A-->>C: 200 {pitch_id, status, final_text, sources}
```

### Runtime Topology

| Service | Image / build | Host port | Health check | Depends on |
|---|---|---|---|---|
| `postgres` | `pgvector/pgvector:0.8.0-pg16`, volume `pgdata` | `127.0.0.1:5432` | `pg_isready` | none |
| `redis` | `redis:8`, `--appendonly yes`, volume `redisdata` | `127.0.0.1:6379` | `redis-cli ping` | none |
| `api` | `app/Dockerfile`, context `.` | `127.0.0.1:8000` | `GET /health`, start period 120 s | postgres, redis healthy |
| `ui` | `ui/Dockerfile`, context `.` | `127.0.0.1:8501` | `GET /_stcore/health` | api healthy |

Both images build from the repository root so they can copy `pyproject.toml`, `uv.lock`, `alembic/`, `scripts/`, and `data/`. `env_file` uses `required: false`, so the stack starts without a `.env`.

## Components and Interfaces

### Configuration (`app/config.py`)

`Settings(BaseSettings)`: `DATABASE_URL`, `REDIS_URL`, `EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`), `EMBEDDING_DIM` (384), `FASTEMBED_CACHE_PATH` (`/opt/models`), `EMBEDDING_CACHE_TTL_SECONDS` (604800), `RETRIEVAL_TOP_K` (6), `CHUNK_MAX_CHARS` (1000), `CHUNK_OVERLAP_CHARS` (150), `MAX_COMPLIANCE_RETRIES` (2), `LLM_TEMPERATURE` (0.2), `LLM_MAX_RETRIES` (2), `LLM_TIMEOUT_SECONDS` (60), `AZURE_OPENAI_DEFAULT_API_VERSION`, `ELIGIBILITY_AS_OF` (optional date), `LOG_LEVEL`. There is deliberately no field for LLM credentials (Req 13.8).

### Database (`app/database.py`, `app/models.py`, `alembic/`)

- `create_async_engine(url, pool_pre_ping=True)` with asyncpg; `async_sessionmaker(expire_on_commit=False)`; `get_session()` FastAPI dependency.
- ORM classes `Advisor`, `Customer`, `Product`, `Policy`, `Pitch`, `DocumentChunk`. `EMBEDDING_DIM = 384` is defined once in `models.py` and imported by the migration and the startup check. ORM classes expose `to_facts()` / `to_rules()` adapters so the engine stays free of SQLAlchemy.
- `alembic/env.py` uses `async_engine_from_config` and `run_sync`. The initial migration runs `CREATE EXTENSION IF NOT EXISTS vector`, creates the six tables, `ix_document_chunks_embedding_hnsw` and `ix_document_chunks_product_id`. Downgrade drops them in reverse order and leaves the extension.

### Eligibility Engine (`app/eligibility.py`)

Imports only the standard library. Frozen dataclasses: `CustomerFacts(customer_id, date_of_birth, annual_income: Decimal, risk_tier)`, `PolicyFacts(product_id, product_category, status)`, `ProductRules(product_id, code, name, category, min_age, max_age, min_annual_income: Decimal, risk_tier, conflicting_categories: frozenset[str])`, `RuleFailure(code, message)`, `ProductDecision(product_id, code, name, eligible, failures)`, `EligibilityReport(customer_id, as_of, eligible, ineligible)` with `eligible_product_ids`. Enums `RiskTier(IntEnum)` LOW=1, MEDIUM=2, HIGH=3; `PolicyStatus`; `RuleCode`.

```python
def age_on(date_of_birth: date, as_of: date) -> int: ...
def evaluate(customer: CustomerFacts, policies: Sequence[PolicyFacts],
             products: Sequence[ProductRules], as_of: date) -> EligibilityReport: ...
```

| Order | Fails when | Code |
|---|---|---|
| 1 | `age_on(dob, as_of) < min_age` / `> max_age` | `AGE_BELOW_MIN` / `AGE_ABOVE_MAX` |
| 2 | `annual_income < min_annual_income` | `INCOME_BELOW_MIN` |
| 3 | an ACTIVE policy is for this product | `ALREADY_HOLDS` |
| 4 | an ACTIVE policy's category is in `conflicting_categories` | `POLICY_CONFLICT` |
| 5 | `product.risk_tier > customer.risk_tier` | `RISK_TIER_MISMATCH` |

- `age_on` = `as_of.year - dob.year - ((as_of.month, as_of.day) < (dob.month, dob.day))`; a 29 February birthday rolls over on 1 March in non-leap years.
- Every rule runs for every product; failures keep rule order; both lists are sorted by code. Rules are independent, so an already-held product whose own category is listed as conflicting reports both `ALREADY_HOLDS` and `POLICY_CONFLICT`.
- `EligibilityInputError` for DOB after `as_of` or negative income. Messages read like "Age 17 is below the minimum age of 18."

### Embedder (`app/rag/embeddings.py`) and Chunker (`app/rag/chunker.py`)

- `Embedder(model_name, cache_dir, redis, ttl)` exposes `dim`, `embed_passages(texts)` (FastEmbed `passage_embed`, sync, batched) and `async embed_query(text)` (`query_embed` in `asyncio.to_thread`).
- Query cache key `emb:v1:{model_name}:{sha256(text)}`, value float32 bytes. Redis errors are logged as `embedding.cache_unavailable` and the vector is computed directly.
- The `api` Dockerfile instantiates `TextEmbedding` at build time so model files are in the image. Tests use `FakeEmbedder` (hash-seeded unit vectors).
- `chunk_brochure(product_code, body, source_file, max_chars, overlap_chars) -> list[BrochureChunk]` splits on `##` headings (text before the first heading becomes section `Introduction`), then splits long sections into windows ending at the last sentence boundary before the limit, with the next window starting `overlap_chars` earlier on a word boundary. `chunk_key = f"{product_code}:{section_slug}:{index}"`; `content_hash` is SHA-256 of the content.
- The embedded text is `"{product_name} | {section}\n{content}"`; the stored `content` stays raw so quotes match the brochure.

### Retriever (`app/rag/retriever.py`)

```python
class RetrievedChunk(BaseModel):
    chunk_id: int; chunk_key: str; product_id: int; product_code: str
    product_name: str; section: str; content: str; score: float

def build_retrieval_query(profile: CustomerProfile, categories: Sequence[str]) -> str: ...
async def retrieve(session, query_vector, product_ids, top_k) -> list[RetrievedChunk]: ...
```

Empty `product_ids` returns `[]` without a query; `top_k` outside 1 to 20 raises `ValueError`. Otherwise, in one transaction:

```sql
SET LOCAL hnsw.iterative_scan = strict_order;
SELECT t.id, t.chunk_key, t.product_id, p.code, p.name, t.section, t.content,
       1 - t.distance AS score
FROM (
    SELECT c.id, c.chunk_key, c.product_id, c.section, c.content,
           c.embedding <=> :query_vector AS distance
    FROM document_chunks AS c
    WHERE c.product_id = ANY(:product_ids)
    ORDER BY c.embedding <=> :query_vector
    LIMIT :top_k
) AS t
JOIN products AS p ON p.id = t.product_id
ORDER BY t.distance, t.id;
```

The inner query keeps the `ORDER BY distance LIMIT k` shape the HNSW index needs; the outer query adds the chunk-ID tie-break. At the seeded size (100 to 200 chunks) the planner may choose an exact sequential scan, which returns the same rows. The query text uses goals, age, marital status, dependents, Risk_Tier, and eligible categories, never name or contact details.

### LLM Factory (`app/agent/llm.py`)

```python
SUPPORTED_PROVIDERS = ("groq", "google_genai", "openai", "azure_openai")
PROVIDER_ALIASES = {"gemini": "google_genai", "azure": "azure_openai"}

@dataclass(frozen=True)
class LLMRequestConfig:
    provider: str; model: str; api_key: SecretStr
    azure_endpoint: str | None = None; azure_api_version: str | None = None

def normalize_provider(raw: str) -> str: ...            # raises UnsupportedProviderError
def build_chat_model(cfg, settings) -> BaseChatModel: ...
def classify_provider_error(exc) -> Literal["auth", "rate_limit", "other"]: ...
```

- `build_chat_model` calls `init_chat_model(model=cfg.model, model_provider=cfg.provider, api_key=cfg.api_key.get_secret_value(), temperature=..., max_retries=..., timeout=...)`, adding `azure_endpoint`, `api_version`, and `azure_deployment=cfg.model` for Azure. A new instance is built per request and never cached. The key is always passed explicitly, so SDKs never fall back to `GROQ_API_KEY`, `GOOGLE_API_KEY`, or `OPENAI_API_KEY`.
- `classify_provider_error` reads `status_code` (OpenAI, Groq) or `code` (Google), falling back to class names (`AuthenticationError`, `PermissionDeniedError`, `RateLimitError`, `ResourceExhausted`): 401/403 is `auth`, 429 is `rate_limit`, others are `other`.
- The header dependency in `routes.py` declares all `X-LLM-*` headers as optional `Header(None)` so FastAPI does not answer with its default 422. It raises 400 `missing_llm_headers` listing missing names (including `X-LLM-Azure-Endpoint` for Azure) or 400 `unsupported_llm_provider`, wraps the key in `SecretStr`, and registers it with the secret registry before anything else runs.

### Workflow State and Context (`app/agent/state.py`)

`PitchState(TypedDict, total=False)` holds only JSON-serializable values:

| Group | Keys |
|---|---|
| Inputs | `thread_id`, `customer_id`, `as_of` (ISO), `max_attempts` (3), `llm_provider`, `llm_model` |
| Profile | `run_started_at` (epoch s), `customer`, `policies` |
| Eligibility | `eligibility` (report JSON), `eligible_products` (id, code, name, category, risk_tier) |
| Retrieval | `retrieval_query`, `retrieved_chunks` |
| Generation | `draft`, `draft_error`, `attempts`, `compliance_history` (reducer `operator.add`), `usage` (reducer `add_usage`: llm_calls, input_tokens, output_tokens, estimated_cost_usd, pricing_known) |
| Outcome | `status`, `drafted_at`, `generation_latency_ms`, `final_text`, `pitch_id` |

`status` is one of `running`, `awaiting_approval`, `compliance_failed`, `no_eligible_products`, `approved`, `edited`.

```python
class DraftCitation(BaseModel):
    chunk_id: int
    quote: str = Field(min_length=1, max_length=600)

class PitchDraft(BaseModel):
    headline: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=6000)
    recommended_product_ids: list[int] = Field(min_length=1, max_length=3)
    citations: list[DraftCitation] = Field(max_length=12)   # empty allowed so NO_CITATIONS is reachable

@dataclass(frozen=True)
class PitchRunContext:
    session_factory: async_sessionmaker[AsyncSession]
    embedder: Embedder
    settings: Settings
    llm: BaseChatModel | None = None      # None when resuming for approval
    clock: Callable[[], float] = time.time
```

### Pitch Workflow (`app/agent/graph.py`, `app/agent/prompts.py`)

`build_graph(checkpointer)` compiles `StateGraph(PitchState, context_schema=PitchRunContext)`. A `timed_node(name)` wrapper logs `workflow.node.completed` with `thread_id` and `duration_ms`.

| Node | Behavior |
|---|---|
| `analyze_profile` | Sets `run_started_at`; loads the customer and policies (joined with product category). |
| `check_eligibility` | Loads the catalog, converts rows, calls `eligibility.evaluate`; empty result sets `no_eligible_products`. |
| `retrieve_clauses` | Builds the query, `embed_query`, `retrieve(product_ids=eligible ids, top_k)`. |
| `generate_pitch` | `llm.with_structured_output(PitchDraft, include_raw=True)`; stores `draft` or `draft_error`; increments `attempts`; adds usage from `raw.usage_metadata`; logs `llm.call.completed`. |
| `compliance_check` | Appends `check_draft` result to `compliance_history`. On pass sets `awaiting_approval` and `drafted_at`; on the final failure sets `compliance_failed`. Computes `generation_latency_ms` in both cases. |
| `human_approval` | Calls `interrupt(payload)` first, then persists. |

Routers are pure functions of state: after eligibility go to `retrieve_clauses` if `eligible_products` else `END`; after compliance go to `human_approval` if the last attempt passed, `generate_pitch` if `attempts < max_attempts`, else `END`.

LangGraph re-runs an interrupted node from its first line on resume, so `human_approval` does no work before `interrupt()`. After it returns: trimmed `edited_pitch` that differs from the trimmed body gives status `edited`, final text = edit, and a `difflib.unified_diff`; otherwise `approved` with the draft body. `save_pitch` runs `INSERT ... ON CONFLICT (thread_id) DO NOTHING RETURNING id` and selects the existing ID when nothing is returned.

Prompts: the system prompt sets the role (assistant to a licensed advisor), allows only supplied inputs, requires `[n]` markers pointing to 1-based `citations`, verbatim quotes of at least 20 characters, 1 to 3 recommended product IDs from the list, no promises about returns, no figures absent from sources, 120 to 250 words. The user prompt lists first name, age, occupation, marital status, dependents, income, Risk_Tier, goals, categories of active policies (never product names, since held products may be ineligible), eligible products, and sources as `[chunk_id=N] CODE / Section: text`. Retries append the previous attempt's issue codes and details.

### Compliance Checker (`app/agent/compliance.py`)

`check_draft(draft, draft_error, chunks, eligible, ineligible, profile_figures) -> ComplianceResult(passed, issues)`. A `None` draft yields only `MALFORMED_OUTPUT`. Otherwise all checks run in this order and issues are sorted by detail within each check:

| # | Code | Fails when |
|---|---|---|
| 1 | `PROHIBITED_CLAIM` | A pattern matches headline or body (case-insensitive, flexible whitespace, non-word guards). |
| 2 | `NO_CITATIONS` | No citations. |
| 3 | `UNKNOWN_SOURCE` | A citation's `chunk_id` was not retrieved in this run. |
| 4 | `QUOTE_NOT_FOUND` | Normalized quote shorter than 20 characters or not a substring of the normalized chunk content. |
| 5 | `DANGLING_MARKER` | Body has `[n]` with n outside 1..len(citations). |
| 6 | `UNCITED_PRODUCT` | A recommended product has no citation to its own chunks. |
| 7 | `INELIGIBLE_PRODUCT` | A recommended ID is not eligible, or an ineligible product's full name or code appears (whole-word). |
| 8 | `UNGROUNDED_FIGURE` | A percentage or currency amount is absent from the chunks and the profile. |

- Normalization: NFKC, curly quotes and dashes to ASCII, collapse whitespace, strip, `casefold()`.
- Figures: percentages (`12%`, `12.5 %`) and currency (`$50,000`, `USD 50,000`, `$50k`, `$1.2 million`) canonicalized to `Decimal`, so `$50k` equals `$50,000`. Profile figures: annual income.
- Prohibited patterns: guaranteed return(s), guaranteed profit(s), risk-free / risk free, no risk, cannot / can't / can not lose, assured return(s), double your money, 100% safe.

### Pitch Service (`app/pitch_service.py`)

- `generate(customer_id, llm_cfg)`: 404 if the customer is missing (before building the model); new `uuid4` thread; `as_of = settings.eligibility_as_of or today (UTC)`; build the model; `graph.ainvoke(inputs, {"configurable": {"thread_id": id}}, context=PitchRunContext(llm=model, ...))`; map `aget_state` to the response. Provider exceptions become `LLMProviderError(kind)`.
- `approve(thread_id, edited_pitch)`: `aget_state`; no checkpoint is `ThreadNotFound`; `"human_approval" not in snapshot.next` is `NotAwaitingApproval`; otherwise `ainvoke(Command(resume={"edited_pitch": ...}), config, context=PitchRunContext(llm=None, ...))`.
- The Pitch_Record's `advisor_id` is the customer's assigned advisor (no authentication in scope).

### REST API (`app/api/routes.py`, `app/schemas.py`)

| Endpoint | Input | Output |
|---|---|---|
| `POST /pitches/generate` | LLM headers; `{"customer_id": 12}` | `thread_id`, `status`, `eligibility` (as_of, eligible, ineligible with failures), `draft`, `sources`, `compliance` (passed, attempts, history), `metrics` (generation_latency_ms, llm_calls, input_tokens, output_tokens, estimated_cost_usd, pricing_known) |
| `POST /pitches/{thread_id}/approve` | `{"edited_pitch": null or text}` (trimmed, 1 to 10,000 chars) | `thread_id`, `pitch_id`, `status`, `final_text`, `sources`, `generation_latency_ms` |
| `GET /health` | none | `{"status": "ok" or "degraded", "checks": {"postgres", "pgvector", "redis", "embedder"}}`, 200 or 503; 2 s timeout per check; pgvector check reads `pg_extension` |

Errors use `{"error": {"code", "message", "request_id"}}`. The `RequestValidationError` handler returns field locations and messages only, never input values.

### GraphQL API (`app/graphql/`)

```graphql
type Query {
  customers(limit: Int! = 50, offset: Int! = 0): [Customer!]!
  customer(id: ID!): Customer
  recommendedProducts(customerId: ID!): Recommendation
  pitchHistory(customerId: ID!, limit: Int! = 20): [Pitch!]
}
type Mutation { approvePitch(threadId: ID!, editedPitch: String): Pitch }

type Customer { id: ID! customerRef: String! fullName: String! age: Int! occupation: String!
  maritalStatus: String! dependents: Int! annualIncome: Decimal! riskTier: RiskTier!
  financialGoals: [String!]! advisor: Advisor! policies: [Policy!]! }
type Advisor { id: ID! advisorCode: String! fullName: String! region: String! }
type Product { id: ID! code: String! name: String! category: String! riskTier: RiskTier!
  minAge: Int! maxAge: Int! minAnnualIncome: Decimal! }
type Policy { id: ID! policyNumber: String! status: PolicyStatus! startDate: Date!
  sumAssured: Decimal! product: Product! }
type Recommendation { customerId: ID! asOf: Date! eligible: [Product!]! ineligible: [IneligibleProduct!]! }
type IneligibleProduct { product: Product! failures: [RuleFailure!]! }
type RuleFailure { code: String! message: String! }
type Pitch { id: ID! threadId: ID! status: PitchStatus! headline: String! draftText: String!
  finalText: String! advisorEditDiff: String products: [Product!]! citations: [PitchCitation!]!
  complianceAttempts: Int! generationLatencyMs: Int! inputTokens: Int! outputTokens: Int!
  estimatedCostUsd: Decimal! llmProvider: String! llmModel: String!
  createdAt: DateTime! approvedAt: DateTime! }
type PitchCitation { chunkId: ID! productCode: String! section: String! quote: String! }
```

- `GraphQLRouter(schema, context_getter=get_context, graphql_ide="graphiql")`. `get_context` yields one session, DataLoaders (`advisor_by_id`, `policies_by_customer_id`, `product_by_id`), `PitchService`, `Settings`, request ID.
- `Customer.age` uses `eligibility.age_on`; `recommendedProducts` calls `eligibility.evaluate`. Resolvers contain no rule logic.
- `limit` 1 to 100; IDs must be positive integers (thread IDs UUIDs), else `BadUserInputError`.
- `NotFoundError` and `BadUserInputError` subclass `GraphQLError` with `extensions.code`; `approvePitch` maps `NotAwaitingApproval` to `CONFLICT`. A `MaskErrors` subclass turns all other errors into "Internal server error" with `INTERNAL_SERVER_ERROR`; `process_errors` logs the original with the request ID. `QueryDepthLimiter(max_depth=10)`.

### Observability (`app/observability.py`)

- structlog chain: `merge_contextvars`, `add_log_level`, `TimeStamper(fmt="iso", utc=True)`, `format_exc_info`, `redact_secrets`, `JSONRenderer`. Stdlib loggers (Uvicorn, SQLAlchemy, LangChain) go through `ProcessorFormatter`.
- `RequestContextMiddleware` reads or creates `X-Request-ID`, binds it, logs `http.request.completed` (status, duration_ms), and echoes the header.
- Secret registry: `register_secret(value)` adds to a request-scoped `ContextVar`. LangGraph tasks inherit the request context, so the redactor sees the key during the whole run.
- `redact_secrets` replaces with `[REDACTED]`: values of keys `x-llm-api-key`, `api_key`, `llm_api_key`, `authorization`; any registered secret inside any string; `sk-`, `gsk_`, and `AIza` key formats. Tracebacks are formatted before redaction.
- Pricing: `PRICING_USD_PER_MTOK[(provider, model)] = (input, output)` in `Decimal`, seeded with published list prices at implementation time. Unknown models cost 0 with `pricing_known=false`. Free-tier calls cost $0; the estimate shows the paid-tier equivalent.
- Events: `workflow.node.completed`, `llm.call.completed`, `compliance.check.completed`, `workflow.run.summary`, `pitch.saved`.

### Application Wiring (`app/main.py`)

Lifespan: configure logging; create engine and session factory; create Redis client and `AsyncRedisSaver`, await `asetup()`; load the Embedder in a thread and compare `embedder.dim` with `EMBEDDING_DIM` and with `format_type(atttypid, atttypmod)` of `document_chunks.embedding` (mismatch stops startup); compile the graph; build `PitchService`. Shutdown closes Redis and disposes the engine. Mounts REST, `/graphql`, middleware, and handlers.

### Advisor UI (`ui/app.py`)

- Sidebar: provider select, editable model suggestion per provider, password input for the key, Azure endpoint for Azure only. Values stay in `st.session_state`. Functions receiving the key are never wrapped in `st.cache_data` or `st.cache_resource`, because Streamlit caches arguments.
- Main: customer select (`customers`), profile and policies (`customer`), eligibility table (`recommendedProducts`), Generate button, editable draft, citation expanders (product, section, score, full chunk), compliance attempts and issues, metrics, Approve button (disabled for `compliance_failed` and `no_eligible_products`), History tab (`pitchHistory`).
- `httpx` with a 120 s timeout; errors show `error.code` and `error.message`; `API_BASE_URL` defaults to `http://api:8000`.

### Scripts

**Data Generator.** `--seed 42 --as-of 2025-01-01 --out data/`. Uses `random.Random(seed)` and built-in word lists (no Faker), sorted JSON keys, and LF endings for byte-stable output. 60 customers and 4 advisors: 50 customers come from scenario templates covering Req 3.9 and back the eval cases; 10 are random demo profiles. Brochures are rendered from per-category templates and scanned for Prohibited_Claims before writing. `reference_oracle()` is a separate table-driven implementation that never imports `app`.

**Seeder.** (1) Load seed data, parse and chunk brochures, fail on unknown product codes. (2) Take `pg_advisory_lock` for the run. (3) Read stored `chunk_key -> content_hash` and embed only new or changed chunks. (4) In one transaction upsert advisors, products, customers, policies, and chunks with `ON CONFLICT (natural_key) DO UPDATE ... WHERE (cols) IS DISTINCT FROM (EXCLUDED cols)`, resolve foreign keys from natural keys, delete stale chunk keys. (5) Commit, unlock, log per-table counts. Rows removed from `seed_data.json` other than chunks are kept, because pitches may reference them.

**Eval Harness.** `--dataset data/eval_dataset.json --out reports/ [--provider P --model M] [--top-k 6] [--limit N]`; key from `LLM_API_KEY` or `getpass`. Runs in-process against `DATABASE_URL` with the real Embedder and `InMemorySaver`, stopping at the interrupt so evals never create Pitch_Records. Reports eligibility accuracy, retrieval precision and leakage, compliance and first-attempt pass rates, latency mean/p50/p95 (nearest rank), tokens, and cost to `reports/eval_report.{json,md}`; exits 1 if eligibility accuracy is below 100%. Since the SQL filter uses the engine's eligible set, precision below 100% points to an eligibility or filtering defect.

### Containers and CI

- `app/Dockerfile`: builder `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` runs `uv sync --frozen --no-dev` into `/opt/venv` and the FastEmbed warm-up into `/opt/models`; runtime `python:3.12-slim-bookworm`, non-root `app` user, `PYTHONPATH=/srv`, `CMD ["sh", "-c", "alembic upgrade head && python scripts/seed_db.py && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]`, so a failed step exits non-zero.
- `ui/Dockerfile`: installs only the `ui` group; `streamlit run ui/app.py --server.address=0.0.0.0 --server.port=8501`.
- `.dockerignore` excludes `.env`, `.git`, `.venv`, `reports/`.
- Redis modules: overriding `command` must keep the image's module loading. The implementation verifies `MODULE LIST` shows `search` and `ReJSON` and falls back to `redis/redis-stack-server` if not.
- `ci.yml`: triggers on push to `main` and pull requests; `permissions: contents: read`; concurrency cancels superseded runs. Jobs: `lint` (`ruff check .`, `ruff format --check .`), `test` (service containers `pgvector/pgvector:0.8.0-pg16` and `redis:8`, `TEST_DATABASE_URL`, `TEST_REDIS_URL`, `pytest --cov=app --cov-branch`, then `coverage report --include=app/eligibility.py --fail-under=100`), `docker` (buildx builds of both images, `push: false`, GHA cache).

## Data Models

```mermaid
erDiagram
    ADVISORS ||--o{ CUSTOMERS : "is assigned"
    CUSTOMERS ||--o{ POLICIES : holds
    PRODUCTS ||--o{ POLICIES : "sold as"
    PRODUCTS ||--o{ DOCUMENT_CHUNKS : "described by"
    CUSTOMERS ||--o{ PITCHES : receives
    ADVISORS ||--o{ PITCHES : owns
```

All tables have `id bigint identity` primary keys and `created_at` / `updated_at timestamptz` unless noted.

| Table | Columns and constraints |
|---|---|
| `advisors` | `advisor_code` unique (`ADV-001`), `full_name`, `email` (synthetic), `region` |
| `customers` | `customer_ref` unique (`CUST-0001`), `advisor_id` FK indexed, `full_name`, `date_of_birth date`, `email`, `phone`, `city` (never sent to the LLM), `occupation`, `marital_status` check, `dependents smallint >= 0`, `annual_income numeric(14,2) >= 0`, `risk_tier` check LOW/MEDIUM/HIGH, `financial_goals text[]` |
| `products` | `code` unique, `name` unique, `category`, `risk_tier`, `min_age`/`max_age smallint` with `0 <= min_age <= max_age <= 120`, `min_annual_income numeric(14,2) >= 0`, `conflicting_categories text[]`, `brochure_file` |
| `policies` | `policy_number` unique, `customer_id` FK indexed, `product_id` FK, `status` check ACTIVE/LAPSED/CANCELLED/MATURED, `start_date`, `end_date` null, `sum_assured numeric(14,2)`, `annual_premium numeric(12,2)` |
| `pitches` | `thread_id uuid` unique, `customer_id` FK, `advisor_id` FK, index `(customer_id, approved_at desc)`, `status` check approved/edited, `headline`, `draft_text`, `final_text`, `advisor_edit_diff` null, `recommended_product_ids bigint[]`, `citations jsonb` (chunk_id, chunk_key, product_id, product_code, section, quote), `compliance_attempts smallint` 1 to 3, `compliance_history jsonb`, `generation_latency_ms int`, `input_tokens int`, `output_tokens int`, `estimated_cost_usd numeric(12,6)`, `llm_provider`, `llm_model`, `created_at` (draft passed compliance), `approved_at`. No credential column exists. |
| `document_chunks` | `chunk_key` unique, `product_id` FK on delete cascade with B-tree index, `source_file`, `section`, `chunk_index smallint`, `content`, `content_hash char(64)`, `embedding vector(384) not null` with HNSW cosine index |

### Synthetic Product Catalog (USD, illustrative)

| Code | Name | Category | Risk | Age | Min income | Conflicts |
|---|---|---|---|---|---|---|
| BALANCED-ULIP | Balanced Growth ULIP | ulip | MEDIUM | 21-55 | 45,000 | ulip |
| CHILD-EDU | BrightFuture Education Plan | endowment | MEDIUM | 25-50 | 35,000 | none |
| CRITICAL-CARE | CriticalCare Shield | critical_illness | LOW | 25-60 | 30,000 | critical_illness |
| EQUITY-ULIP | Equity Growth ULIP | ulip | HIGH | 21-50 | 70,000 | ulip |
| FAMILY-TERM | FamilyGuard Term Plus | term_life | LOW | 21-60 | 40,000 | term_life |
| HEALTH-BASIC | CareFirst Health Basic | health | LOW | 18-65 | 15,000 | health |
| HEALTH-PREMIER | CareFirst Health Premier | health | LOW | 18-60 | 50,000 | health |
| INCOME-SHIELD | IncomeShield Disability Cover | disability | LOW | 18-60 | 20,000 | disability |
| RETIRE-INCOME | GoldenYears Retirement Income | annuity | LOW | 45-75 | 50,000 | annuity |
| TERM-SHIELD | TermShield Life Cover | term_life | LOW | 18-65 | 25,000 | term_life |
| WEALTH-PLUS | WealthPlus Market-Linked Plan | investment | HIGH | 30-60 | 100,000 | investment |
| WHOLE-LIFE | Heritage Whole Life | whole_life | LOW | 25-70 | 60,000 | whole_life |

Example eval case: a MEDIUM-risk customer with income 80,000 and no policies who turns 65 on 2025-01-01 expects `["HEALTH-BASIC", "RETIRE-INCOME", "TERM-SHIELD", "WHOLE-LIFE"]` eligible, `CHILD-EDU: [AGE_ABOVE_MAX]`, and `WEALTH-PLUS: [AGE_ABOVE_MAX, INCOME_BELOW_MIN, RISK_TIER_MISMATCH]`. Each case stores `case_id`, `customer_ref`, `as_of`, `tags`, `description`, `expected_eligible`, `expected_ineligible`.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system: a formal statement about what the system should do. Properties bridge human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Eligibility is deterministic and order-independent
*For any* customer, policies, catalog, and As_Of_Date, calling `evaluate` twice, or with policies and products shuffled, returns equal reports with both lists sorted by product code.
**Validates: Requirements 6.1, 6.10**

### Property 2: Eligibility matches the rule definitions
*For any* inputs, a product is eligible exactly when age is within `[min_age, max_age]`, income is at least the minimum, no ACTIVE policy is for the same product or a conflicting category, and product risk does not exceed customer risk; an ineligible product's codes are exactly the violated conditions in rule order.
**Validates: Requirements 6.2, 6.4, 6.5, 6.6, 6.8, 6.9**

### Property 3: Age counts completed years
*For any* date of birth and As_Of_Date on or after it, `age_on` equals the number of birthdays in `(dob, as_of]` (29 February birthdays fall on 1 March in non-leap years), is never negative, and never decreases as As_Of_Date increases.
**Validates: Requirements 6.2, 6.3**

### Property 4: Non-active policies never affect eligibility
*For any* inputs, adding or removing LAPSED, CANCELLED, or MATURED policies leaves the report unchanged.
**Validates: Requirements 6.7**

### Property 5: Higher income never removes eligibility
*For any* inputs and any increase in income, the new eligible set is a superset of the old one.
**Validates: Requirements 6.4**

### Property 6: Retrieval never leaks ineligible chunks
*For any* stored chunks, eligible subset, query vector, and `top_k` in 1 to 20, every result belongs to the eligible set, the count is `min(top_k, eligible chunks)`, and results are sorted by distance then chunk ID; an empty set returns `[]` without a query.
**Validates: Requirements 8.1, 8.2, 8.4, 8.5**

### Property 7: Chunking is deterministic and bounded
*For any* brochure, chunking twice gives identical chunks, every chunk is at most `max_chars`, chunk keys are unique, and every sentence of every section appears in at least one chunk.
**Validates: Requirements 4.4, 4.5**

### Property 8: Seeding is idempotent
*For any* valid seed dataset, two Seeder runs leave the same table snapshot as one run, and the second run reports zero inserts, updates, deletes, and embeddings.
**Validates: Requirements 4.2, 4.3, 4.6**

### Property 9: Prohibited claims are always caught
*For any* draft containing a Prohibited_Claim with arbitrary casing, whitespace, and surrounding text, `check_draft` reports `PROHIBITED_CLAIM`.
**Validates: Requirements 11.1**

### Property 10: Verbatim quotes pass and fabricated quotes fail
*For any* retrieved chunk and any substring of at least 20 characters with perturbed case and whitespace, no `QUOTE_NOT_FOUND` is reported; for any quote that is not a normalized substring, it is.
**Validates: Requirements 11.4**

### Property 11: Ineligible products are always rejected
*For any* draft that recommends an ID outside the eligible set or names an ineligible product, `check_draft` reports `INELIGIBLE_PRODUCT`.
**Validates: Requirements 7.3, 7.4**

### Property 12: Ungrounded figures are rejected
*For any* percentage or currency figure absent from chunks and profile, inserting it yields `UNGROUNDED_FIGURE`; a figure copied from a chunk in any supported format does not.
**Validates: Requirements 11.7**

### Property 13: Compliance checking is deterministic
*For any* inputs, `check_draft` returns equal results with issues in the same order on every call.
**Validates: Requirements 11.9**

### Property 14: Retries are bounded
*For any* scripted sequence of pass and fail outcomes, the model is called at most 3 times; the run reaches `human_approval` exactly when one of the first 3 drafts passes, otherwise it ends `compliance_failed` with 3 history entries.
**Validates: Requirements 11.10, 11.11, 11.12**

### Property 15: Only eligible data reaches the model
*For any* customer and catalog, no prompt sent to the scripted model contains an ineligible product's name, code, or chunk, or the customer's email, phone, address, or date of birth.
**Validates: Requirements 7.1, 7.2, 10.4**

### Property 16: Credentials are never persisted or logged
*For any* random API key, after a run to the interrupt and an approval, the key appears in no serialized checkpoint or checkpoint metadata, state value, `pitches` row, HTTP response, or captured log line.
**Validates: Requirements 9.6, 12.6, 13.7, 17.7**

### Property 17: Missing headers are always rejected
*For any* non-empty subset of LLM_Headers removed or blanked, `POST /pitches/generate` returns 400 naming exactly those headers and the workflow is never invoked.
**Validates: Requirements 13.2**

### Property 18: Approval writes exactly one record
*For any* number of sequential or concurrent approvals of one thread, exactly one Pitch_Record exists, and its status is `edited` exactly when the trimmed edit differs from the trimmed draft body.
**Validates: Requirements 12.3, 12.4, 12.8**

### Property 19: Redaction removes secrets
*For any* nested log event containing sensitive keys, registered secrets inside strings, or known key formats, the rendered JSON contains none of the secret values.
**Validates: Requirements 17.7**

### Property 20: Cost estimation is exact
*For any* token counts and known prices, cost equals `in * p_in / 1e6 + out * p_out / 1e6` in `Decimal`, is non-negative, and sums across calls; unknown models give 0 with `pricing_known=false`.
**Validates: Requirements 17.5**

### Property 21: Data generation is reproducible
*For any* seed, two generator runs produce byte-identical files and no brochure matches a Prohibited_Claim pattern.
**Validates: Requirements 3.2, 3.6**

## Error Handling

| Condition | REST | GraphQL |
|---|---|---|
| Missing or empty LLM header (incl. Azure endpoint) | 400 `missing_llm_headers` | n/a |
| Unsupported provider | 400 `unsupported_llm_provider` | n/a |
| Invalid body or arguments | 422 `validation_error`, no input echo | `BAD_USER_INPUT` |
| Customer not found | 404 `customer_not_found` | null + `NOT_FOUND` |
| Thread not found | 404 `thread_not_found` | null + `NOT_FOUND` |
| Thread not paused at approval | 409 `not_awaiting_approval` | `CONFLICT` |
| Provider rejects credentials | 502 `llm_auth_failed` | n/a |
| Provider rate limit | 429 `llm_rate_limited`, `Retry-After` when given | n/a |
| Other provider error or timeout | 502 `llm_provider_error` | n/a |
| Unparseable model output | counted as attempt with `MALFORMED_OUTPUT` | n/a |
| Three failed compliance attempts | 200, status `compliance_failed`, all issues | n/a |
| No eligible products | 200, status `no_eligible_products`, reasons | `eligible: []` |
| Postgres or Redis down | 503 `dependency_unavailable` | `INTERNAL_SERVER_ERROR` |
| Redis down for embedding cache only | no error; compute directly, log warning | n/a |
| Anything else | 500 `internal_error` | `INTERNAL_SERVER_ERROR` |
| Dimension mismatch, migration or seed failure | container exits non-zero | n/a |

A run that fails at the provider keeps its checkpoint at the failing node; that thread is abandoned (approve returns 409) and the client starts a new one.

## Security Considerations

- **Key path:** header, `SecretStr`, secret registry, `get_secret_value()` only inside `build_chat_model`, model object in runtime context, discarded after the request. Never in state, `configurable`, Postgres, Redis, logs, or responses. Only `thread_id` goes into `configurable`, because checkpointers copy primitive `configurable` values into metadata.
- **Logs:** redaction processor plus registry; Uvicorn access logs exclude headers; LangChain verbose/debug off; LangSmith tracing not configured.
- **Exposure:** ports bound to `127.0.0.1`; no authentication (non-goal); README warns against public exposure.
- **Input handling:** Pydantic validation, GraphQL depth and limit caps, SQLAlchemy bound parameters only (including the query vector).
- **Prompt injection:** sources are marked as data in the prompt, and the compliance gate is deterministic, so it does not depend on model obedience.
- **Containers and CI:** non-root slim images, no secrets in images or CI, read-only workflow permissions.
- **Data:** 100% synthetic; contact fields never reach the LLM.

## Testing Strategy

Tools: `pytest`, `pytest-asyncio` (auto mode), `pytest-cov` (branch), `hypothesis` (at least 100 examples per pure property, 25 for DB-backed ones), `httpx.AsyncClient` with `ASGITransport`, `ruff`.

| Layer | Files | Needs |
|---|---|---|
| Pure unit and property | `test_eligibility`, `test_compliance`, `test_llm_factory`, `test_observability`, chunker and generator parts of `test_seeding` | nothing |
| Database integration | `test_retriever`, `test_graphql`, seeding idempotency, persistence in `test_agent_graph` | `TEST_DATABASE_URL` |
| Agent | `test_agent_graph` with `InMemorySaver` and `ScriptedChatModel` | DB for persistence cases |
| Redis restart | `test_agent_graph::test_resume_after_restart` builds the graph twice on one Redis | `TEST_REDIS_URL` |
| API | `test_api` with fakes injected through app state | DB optional |

- **Fakes (`tests/fakes.py`):** `ScriptedChatModel(outcomes)` whose `with_structured_output(schema, include_raw=True)` returns a runnable that yields `{"raw": AIMessage(usage_metadata=...), "parsed": draft or None, "parsing_error": ...}` per outcome and records prompts; `FailingChatModel(status_code)`; `FakeEmbedder` with optional fixed text-to-vector mapping.
- **Database:** a session fixture runs `alembic upgrade head` on the test database; tests insert minimal fixtures in a rolled-back transaction; seeding tests truncate before and after. Tests skip with a reason when `TEST_DATABASE_URL` or `TEST_REDIS_URL` is unset; CI always sets both.
- **Coverage gate:** `app/eligibility.py` at 100% line and branch.
- **Evals:** `scripts/run_evals.py` runs manually against the seeded stack, not in CI.

## Tradeoffs

| Concern | pgvector (chosen) | Qdrant | Pinecone |
|---|---|---|---|
| Consistency | Same ACID transaction as product and policy data | Separate store; dual writes | Separate SaaS; dual writes |
| Filtering | Full SQL with joins; iterative scans for filtered HNSW | Payload filters built into its HNSW | Metadata filters, limited expressiveness |
| Operations | No extra service; Alembic, backups, and tooling shared | Extra container and backups | Managed, but external account and keys |
| Cost | $0 locally | $0 self-hosted | Free tier limits, then paid |
| Scale | Fine to millions of vectors on one node | Horizontal scaling, quantization | Serverless scaling |
| Data residency | Stays in the local database | Self-hosted | Data leaves the environment |

At a few hundred chunks pgvector is more than sufficient. Qdrant becomes attractive past tens of millions of vectors or heavy filtered-search load.

Other tradeoffs: generation is synchronous inside the request (simple; a background job with polling would suit slow models); Redis checkpointing follows the spec, though the Postgres saver would remove a dependency; the Eval_Harness runs in-process for control over `as_of` and checkpointing, at the cost of not exercising HTTP.

## Open Questions

1. Advisor edits are saved as written and not re-checked. Should approval run the Prohibited_Claim check on edited text and store flags, or block the approval?
2. `compliance_failed` and `no_eligible_products` runs are logged and stay in the checkpoint but are not written to Postgres. Is a database audit row needed?
3. Cost estimates use USD list prices per provider and model. Is another currency or a configurable price file needed?
