# Implementation Plan: Smart Pitch Agent

## Overview

The plan builds the system bottom-up: scaffolding and schema first, then the pure eligibility engine, synthetic data and seeding, retrieval, the LLM factory and observability, the LangGraph workflow, the REST and GraphQL APIs, the UI, containers, evals, CI, and documentation. Each task leaves the code runnable and tested. Requirement references point to `requirements.md`; property numbers point to the Correctness Properties in `design.md`.

Work was delivered in three passes, and **all three are complete**: Pass 1 (task groups 1 to 6), Pass 2 (7 to 14), and Pass 3 (15 to 20). CI lints, runs the full test suite against PostgreSQL and Redis Stack, builds both images, starts the Compose stack from empty volumes, runs the stack smoke test and the offline evaluation, and fails on any error. A polish pass after Pass 3 wrote the remaining optional property tests (7.3, 9.5, 10.4, and 10.9), so every task below is checked; the last note lists its other changes.

## Tasks

- [x] 1. Set up project scaffolding and configuration
  - [x] 1.1 Create the project skeleton and tooling
    - Every directory and file in the required folder structure, with docstring stubs for modules built in later passes
    - `pyproject.toml` for Python 3.12 managed by `uv` (`package = false`), runtime dependencies, `dev` and `ui` dependency groups, ruff (lint and format, `.kiro/` excluded), pytest (`asyncio_mode = "auto"`, `pythonpath = ["."]`, `db` and `redis` markers), and branch coverage
    - `.gitignore`, `.dockerignore`, `.env.example` with non-secret defaults only (`ELIGIBILITY_AS_OF=2025-01-01`), and a short `README.md`
    - _Requirements: 1.6, 21.5_
  - [x] 1.2 Implement `app/config.py`
    - `Settings(BaseSettings)` with every setting in the design, range validation, and no field for LLM credentials; cached `get_settings()`
    - _Requirements: 4.4, 5.2, 8.2, 10.7, 13.8_
  - [x] 1.3 Add the `Generate artifacts` workflow
    - `.github/workflows/generate-data.yml` regenerated and committed `uv.lock` and `data/` while nothing could run locally; it was the only workflow with write access and was removed in 18.1
    - _Requirements: 3.2, 3.4_

- [x] 2. Build the database layer and migrations
  - [x] 2.1 Implement `app/database.py` and `app/models.py`
    - Async engine with asyncpg and `pool_pre_ping`; `async_sessionmaker(expire_on_commit=False)`
    - ORM classes on an abstract `Row` base with the naming convention, foreign keys, check constraints, unique constraints, `lazy="raise"` relationships, and `EMBEDDING_DIM = 384`
    - `pitches` holds every outcome: `status` in `approved`, `rejected_compliance`, `no_eligible_products`; nullable draft and approval fields; `advisor_edited`; `eligibility_result`; and a check that approved rows have final text and an approval time
    - `to_facts()` / `to_rules()` adapters into eligibility dataclasses
    - _Requirements: 2.3, 2.5, 2.6, 2.7, 2.8, 12.7_
  - [x] 2.2 Configure Alembic and write the initial migration
    - `alembic.ini`, async `alembic/env.py` (URL from `sqlalchemy.url` or `Settings`), lint-clean `script.py.mako`
    - `0001_initial_schema`: `CREATE EXTENSION IF NOT EXISTS vector`, the six tables, `ix_document_chunks_embedding_hnsw` (`vector_cosine_ops`), `ix_document_chunks_product_id`, and `(customer_id, created_at DESC)` on `pitches`; downgrade drops the tables and leaves the extension
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.9_
  - [x] 2.3 Add database fixtures and migration tests
    - Session fixture that runs `alembic upgrade head` on `TEST_DATABASE_URL` and skips with a reason when it is unset; `clean_engine` truncates application tables around a test
    - `tests/test_migrations.py`: tables, extension, HNSW definition, `vector(384)` column, the approved-row check constraint, and a `downgrade base` / `upgrade head` round trip
    - _Requirements: 2.2, 2.3, 2.4, 2.7, 2.9, 19.7_

- [x] 3. Implement the deterministic eligibility engine
  - [x] 3.1 Implement `app/eligibility.py`
    - Enums, frozen dataclasses, `EligibilityInputError`; `age_on` by month/day comparison; `evaluate` running all five rules for every product with human-readable messages, sorted by product code; `to_dict()` for state and audit rows
    - Standard library only: no I/O, clock, randomness, or LLM
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 6.10, 6.11, 7.1_
  - [x] 3.2 Write unit tests in `tests/test_eligibility.py`
    - Age limits one year below, at, and above; birthday on the As_Of_Date; 29 February on 28 February and 1 March; income at, one cent below, and above the threshold; ACTIVE versus LAPSED, CANCELLED, MATURED; same product held with and without a conflicting category; every Risk_Tier pair; all five failures in rule order; sorting; invalid inputs; JSON output
    - Cross-check: the engine agrees with the generator's independent oracle on all 50 eval cases
    - CI enforces 100% line and branch coverage of `app/eligibility.py`
    - _Requirements: 6.2 to 6.11, 18.2, 19.2_
  - [x]* 3.3 Write property test for determinism and order independence
    - **Property 1: Eligibility is deterministic and order-independent**
    - **Validates: Requirements 6.1, 6.10**
  - [x]* 3.4 Cover the rule definitions across the full catalog
    - **Property 2: Eligibility matches the rule definitions** (exercised by the 50-case oracle cross-check)
    - **Validates: Requirements 6.2, 6.4, 6.5, 6.6, 6.8, 6.9**
  - [x]* 3.5 Write tests for age calculation
    - **Property 3: Age counts completed years** (parametrized edge cases, including leap days)
    - **Validates: Requirements 6.2, 6.3**
  - [x]* 3.6 Write property tests for non-active policies and income monotonicity
    - **Property 4: Non-active policies never affect eligibility**
    - **Property 5: Higher income never removes eligibility**
    - **Validates: Requirements 6.4, 6.7**

- [x] 4. Checkpoint: make sure all tests pass
  - CI (`ruff check`, `ruff format --check`, `pytest` with PostgreSQL and Redis Stack services, eligibility coverage gate) is green.

- [x] 5. Build the synthetic data generator
  - [x] 5.1 Generate the product catalog and brochures
    - 12 declarative `ProductSpec` entries with four distinct minimum ages, four maximum ages, and five income thresholds
    - Markdown brochures with front matter (`product_code`, `product_name`, `version`), the seven required `##` sections, concrete figures for grounding, a synthetic-data banner and disclosure, and a scan against the Prohibited_Claim patterns
    - _Requirements: 3.1, 3.3, 3.5, 3.6_
  - [x] 5.2 Generate advisors, customers, and policies
    - `random.Random(seed)` with built-in name lists; 4 advisors; 60 customers (50 scenario customers, 10 random demo profiles); ACTIVE, LAPSED, CANCELLED, and MATURED policies; `example.test` emails and 555-01xx phone numbers
    - `data/seed_data.json` with sorted keys and LF line endings
    - _Requirements: 3.1, 3.2, 3.3, 3.4_
  - [x] 5.3 Implement the reference oracle and the Eval_Dataset
    - `reference_oracle()` counts birthdays and evaluates rules as a lookup table without importing `app`
    - 50 cases with `case_id`, `customer_ref`, `as_of`, `age`, `description`, intent and outcome `tags`, `expected_eligible`, `expected_ineligible`
    - `check_coverage()` fails generation unless every Requirement 3.9 boundary is covered
    - _Requirements: 3.7, 3.8, 3.9_
  - [x] 5.4 Generate and commit the output
    - The `Generate artifacts` workflow ran the generator with `--seed 42 --as-of 2025-01-01` and committed `data/seed_data.json`, `data/seed_brochures/*.md` (12 files), `data/eval_dataset.json`, and `uv.lock`; CI now checks that `data/` matches the generator's output
    - _Requirements: 3.2, 3.4_
  - [x] 5.5 Write generator tests in `tests/test_seeding.py`
    - Volumes and statuses; every eval `customer_ref` exists; brochure template and prohibited-claim scan; boundary tags; the coverage check rejects incomplete cases; an AST check that the generator never imports `app`
    - _Requirements: 3.3, 3.5, 3.6, 3.7, 3.8, 3.9_
  - [x]* 5.6 Test reproducibility
    - **Property 22: Data generation is reproducible and complete** (two runs with the same seed are byte-identical)
    - **Validates: Requirements 3.2, 3.6, 3.9**

- [x] 6. Implement embeddings, chunking, and idempotent seeding
  - [x] 6.1 Implement `app/rag/chunker.py`
    - Front matter parsing without a YAML dependency, `##` sections (preamble dropped), sentence-aware windows with overlap, `chunk_key`, `embedding_text`, and a content hash over model name and embedded text
    - _Requirements: 4.4, 4.5_
  - [x]* 6.2 Write property test for chunking
    - **Property 7: Chunking is deterministic and bounded** (`tests/test_chunker.py`)
    - **Validates: Requirements 4.4, 4.5**
  - [x] 6.3 Implement `app/rag/embeddings.py` and test doubles
    - `Embedder` with injectable model, `dim`, `embed_passages`, async `embed_query`, Redis query cache with TTL, and fallback with an `embedding.cache_unavailable` warning; `vector_literal` for SQL casts
    - `FakeEmbedder`, `FakeTextModel`, `FakeRedis`, `UnavailableRedis` in `tests/fakes.py`; `tests/test_embeddings.py` covers cache hit, miss, outage, and helpers
    - _Requirements: 5.1, 5.2, 5.5, 5.6_
  - [x] 6.4 Implement `scripts/seed_db.py`
    - Validate all input before any write; one transaction under `pg_advisory_xact_lock`; per-table diff by natural key (insert new, update changed, leave unchanged rows untouched); chunk embeddings only for new or changed hashes; stale chunk deletion; `seed.completed` log with per-table counts; exit code 1 on `SeedError`
    - _Requirements: 4.1 to 4.11_
  - [x] 6.5 Write seeding integration tests
    - First run inserts everything; second run reports zero changes, computes zero embeddings, and leaves an identical table snapshot; an edited section re-embeds exactly one chunk; a removed section deletes its chunk; an embedding failure rolls everything back; a dimension mismatch is rejected; two concurrent runs serialize; unknown product codes and missing files are reported
    - _Requirements: 4.1, 4.2, 4.6, 4.7, 4.8, 4.9, 4.10_
  - [x]* 6.6 Test seeding idempotence
    - **Property 8: Seeding is idempotent** (snapshot comparison across two runs)
    - **Validates: Requirements 4.2, 4.3, 4.6**

- [x] 7. Implement eligibility-filtered retrieval
  - [x] 7.1 Implement `app/rag/retriever.py`
    - `RetrievedChunk`; `build_retrieval_query` from goals, age, marital status, dependents, Risk_Tier, and eligible categories only
    - `retrieve`: empty set returns `[]` without a query; `top_k` outside 1 to 20 raises `ValueError`; `SET LOCAL hnsw.iterative_scan = strict_order` then the two-level SQL from the design, with the query vector passed as text and cast
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_
  - [x] 7.2 Write `tests/test_retriever.py`
    - Fixture chunks for two products, inserted with SQL, whose unit vectors sit at known angles to the query
    - Results never include chunks outside the eligible set; order follows cosine distance with chunk-ID tie-break; `top_k` respected; `score = 1 - distance`; empty set issues no SQL; query text excludes name and contact details
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.6, 19.4_
  - [x]* 7.3 Write property test for retrieval filtering
    - **Property 6: Retrieval never leaks ineligible chunks**
    - `tests/test_db_properties.py` draws random eligible product subsets, `top_k` values, and query vectors over the seeded catalog; results come only from the eligible set, fill `top_k` whenever enough chunks exist, and are ordered by score
    - **Validates: Requirements 8.1, 8.2, 8.4, 8.5**

- [x] 8. Checkpoint: make sure all tests pass
  - Lint and the full suite pass in CI.

- [x] 9. Implement the LLM factory and observability
  - [x] 9.1 Implement `app/agent/llm.py`
    - `SUPPORTED_PROVIDERS`, `PROVIDER_ALIASES`, case-insensitive `normalize_provider`, `UnsupportedProviderError`, `LLMRequestConfig`
    - `build_chat_model` via `init_chat_model` with explicit `api_key`, temperature, `max_retries`, timeout, and Azure kwargs; `classify_provider_error`
    - _Requirements: 10.7, 13.3, 13.5, 13.6, 13.8_
  - [x] 9.2 Write `tests/test_llm_factory.py`
    - Monkeypatch `init_chat_model` to capture kwargs: aliases, casing, unsupported providers, Azure kwargs, a new instance per call, the header key passed even when decoy provider env vars exist; error classification for 401, 403, 429, 500 and Google-style exceptions
    - _Requirements: 13.3, 13.4, 13.5, 13.6, 13.8_
  - [x] 9.3 Implement `app/observability.py`
    - structlog JSON chain with stdlib integration; `RequestContextMiddleware`; request-scoped secret registry and `redact_secrets`; `PRICING_USD_PER_MTOK` (USD list prices, including both default UI models since the polish pass) and `estimate_cost`; `scripts/seed_db.py` uses the shared `configure_logging`
    - _Requirements: 17.1, 17.2, 17.5, 17.7_
  - [x] 9.4 Write `tests/test_observability.py`
    - One JSON object per line with timestamp, level, event, request ID; request ID echoed or generated; redaction of keys, registered secrets inside exception text, and key formats; cost for known and unknown models
    - _Requirements: 17.1, 17.2, 17.5, 17.7_
  - [x]* 9.5 Write property tests for redaction and cost
    - **Property 20: Redaction removes secrets**
    - **Property 21: Cost estimation is exact**
    - `tests/test_properties.py`: registered secrets nested anywhere in an event, unregistered `sk-`, `gsk_`, and `AIza` keys inside free text, and values under sensitive keys in any letter case never survive redaction; every priced model's estimate equals exact rational arithmetic and splits into its input and output parts; unknown models cost 0 with `pricing_known` false; both default UI models are priced
    - **Validates: Requirements 17.5, 17.7**

- [x] 10. Implement the compliance checker and the LangGraph workflow
  - [x] 10.1 Implement `app/agent/state.py`
    - `PitchState` with reducers; `DraftCitation`, `PitchDraft`; `PitchRunContext` with optional `llm`, injectable `clock`, and `persist`
    - _Requirements: 9.6, 10.1, 10.6, 18.9_
  - [x] 10.2 Implement `app/agent/compliance.py`
    - `normalize_text`, `extract_figures`, the Prohibited_Claim patterns in one tuple, `check_draft` with all eight checks plus `MALFORMED_OUTPUT`, and `check_edit` for advisor edits
    - _Requirements: 7.3, 7.4, 10.5, 11.1 to 11.9, 11.13, 12.4_
  - [x] 10.3 Write `tests/test_compliance.py`
    - A clean draft passes; one failing example per issue code; curly quotes and case differences still match; `$50k` equals `$50,000`; "guaranteed death benefit" is allowed while "guaranteed returns" is not; stable issue order; `check_edit` rejects an edit that adds a banned phrase, a new figure, or an ineligible product name; the generator's pattern list equals the compliance list
    - _Requirements: 7.3, 7.4, 11.1 to 11.9, 12.4, 12.5_
  - [x]* 10.4 Write property tests for the compliance checker
    - **Property 9: Prohibited claims are always caught**
    - **Property 10: Verbatim quotes pass and fabricated quotes fail**
    - **Property 11: Ineligible products are always rejected**
    - **Property 12: Ungrounded figures are rejected**
    - **Property 13: Compliance checking is deterministic**
    - Property 9 and the verbatim half of Property 10 are in `tests/test_compliance.py`. `tests/test_properties.py` adds fabricated quotes, an ineligible product's name or code in any letter case and position, an ineligible recommended product ID, random ungrounded amounts and percentages, and determinism over random drafts
    - **Validates: Requirements 7.3, 7.4, 11.1, 11.4, 11.7, 11.9, 12.4**
  - [x] 10.5 Implement `app/agent/prompts.py`
    - System prompt, user prompt (no contact details, date of birth, or ineligible product names and codes), and retry suffix with the previous issues
    - _Requirements: 7.1, 7.2, 10.2, 10.3, 10.4_
  - [x] 10.6 Implement `app/agent/graph.py`
    - The six workflow nodes plus `record_outcome`, wrapped by `node_timer`; pure routers; `generate_pitch` with structured output and usage accumulation; `compliance_check` setting status, `drafted_at`, and latency
    - `human_approval` calls `interrupt` first, then writes the `approved` record (`advisor_edited` and diff when the text changed); `record_outcome` writes `rejected_compliance` and `no_eligible_products` records; both use `INSERT ... ON CONFLICT (thread_id) DO NOTHING` and honor `persist`
    - `build_graph(checkpointer)`; `PitchService` logs the `workflow.run.summary` event after each generate and approve call
    - _Requirements: 7.5, 9.1 to 9.5, 10.1, 10.5, 10.6, 10.8, 11.10, 11.11, 11.12, 12.1 to 12.3, 12.6 to 12.10, 17.3, 17.4, 17.6_
  - [x] 10.7 Write `tests/test_agent_graph.py` with the scripted fake model
    - `ScriptedChatModel` and `FailingChatModel` in `tests/fakes.py`; `InMemorySaver`
    - Success path pauses at `human_approval` with no Pitch_Record; one failure then a pass; three failures write one `rejected_compliance` record with 3 history entries; malformed output counts as an attempt; no eligible products writes one `no_eligible_products` record without Retriever or model calls
    - Resume without edits gives `approved` with `advisor_edited` false; resume with a compliant edit gives `approved` with a diff; a repeated resume keeps one record; latency excludes the approval wait; usage sums across retries; a provider failure stops the run without a record; `persist=False` writes nothing
    - _Requirements: 7.5, 10.5, 10.6, 10.8, 11.10 to 11.12, 12.1 to 12.3, 12.6, 12.9, 12.10, 18.9, 19.5_
  - [x] 10.8 Wire and test the Redis checkpointer
    - `redis_checkpointer(redis_url)` in `app/agent/checkpoint.py` creates `AsyncRedisSaver` and awaits `asetup()`; the integration test pauses a run, builds a second graph on the same Redis, resumes it, and scans every Redis key and value for the API key
    - The test uses Redis database 0, because RediSearch indexes exist only there
    - _Requirements: 9.5, 9.7, 9.8, 13.7_
  - [x]* 10.9 Write property tests for workflow guarantees
    - **Property 14: Retries are bounded and every outcome is recorded**
    - **Property 15: Only eligible data reaches the model**
    - **Property 16: Credentials are never persisted or logged**
    - `tests/test_db_properties.py` runs the workflow on the seeded database with the scripted model: random scripts of passing, prohibited, and malformed drafts (at most 3 attempts, then a pause on the first pass or one `rejected_compliance` record with 3 history entries); random customers (no ineligible product name or code, email, phone, date of birth, or last name in any prompt); random key formats (absent from state, every checkpoint, records, responses, and captured logs)
    - **Validates: Requirements 7.1, 7.2, 9.6, 10.4, 11.10 to 11.12, 12.8, 13.7, 17.7**

- [x] 11. Checkpoint: make sure all tests pass
  - The agent tests use `ScriptedChatModel`, `FailingChatModel`, and `FakeEmbedder`, so they need no network access or real keys.

- [x] 12. Implement the pitch service and REST API
  - [x] 12.1 Implement `app/pitch_service.py`
    - `generate`: customer check before model creation, new `uuid4` thread, `as_of` from settings or UTC today, model in runtime context and only `thread_id` in `configurable`, response mapping including `pitch_id` for terminal outcomes, provider errors as `LLMProviderError(kind)`
    - `approve`: `ThreadNotFound`, `NotAwaitingApproval`, `check_edit` on changed text raising `EditedPitchNotCompliant(issues)` without resuming, then `Command(resume=...)` with a context without a model
    - _Requirements: 9.6, 12.4, 12.5, 12.10, 13.6, 14.1, 14.2, 14.3, 14.5, 14.6_
  - [x] 12.2 Implement `app/schemas.py` and `app/api/routes.py`
    - Header dependency with optional headers, 400 `missing_llm_headers` and `unsupported_llm_provider`, Azure endpoint check, `SecretStr` wrapping, and secret registration
    - `POST /pitches/generate`, `POST /pitches/{thread_id}/approve` (no LLM headers; `edited_pitch` trimmed, 1 to 10,000 characters; 422 `edited_pitch_noncompliant` with issues), `GET /health` with four timed checks
    - Uniform error shape with optional `details`, 422 without input echo, 429 with `Retry-After`, 502 provider errors, 503 `dependency_unavailable`, a 500 catch-all in `RequestContextMiddleware` so the response keeps the request ID; header descriptions in OpenAPI
    - _Requirements: 13.1, 13.2, 13.4, 13.5, 13.9, 14.1 to 14.11_
  - [x] 12.3 Replace the Pass 1 `app/main.py`
    - Lifespan: logging, engine and session factory, Redis and checkpointer setup, Embedder load and dimension check against `EMBEDDING_DIM` and the column type, graph compilation, `PitchService`; clean shutdown; mount REST, `/graphql`, middleware, and handlers
    - Tests pass ready-made services to `create_app`; the full lifespan runs in the container and is verified by 16.4
    - _Requirements: 5.3, 9.5, 15.1, 17.2_
  - [x] 12.4 Write `tests/test_api.py`
    - Every combination of missing or blank LLM headers returns 400 and never invokes the workflow; unsupported provider; Azure without endpoint; unknown customer 404; approve 404, 409, 422 (validation and non-compliant edit, thread still paused); provider errors 502 and 429; health 200 and 503; error shape and request ID; the API key never appears in responses or captured logs
    - _Requirements: 12.5, 13.1, 13.2, 13.4, 13.5, 13.7, 14.2, 14.4 to 14.10, 19.6_
  - [x]* 12.5 Write property tests for header validation and approval
    - **Property 17: Missing headers are always rejected** (checked exhaustively over all 14 missing or blank header combinations)
    - **Property 18: Exactly one record per thread** (repeated and concurrent approvals)
    - **Property 19: Non-compliant edits never resume the workflow** (a rejected edit leaves the thread paused and writes no record)
    - Properties 18 and 19 are checked with examples, not randomized generation
    - **Validates: Requirements 12.3 to 12.6, 12.10, 13.2, 14.6**

- [x] 13. Implement the GraphQL API
  - [x] 13.1 Implement `app/graphql/schema.py`
    - Types, enums (including `PitchStatus` with all three outcomes), and scalars from the design; queries `customers`, `customer`, `recommendedProducts`, `pitchHistory`; mutation `approvePitch`
    - `NotFoundError` and `BadUserInputError` with `extensions.code`; non-compliant edits as `BAD_USER_INPUT` with `extensions.issues`; a `MaskErrors` subclass that logs the original error with the request ID and returns `INTERNAL_SERVER_ERROR`; `process_errors` is a no-op so expected errors are not logged as failures; `QueryDepthLimiter(max_depth=10)`; extensions passed as per-request factories; GraphiQL enabled
    - _Requirements: 15.1, 15.5 to 15.9, 15.11_
  - [x] 13.2 Implement `app/graphql/resolvers.py`
    - `get_context` with one session (queries serialized by `Database`), DataLoaders, `PitchService`, and settings; the request ID comes from the logging context bound by the middleware; resolvers that use `eligibility.age_on` and `eligibility.evaluate` without re-implementing rules; `pitchHistory` over every status, newest first; ID and `limit` validation
    - _Requirements: 6.12, 15.2 to 15.8, 15.10_
  - [x] 13.3 Write `tests/test_graphql.py`
    - Success path for every query and the mutation; `NOT_FOUND`, `BAD_USER_INPUT` (arguments and non-compliant edits), `CONFLICT`, and masked `INTERNAL_SERVER_ERROR` with the original logged; depth limit; a constant SQL statement count when resolving policies and products for many customers
    - _Requirements: 15.2 to 15.11, 19.3_

- [x] 14. Checkpoint: make sure all tests pass
  - CI: the suite passes with no skipped tests, and `app/eligibility.py` has 100% line and branch coverage.

- [x] 15. Build the Advisor UI
  - [x] 15.1 Replace the placeholder `ui/app.py`
    - Sidebar with provider, editable model suggestion, masked key, and Azure endpoint and API version; values only in `st.session_state`; no Streamlit caching anywhere in the UI
    - Customer select, profile and policies, eligibility tables with reasons, Generate button, editable draft, citation expanders (product, section, similarity, full chunk), all retrieved clauses, compliance attempts and issues, metrics, Approve button (disabled for `rejected_compliance` and `no_eligible_products` and after approval), non-compliant edit issues listed under the kept text, History tab with every status, error code and message display
    - `ui/api_client.py` holds the HTTP client: REST for generate and approve, GraphQL for reads, and one `ApiError` type for every failure
    - _Requirements: 16.1 to 16.8_
  - [x]* 15.2 Write Streamlit `AppTest` smoke tests
    - `tests/test_ui.py` runs the app with a fake API: profile and eligibility, generation waiting for the LLM settings, draft and sources and metrics, a non-compliant edit listing issues while keeping the text, approval disabled for both terminal statuses, error display, history, and a check that the key is never rendered and that no UI module uses Streamlit caching
    - `tests/test_ui_client.py` covers headers, the Azure fields, error parsing, GraphQL errors, and an unreachable API with `httpx.MockTransport`
    - _Requirements: 16.3, 16.6_

- [x] 16. Containerize the stack
  - [x] 16.1 Finalize `app/Dockerfile`
    - Multi-stage `uv sync --locked` into `/opt/venv`, the FastEmbed model (build arg `EMBEDDING_MODEL`) baked into `/opt/models`, slim non-root runtime with `HF_HUB_OFFLINE=1`, a writable `/srv/reports` for the eval harness, a `HEALTHCHECK` on `/health`, and the migrate, seed, serve command
    - _Requirements: 1.3, 1.6, 1.8, 5.4_
  - [x] 16.2 Finalize `ui/Dockerfile`
    - `uv sync --locked --only-group ui`, non-root, `PYTHONPATH=/srv`, a `HEALTHCHECK` on `/_stcore/health`, Streamlit on `0.0.0.0:8501`
    - _Requirements: 1.1, 1.6_
  - [x] 16.3 Write `docker-compose.yml`
    - `postgres` (`pgvector/pgvector:0.8.0-pg16`), `redis` (`redis/redis-stack:latest`, append-only), `api`, `ui`; health checks; `depends_on` with `service_healthy`; loopback-only ports; named volumes; optional `env_file`; no credentials
    - _Requirements: 1.1, 1.2, 1.4, 1.5, 1.6, 1.7, 1.9, 9.8_
  - [x] 16.4 Verify the stack end to end
    - CI runs `docker compose up --wait` from empty volumes, then `scripts/stack_smoke.sh`: health of all four checks; the `app.started` event (FastEmbed loaded, embedding dimension verified, Redis checkpointer set up); `redis-cli MODULE LIST` shows `search` and `ReJSON` and the checkpoint indexes exist; the first `seed.completed` embedded the brochures; 400 without LLM headers; GraphQL lists 60 customers
    - It pauses two threads, restarts the `api` container, confirms the second seed changed nothing, approves a thread paused before the restart, rejects a non-compliant edit with 422 (that thread is approved afterwards), refuses a second approval with 409, finds both records in `pitchHistory`, and checks that the UI serves
    - Deviation: the threads are drafted by the scripted model (`tests/stack_pause.py`) because CI has no LLM key; generation with a live free-tier key has not been run
    - _Requirements: 1.3, 1.4, 1.8, 4.2, 9.7, 9.8_

- [x] 17. Implement the evaluation harness
  - [x] 17.1 Implement `scripts/run_evals.py`
    - `--dataset`, `--out`, `--top-k`, `--limit`, `--delay`, `--provider`, `--model`, and the Azure flags; key from `LLM_API_KEY` or `getpass`, never an argument, and registered for redaction; the real workflow with `InMemorySaver` and `persist=False`, stopping before `generate_pitch` offline and at the approval interrupt with an LLM
    - Eligibility accuracy, retrieval precision and leaked chunks, goal-topic coverage of the top-k chunks (added in the polish pass; see the notes), run latency (mean, p50, p95 by nearest rank), and with an LLM the compliance and first-attempt pass rates, generation latency, tokens, cost, and provider errors; LLM metrics marked skipped without credentials; Markdown and JSON reports with per-case results, every mismatch, and every missed goal; exit 1 below 100% eligibility accuracy or when any ineligible chunk is retrieved
    - _Requirements: 18.1 to 18.9_
  - [x]* 17.2 Write unit tests for the eval metrics in `tests/test_evals.py`
    - Nearest-rank percentiles, mismatch reporting, precision and leaked chunks, goal-topic scoring (covered, missed, unaddressed, and unscored goals; product names and word fragments do not match; every rubric entry matches a brochure), the exit code, no key argument, and database runs offline and with the scripted model that score all 50 cases and write no Pitch_Records
    - _Requirements: 18.2, 18.3, 18.5, 18.6, 18.8, 18.9_
  - [x] 17.3 Run the offline eval against the seeded stack
    - CI runs it inside the `api` container with the real FastEmbed model: 100% eligibility accuracy (50 of 50), 100% retrieval precision over 46 cases, 0 of 276 retrieved chunks from ineligible products, goal-topic coverage 75.0% (57 of 76 goals in 43 cases), run latency 27.2 / 28.7 / 33.3 ms (mean, p50, p95); recorded in the README, uploaded as the `eval-report` artifact, shown as notices on the run page, and followed by a check that no record was written
    - _Requirements: 18.1, 18.2, 18.3_

- [x] 18. Add continuous integration
  - [x] 18.1 Finalize `.github/workflows/ci.yml`
    - Read-only permissions and no secrets; bash with `pipefail` for every step; `uv sync --locked`; actions on Node 24 (`actions/checkout@v5`, `astral-sh/setup-uv@v10.4.2`, `docker/setup-buildx-action@v4`, `docker/build-push-action@v7`, `actions/upload-artifact@v7`)
    - Jobs: `lint` (ruff check and format), `test` (pytest with the `ui` group against PostgreSQL and Redis Stack services, the eligibility coverage gate, failure and warning annotations), and `docker` (data freshness check, both images built with GHA cache and loaded, compose stack smoke test, offline eval with its report shown as notices and uploaded as an artifact, container logs on failure)
    - `generate-data.yml`, the temporary `contents: write` workflow, is removed
    - _Requirements: 19.1, 20.1 to 20.5_
  - [x] 18.2 Confirm a green run on a pull request
    - This task list was merged through a pull request after CI passed on the `pull_request` event
    - _Requirements: 20.1, 20.3_

- [x] 19. Write the documentation
  - [x] 19.1 Expand `README.md`
    - Mermaid diagrams of the services and the workflow; pgvector versus Qdrant and Pinecone; quickstart; free-tier Groq and Gemini keys; `curl` examples with the LLM headers for generation, approval, and a rejected edit; the UI walkthrough; REST endpoints, headers, and error codes; GraphQL examples; key handling; evaluation commands and CI results; development and CI; a warning not to expose the unauthenticated stack
    - _Requirements: 21.1 to 21.5_

- [x] 20. Final checkpoint: verify the acceptance criteria
  - Clean `docker compose up` with migrations and idempotent seeding: CI stack job (16.4)
  - Deterministic eligibility at 100% coverage: coverage gate, and 50 of 50 eval cases match
  - SQL-level product filtering: retriever tests and 0 leaked chunks in the eval
  - Pause, resume, and persistence: agent tests, the Redis restart test, and approval after an API restart in the stack test; the UI flow through `AppTest` with a fake API
  - Audit records for every outcome: agent and GraphQL tests
  - GraphQL results: GraphQL tests and stack test queries
  - `pytest` green with no live keys, and CI running ruff and pytest: every CI run
  - README content: 19.1
  - Not verified: a pitch generated by a live provider, because no key was available; the UI has not been driven in a real browser

## Notes

- Tasks marked with `*` are optional property-based or smoke tests. The required unit, GraphQL, retrieval, agent, and API tests are not optional.
- Each task references the requirements it satisfies; property tests also name the design property they check.
- Database and Redis tests read `TEST_DATABASE_URL` and `TEST_REDIS_URL`; locally, start them with `docker compose up -d postgres redis` and use a separate test database, because the tests truncate application tables. `TEST_REDIS_URL` must point at database 0.
- Pass 2 differs from `design.md` in these places:
  - The Redis checkpointer helper lives in `app/agent/checkpoint.py`. The node wrapper is named `node_timer`, and `PitchService`, not the graph, logs `workflow.run.summary`.
  - `PitchService` accepts `model_factory`, `clock`, and `persist`, so tests inject the scripted model and the Eval_Harness can skip writes. Helpers shared by the workflow, API, and GraphQL tests live in `tests/support.py`.
  - Unhandled errors become the 500 `internal_error` response inside `RequestContextMiddleware`, because Starlette's last-resort handler runs outside user middleware and would drop the request ID.
  - GraphQL: `MaskUnexpectedErrors.anonymise_error` logs the original error and `PitchSchema.process_errors` does nothing. The schema adds `Advisor.customers` (batched by a `customers_by_advisor_id` DataLoader, and needed to build a query deep enough for the depth-limit test), `Product.summary`, and `Policy.endDate` and `annualPremium` to the SDL in the design.
- Pass 3 differs from `design.md` in these places:
  - The UI's HTTP client is a separate module, `ui/api_client.py`. Generate requests time out after 180 s (the design says 120 s) to leave room for up to three model calls; other calls time out after 30 s.
  - The UI suggests `openai/gpt-oss-120b` for Groq and `gemini-3.8-flash` for Gemini, because Groq retired its free Llama 3.3 models in August 2026. The polish pass added both to the price table, so their runs report `pricing_known: true`.
  - The eval harness also exits 1 when a retrieved chunk belongs to an ineligible product, which is stricter than Requirement 18.8. Offline, its latency metric is the run time up to retrieval.
  - The stack smoke test drafts pitches with the scripted model, so CI needs no key. `generate-data.yml` is gone; CI instead checks that `data/` matches the generator, and `uv sync --locked` fails if `uv.lock` is stale.
- The polish pass after Pass 3 changed these things:
  - `PRICING_USD_PER_MTOK` lists `openai/gpt-oss-120b` on Groq at $0.33 / $0.71 per million input / output tokens and `gemini-3.8-flash` at $1.50 / $7.50, Google's paid-tier price from 1 January 2027 ($0.75 / $3.75 until then; the free tier costs nothing). The table is static and has to be updated by hand.
  - Optional tasks 7.3, 9.5, 10.4, and 10.9 are written, in `tests/test_properties.py` (pure properties) and `tests/test_db_properties.py` (PostgreSQL properties: async Hypothesis tests with 15 examples each).
  - The eval harness reports goal-topic coverage, a relevance check that goes beyond Requirement 18, which asks only for retrieval precision. `GOAL_KEYWORDS` in `scripts/run_evals.py` maps each synthetic financial goal to topic and clause keywords; a goal counts as covered when a top-k chunk matches one, and goals that no eligible brochure mentions are left out. It is a heuristic, so it never affects the exit status. The first CI run measured 75.0% (57 of 76 goals).
  - CI shows the regenerated Markdown report as notices on the run page, because `reports/` is git-ignored; the `eval-report` artifact still holds both reports.
  - `docs/INTERVIEW_WALKTHROUGH.md` covers the main tradeoffs: pgvector versus Qdrant and Pinecone, deterministic rules before RAG, runtime context versus `config["configurable"]` for the API key, Redis database 0 for RediSearch, and Alembic rollback.
