# Requirements Document

## Introduction

The Smart Pitch Agent is a Dockerized advisory system that helps financial and insurance advisors produce compliant, personalized product pitches. It combines a deterministic Python eligibility engine with agentic retrieval-augmented generation (RAG) over synthetic product brochures stored in PostgreSQL with the `pgvector` extension. A LangGraph workflow drafts a pitch from eligible products only, checks the draft against compliance rules, and pauses for advisor approval. Every finished run, whether approved, rejected by compliance, or stopped because no product is eligible, is recorded in Postgres as an audit trail.

All data is synthetic. The whole stack runs locally through Docker Compose at no cost. The server holds no LLM credentials: the provider, model, and API key arrive with each generation request as HTTP headers, so advisors can use free-tier Groq or Gemini keys as well as OpenAI or Azure OpenAI through LangChain `init_chat_model`. Embeddings are computed locally on CPU with FastEmbed.

**Out of scope:** advisor authentication and authorization (advisor identity comes from the seeded data), real customer or product data, PDF brochure parsing (brochures are Markdown), cloud deployment, LLM-based compliance judging, and multi-tenant isolation.

## Glossary

- **Smart_Pitch_Agent**: The complete system described in this document.
- **API_Service**: The FastAPI application (`app/main.py`) that serves the REST_API and the GraphQL_API.
- **REST_API**: The REST endpoints `POST /pitches/generate`, `POST /pitches/{thread_id}/approve`, and `GET /health`.
- **GraphQL_API**: The Strawberry GraphQL endpoint mounted at `/graphql`.
- **Eligibility_Engine**: The deterministic rules module `app/eligibility.py`.
- **Eligible_Product_Set**: The product IDs that the Eligibility_Engine returns as eligible for one customer on one As_Of_Date.
- **As_Of_Date**: The calendar date used to compute a customer's age during eligibility evaluation.
- **Risk_Tier**: An ordered classification with values `LOW` < `MEDIUM` < `HIGH`. Customers have a Risk_Tier (risk tolerance) and products have a Risk_Tier (risk level).
- **Active_Policy**: A policy whose status is `ACTIVE`. Policies with status `LAPSED`, `CANCELLED`, or `MATURED` are not Active_Policies.
- **Brochure**: A synthetic Markdown document that describes exactly one product.
- **Document_Chunk**: A section-aware fragment of a Brochure, stored with its embedding in the `document_chunks` table.
- **Embedder**: The FastEmbed wrapper in `app/rag/embeddings.py`.
- **Retriever**: The pgvector similarity search module in `app/rag/retriever.py`.
- **Pitch_Workflow**: The LangGraph state graph defined in `app/agent/graph.py`.
- **Checkpointer**: The Redis-backed LangGraph checkpoint saver that persists Pitch_Workflow state between HTTP requests.
- **Thread_ID**: The UUID that identifies one Pitch_Workflow run and its checkpoints.
- **LLM_Factory**: The module `app/agent/llm.py` that builds a chat model from request headers with LangChain `init_chat_model`.
- **LLM_Headers**: The request headers `X-LLM-API-Key`, `X-LLM-Provider`, and `X-LLM-Model`.
- **Pitch_Draft**: The structured model output containing a headline, body text, recommended product IDs, and Citations.
- **Citation**: A reference from a Pitch_Draft to one retrieved Document_Chunk, made of the chunk ID and a verbatim quote from that chunk. The body refers to the n-th Citation with the inline marker `[n]`.
- **Compliance_Checker**: The deterministic checks in `app/agent/compliance.py`, run by the `compliance_check` node and again on advisor edits.
- **Prohibited_Claim**: A phrase pattern from the prohibited-claims list, such as "guaranteed returns" or "risk-free".
- **Pitch_Record**: A row in the `pitches` table that records the outcome of one finished Pitch_Workflow run.
- **Record_Status**: The outcome stored on a Pitch_Record: `approved`, `rejected_compliance`, or `no_eligible_products`.
- **Advisor_UI**: The Streamlit application in `ui/app.py`.
- **Seeder**: The script `scripts/seed_db.py`.
- **Data_Generator**: The script `scripts/generate_synthetic_data.py`.
- **Eval_Harness**: The script `scripts/run_evals.py`.
- **Eval_Dataset**: The file `data/eval_dataset.json` containing 50 synthetic evaluation cases.
- **CI_Pipeline**: The GitHub Actions workflow `.github/workflows/ci.yml`.
- **Logger**: The structlog-based JSON logging configured by the API_Service.

## Requirements

### Requirement 1: Containerized Local Stack

**User Story:** As a developer, I want the entire system to start with one Docker Compose command, so that I can run it locally at zero cost without manual setup.

#### Acceptance Criteria

1. THE Smart_Pitch_Agent SHALL define the services `postgres`, `redis`, `api`, and `ui` in `docker-compose.yml`.
2. THE `postgres` service SHALL use a PostgreSQL 16 image that ships the `pgvector` extension.
3. WHEN `docker compose up --build` is executed, THE `api` service SHALL apply all Alembic migrations and run the Seeder before it starts accepting HTTP requests.
4. THE `api` service SHALL start only after the `postgres` and `redis` services report healthy, and THE `ui` service SHALL start only after the `api` service reports healthy.
5. THE Smart_Pitch_Agent SHALL run the database, cache, embeddings, API, and UI locally without paid services or cloud accounts; the only external dependency SHALL be the LLM provider chosen per request.
6. THE `docker-compose.yml` file, the `.env.example` file, and the container images SHALL NOT contain LLM credentials.
7. THE `docker-compose.yml` file SHALL publish service ports on the loopback interface (`127.0.0.1`) only.
8. IF migrations or seeding fail during startup, THEN THE `api` service SHALL exit with a non-zero status instead of serving requests.
9. THE `postgres` and `redis` services SHALL store their data in named volumes so that data and pending checkpoints survive container restarts.

### Requirement 2: Database Schema and Migrations

**User Story:** As a developer, I want relational tables and the vector store managed by versioned migrations, so that the schema is reproducible in every environment.

#### Acceptance Criteria

1. THE Smart_Pitch_Agent SHALL create and change the tables `advisors`, `customers`, `products`, `policies`, `pitches`, and `document_chunks` only through Alembic migrations.
2. THE initial migration SHALL enable the `vector` extension before it creates the `document_chunks` table.
3. THE `document_chunks.embedding` column SHALL use the `vector` type with a dimension equal to the Embedder's output dimension.
4. THE initial migration SHALL create an HNSW index on `document_chunks.embedding` with the cosine distance operator class and a B-tree index on `document_chunks.product_id`.
5. THE schema SHALL enforce foreign keys from `customers` to `advisors`, from `policies` to `customers` and `products`, from `pitches` to `customers` and `advisors`, and from `document_chunks` to `products`.
6. THE schema SHALL enforce unique constraints on `advisors.advisor_code`, `customers.customer_ref`, `products.code`, `policies.policy_number`, `document_chunks.chunk_key`, and `pitches.thread_id`.
7. THE schema SHALL restrict `pitches.status` to the Record_Status values and SHALL require a final text and an approval timestamp on every `approved` Pitch_Record.
8. THE API_Service, the Seeder, and the Eval_Harness SHALL access the database through SQLAlchemy 2.0 async sessions.
9. WHEN `alembic downgrade base` is executed after `alembic upgrade head`, THE migration SHALL remove all application tables and indexes without error.

### Requirement 3: Synthetic Data Generation

**User Story:** As a developer, I want a script that generates every customer, policy, product, and brochure synthetically, so that the project never handles real personal or proprietary data.

#### Acceptance Criteria

1. THE Data_Generator SHALL produce only synthetic data, and every Brochure SHALL state that it is a synthetic document for demonstration purposes.
2. WHEN the Data_Generator runs twice with the same seed value, THE Data_Generator SHALL produce byte-identical output files.
3. THE Data_Generator SHALL produce at least 3 advisors, at least 50 customers, between 10 and 15 products, existing policies with a mix of `ACTIVE`, `LAPSED`, and `CANCELLED` statuses, and exactly one Brochure per product.
4. THE Data_Generator SHALL write relational seed data to `data/seed_data.json`, Brochures to `data/seed_brochures/<product_code>.md`, and evaluation cases to `data/eval_dataset.json`.
5. THE Data_Generator SHALL give each Brochure YAML front matter with `product_code`, `product_name`, and `version`, and `##` sections titled Overview, Key Benefits, Eligibility, Premiums and Charges, Exclusions, Claims Process, and Important Disclosures.
6. THE Data_Generator SHALL NOT write any Prohibited_Claim into a Brochure.
7. THE Data_Generator SHALL write exactly 50 Eval_Dataset cases, each with a case ID, a customer reference that exists in the seed data, an As_Of_Date, the expected eligible product codes, the expected failed rule codes for every ineligible product, and descriptive tags.
8. THE Data_Generator SHALL compute expected eligibility with its own reference oracle that does not import the `app` package, so that the Eval_Dataset is not derived from the code it evaluates.
9. THE Eval_Dataset SHALL include boundary cases for every eligibility rule: ages one year below, at, and one year above each distinct age limit in the catalog; a birthday falling on the As_Of_Date; a 29 February birthday evaluated on 28 February and 1 March of a non-leap year; income exactly at and one cent below each distinct income threshold; active versus lapsed conflicting policies; holding the same product; customers of every Risk_Tier evaluated against products of every Risk_Tier; and at least one customer with no eligible products.

### Requirement 4: Idempotent Seeding and Brochure Ingestion

**User Story:** As a developer, I want a seeding script that can run on every startup without duplicating data, so that restarts are safe and the database always matches the synthetic dataset.

#### Acceptance Criteria

1. WHEN the Seeder runs against an empty migrated database, THE Seeder SHALL insert all advisors, customers, products, and policies from `data/seed_data.json` and all Document_Chunks built from `data/seed_brochures/`.
2. WHEN the Seeder runs again with unchanged input files, THE Seeder SHALL leave the row count and content of every table unchanged.
3. THE Seeder SHALL upsert records by natural keys (advisor code, customer reference, product code, policy number, chunk key) and SHALL NOT depend on database-generated IDs.
4. THE Seeder SHALL split each Brochure into Document_Chunks at `##` section boundaries and SHALL split sections longer than the configured maximum chunk size (default 1,000 characters) into overlapping windows (default overlap 150 characters), breaking at sentence boundaries where possible.
5. THE Seeder SHALL store with each Document_Chunk its product ID, section title, chunk index, chunk key, source file name, content hash (SHA-256 of the embedding model name and the embedded text), and embedding.
6. WHEN a Document_Chunk's content hash is unchanged, THE Seeder SHALL keep the stored embedding without recomputing it.
7. WHEN a stored chunk key is no longer produced by the Brochures, THE Seeder SHALL delete that Document_Chunk.
8. THE Seeder SHALL perform all database writes of one run in a single transaction, so that a failed run leaves the database unchanged.
9. THE Seeder SHALL hold a PostgreSQL advisory lock for the duration of a run, so that concurrent runs execute one at a time.
10. IF a Brochure's front matter references a product code that is not in the seed data, THEN THE Seeder SHALL fail with an error that names the file and the product code.
11. WHEN a run completes, THE Seeder SHALL log the number of inserted, updated, unchanged, and deleted rows per table.

### Requirement 5: Local CPU Embeddings

**User Story:** As a developer, I want embeddings computed locally on CPU, so that ingestion and retrieval cost nothing and work without an embedding API.

#### Acceptance Criteria

1. THE Embedder SHALL compute all embeddings locally on CPU with FastEmbed and SHALL NOT call any remote embedding API.
2. THE Embedder SHALL use one configured model (default `BAAI/bge-small-en-v1.5`, 384 dimensions) for both Document_Chunks and queries, applying the model's passage encoding to chunks and its query encoding to queries.
3. WHEN the API_Service starts, THE API_Service SHALL verify that the Embedder's output dimension equals the dimension of the `document_chunks.embedding` column and SHALL refuse to start if they differ.
4. THE `api` image SHALL contain the embedding model files at build time, so that containers start without downloading the model.
5. WHEN a query embedding for the same model name and text is present in the Redis cache, THE Embedder SHALL return the cached vector instead of recomputing it.
6. IF Redis is unavailable for caching, THEN THE Embedder SHALL compute the embedding directly and log a warning.

### Requirement 6: Deterministic Eligibility Engine

**User Story:** As a compliance officer, I want product eligibility decided by explicit, testable Python rules, so that every recommendation can be explained and reproduced exactly.

#### Acceptance Criteria

1. THE Eligibility_Engine SHALL decide eligibility only from the customer profile, the customer's policies, the product catalog, and the As_Of_Date passed as arguments, and SHALL NOT perform I/O, read the system clock, use randomness, or call an LLM.
2. THE Eligibility_Engine SHALL compute age as completed years on the As_Of_Date and SHALL mark a product ineligible with rule code `AGE_BELOW_MIN` or `AGE_ABOVE_MAX` when that age is outside the product's inclusive `[min_age, max_age]` range.
3. WHEN a customer's birthday falls on the As_Of_Date, THE Eligibility_Engine SHALL count the new year of age on that date; a customer born on 29 February SHALL reach the next age on 1 March in non-leap years.
4. THE Eligibility_Engine SHALL compare annual income with the product's minimum annual income as exact decimals and SHALL mark the product ineligible with rule code `INCOME_BELOW_MIN` only when income is strictly below the minimum.
5. THE Eligibility_Engine SHALL mark a product ineligible with rule code `ALREADY_HOLDS` when the customer has an Active_Policy for that same product.
6. THE Eligibility_Engine SHALL mark a product ineligible with rule code `POLICY_CONFLICT` when the customer has an Active_Policy for a product whose category appears in the evaluated product's `conflicting_categories`.
7. THE Eligibility_Engine SHALL ignore policies that are not Active_Policies when evaluating the `ALREADY_HOLDS` and `POLICY_CONFLICT` rules.
8. THE Eligibility_Engine SHALL mark a product ineligible with rule code `RISK_TIER_MISMATCH` when the product's Risk_Tier is higher than the customer's Risk_Tier.
9. THE Eligibility_Engine SHALL evaluate every rule for every product and SHALL return, for each ineligible product, all failed rule codes with a human-readable explanation for each.
10. THE Eligibility_Engine SHALL return eligible and ineligible products sorted by product code, so that identical inputs produce identical output regardless of input order.
11. IF the customer's date of birth is after the As_Of_Date, the annual income is negative, or the annual income is not an exact decimal, THEN THE Eligibility_Engine SHALL raise an `EligibilityInputError` instead of returning a result.
12. THE Smart_Pitch_Agent SHALL implement eligibility logic only in `app/eligibility.py`; the Pitch_Workflow, the GraphQL_API, and the Eval_Harness SHALL consume its result and SHALL NOT re-implement any rule.

### Requirement 7: LLM Excluded from Eligibility Decisions

**User Story:** As a compliance officer, I want the language model to work only with products the rules engine has already approved, so that a model error can never put an ineligible product into a pitch.

#### Acceptance Criteria

1. THE Pitch_Workflow SHALL give the chat model only the products in the Eligible_Product_Set and the Document_Chunks retrieved for those products.
2. THE Pitch_Workflow SHALL NOT include the names, codes, or Document_Chunks of ineligible products in any prompt.
3. IF a Pitch_Draft recommends a product ID outside the Eligible_Product_Set, THEN THE Compliance_Checker SHALL fail the draft with issue code `INELIGIBLE_PRODUCT`.
4. IF a Pitch_Draft's headline or body mentions the name or code of a product outside the Eligible_Product_Set, THEN THE Compliance_Checker SHALL fail the draft with issue code `INELIGIBLE_PRODUCT`.
5. WHEN the Eligible_Product_Set is empty, THE Pitch_Workflow SHALL write a Pitch_Record with Record_Status `no_eligible_products` that stores the ineligibility reasons, and SHALL end without calling the Retriever or the chat model.

### Requirement 8: Eligibility-Filtered Clause Retrieval

**User Story:** As a compliance officer, I want clause retrieval restricted to eligible products inside the database query, so that the model never sees brochure text for products the customer cannot buy.

#### Acceptance Criteria

1. THE Retriever SHALL return only Document_Chunks whose product ID is in the Eligible_Product_Set, enforcing the filter in the `WHERE` clause of the same SQL statement that ranks chunks by cosine distance.
2. THE Retriever SHALL return at most `top_k` Document_Chunks (default 6, allowed range 1 to 20), ordered by ascending cosine distance with ties broken by ascending chunk ID.
3. THE Retriever SHALL return for each Document_Chunk its chunk ID, chunk key, product ID, product code, product name, section, content, and similarity score (1 minus cosine distance).
4. IF the Eligible_Product_Set is empty, THEN THE Retriever SHALL return an empty list without querying the database.
5. THE Retriever SHALL enable pgvector iterative index scans (`hnsw.iterative_scan = strict_order`) for the retrieval transaction, so that filtering does not return fewer than `top_k` chunks when enough matching chunks exist.
6. THE Pitch_Workflow SHALL build the retrieval query from the customer's financial goals, age, marital status, number of dependents, Risk_Tier, and the eligible product categories, and SHALL NOT include the customer's name or contact details.

### Requirement 9: Agent Workflow Orchestration and Checkpointing

**User Story:** As an advisor, I want pitch generation to run as a resumable workflow, so that a draft can wait for my review and resume later without losing state.

#### Acceptance Criteria

1. THE Pitch_Workflow SHALL execute the nodes `analyze_profile`, `check_eligibility`, `retrieve_clauses`, `generate_pitch`, `compliance_check`, and `human_approval` in that order on the success path, and SHALL route the `no_eligible_products` and `rejected_compliance` outcomes to a `record_outcome` node that writes their Pitch_Record.
2. WHEN `analyze_profile` runs, THE Pitch_Workflow SHALL load the customer profile and all of the customer's policies from PostgreSQL into the workflow state.
3. WHEN `check_eligibility` runs, THE Pitch_Workflow SHALL call the Eligibility_Engine and store the Eligible_Product_Set and the ineligibility reasons in the workflow state.
4. WHEN `retrieve_clauses` runs, THE Pitch_Workflow SHALL call the Retriever with the Eligible_Product_Set from the workflow state and store the returned Document_Chunks in the workflow state.
5. THE Pitch_Workflow SHALL save its state after every node through the Checkpointer in Redis, keyed by Thread_ID.
6. THE Pitch_Workflow SHALL store only JSON-serializable values in its state and SHALL receive the chat model through the LangGraph runtime context, never through the state or `config["configurable"]`.
7. WHEN the API_Service restarts while a Thread_ID is paused at `human_approval`, THE Pitch_Workflow SHALL resume that Thread_ID from its Redis checkpoint.
8. THE `redis` service SHALL use the `redis/redis-stack` image, which bundles the RedisJSON and RediSearch modules that the LangGraph Redis checkpointer requires.

### Requirement 10: Grounded Pitch Generation

**User Story:** As an advisor, I want a personalized pitch that cites the exact brochure clauses it relies on, so that I can verify every claim before I share it.

#### Acceptance Criteria

1. WHEN `generate_pitch` runs, THE Pitch_Workflow SHALL request a structured Pitch_Draft from the runtime chat model containing a headline, body text, between one and three recommended product IDs, and a list of Citations.
2. THE Pitch_Workflow SHALL instruct the chat model to use only the supplied customer profile, eligible products, and retrieved Document_Chunks, to mark each factual statement with an inline `[n]` reference to a Citation, and to avoid Prohibited_Claims.
3. WHEN `generate_pitch` runs after a failed compliance check, THE Pitch_Workflow SHALL include the previous attempt's compliance issues in the prompt.
4. THE Pitch_Workflow SHALL exclude the customer's email address, phone number, postal address, and full date of birth from all prompts, providing age instead of date of birth.
5. IF the chat model output cannot be parsed into a Pitch_Draft, THEN THE Pitch_Workflow SHALL record a failed compliance attempt with issue code `MALFORMED_OUTPUT`.
6. THE Pitch_Workflow SHALL record the input and output token counts of every chat model call and accumulate them across retries.
7. THE LLM_Factory SHALL create the chat model with the configured temperature (default 0.2) and the provider SDK's built-in retry for transient errors (default 2 retries).
8. IF the chat model call still fails after the SDK retries, THEN THE Pitch_Workflow SHALL stop the run and THE REST_API SHALL return the error mapped in Requirement 14.

### Requirement 11: Compliance Verification with Bounded Retries

**User Story:** As a compliance officer, I want every draft checked automatically for prohibited claims and unsupported facts, so that non-compliant pitches never reach an advisor for approval.

#### Acceptance Criteria

1. WHEN `compliance_check` runs, THE Compliance_Checker SHALL fail the draft with issue code `PROHIBITED_CLAIM` for each Prohibited_Claim pattern that matches the headline or body, using case-insensitive whole-word matching.
2. THE Compliance_Checker SHALL fail the draft with issue code `NO_CITATIONS` when the draft contains no Citations.
3. THE Compliance_Checker SHALL fail the draft with issue code `UNKNOWN_SOURCE` when a Citation references a chunk ID that was not retrieved in the current run.
4. THE Compliance_Checker SHALL fail the draft with issue code `QUOTE_NOT_FOUND` when a Citation quote is shorter than 20 characters or, after Unicode NFKC normalization, straight-quote substitution, whitespace collapsing, and case folding, is not a substring of the cited Document_Chunk's content.
5. THE Compliance_Checker SHALL fail the draft with issue code `DANGLING_MARKER` when the body contains an inline marker `[n]` with no n-th Citation.
6. THE Compliance_Checker SHALL fail the draft with issue code `UNCITED_PRODUCT` when a recommended product has no Citation to one of its own Document_Chunks.
7. THE Compliance_Checker SHALL fail the draft with issue code `UNGROUNDED_FIGURE` when the headline or body contains a percentage or currency amount that appears neither in the retrieved Document_Chunks nor in the customer profile.
8. THE Compliance_Checker SHALL apply the `INELIGIBLE_PRODUCT` checks defined in Requirement 7.
9. THE Compliance_Checker SHALL run every check on every draft and SHALL return all issues in a deterministic order, so that the same inputs always produce the same result.
10. WHEN the Compliance_Checker passes a draft, THE Pitch_Workflow SHALL route to `human_approval`.
11. WHEN the Compliance_Checker fails a draft and fewer than 2 retries have been used, THE Pitch_Workflow SHALL increment the retry count and route back to `generate_pitch`.
12. WHEN the Compliance_Checker fails a draft after 2 retries (3 attempts in total), THE Pitch_Workflow SHALL write a Pitch_Record with Record_Status `rejected_compliance` that stores the last draft and the issues of every attempt, SHALL end without reaching `human_approval`, and SHALL return the issues of every attempt.
13. THE Compliance_Checker SHALL define the Prohibited_Claim patterns in one module, including at least "guaranteed returns", "guaranteed profit", "risk-free", "no risk", "cannot lose", "assured returns", "double your money", and "100% safe".

### Requirement 12: Human-in-the-Loop Approval and Audit Trail

**User Story:** As an advisor, I want to review, edit, and approve each draft before it is saved, so that I stay accountable for what is presented to customers; as a compliance officer, I want every finished run recorded, so that I have a full audit trail.

#### Acceptance Criteria

1. WHEN a draft passes the Compliance_Checker, THE Pitch_Workflow SHALL pause at `human_approval` with LangGraph `interrupt`, exposing the draft, the Citations with their source Document_Chunks, the compliance attempt count, and the run metrics in the interrupt payload.
2. WHILE a Thread_ID is paused at `human_approval`, THE Smart_Pitch_Agent SHALL NOT write a Pitch_Record for it.
3. WHEN the advisor approves without edits, THE Pitch_Workflow SHALL resume and write a Pitch_Record with Record_Status `approved`, `advisor_edited` set to false, and final text equal to the draft body.
4. WHEN the advisor approves with edited text that differs from the draft body after trimming whitespace, THE Smart_Pitch_Agent SHALL run the Compliance_Checker on the edited text, together with the draft's headline, Citations, recommended products, and the retrieved Document_Chunks, before resuming the Pitch_Workflow.
5. IF the edited text fails any compliance check, THEN THE Smart_Pitch_Agent SHALL reject the approval with HTTP 422 and code `edited_pitch_noncompliant` listing every issue, SHALL keep the Thread_ID paused at `human_approval`, and SHALL NOT write a Pitch_Record.
6. WHEN the edited text passes the Compliance_Checker, THE Pitch_Workflow SHALL resume and write a Pitch_Record with Record_Status `approved`, `advisor_edited` set to true, the original draft, the edited final text, and a unified diff of the advisor's edits.
7. THE Pitch_Record SHALL include the Thread_ID, customer ID, advisor ID, Record_Status, As_Of_Date, eligibility result, recommended product IDs, Citations with source chunk IDs and quotes, compliance attempt count and history, generation latency in milliseconds, input and output token counts, estimated cost in USD, LLM provider and model name, and the creation, draft, and approval timestamps; fields that do not apply to the outcome SHALL be empty or null.
8. THE Pitch_Record SHALL NOT contain the LLM API key.
9. THE Pitch_Workflow SHALL measure generation latency from the start of the run until the draft is ready for approval or the run is rejected, excluding the time spent waiting for the advisor.
10. THE Smart_Pitch_Agent SHALL keep exactly one Pitch_Record per Thread_ID, including when approval is submitted more than once.

### Requirement 13: Runtime LLM Configuration and Secret Handling

**User Story:** As an advisor, I want to supply my own LLM provider, model, and API key with each request, so that the server never stores credentials and I can use free-tier providers.

#### Acceptance Criteria

1. THE REST_API SHALL require the LLM_Headers on `POST /pitches/generate`.
2. IF any LLM_Header is missing or empty, THEN THE REST_API SHALL respond with HTTP 400 and an error that names the missing headers, without starting the Pitch_Workflow.
3. THE LLM_Factory SHALL support the providers `groq`, `google_genai`, `openai`, and `azure_openai`, matching provider names case-insensitively and accepting `gemini` as an alias for `google_genai` and `azure` as an alias for `azure_openai`.
4. IF `X-LLM-Provider` names an unsupported provider, THEN THE REST_API SHALL respond with HTTP 400 and list the supported providers.
5. WHERE the provider is `azure_openai`, THE REST_API SHALL also require the `X-LLM-Azure-Endpoint` header, SHALL accept an optional `X-LLM-Azure-API-Version` header, and THE LLM_Factory SHALL use `X-LLM-Model` as the Azure deployment name.
6. THE LLM_Factory SHALL create a new chat model with LangChain `init_chat_model` for every request and SHALL NOT cache or share chat model instances across requests.
7. THE Smart_Pitch_Agent SHALL NOT write the API key to logs, error responses, the database, Redis, workflow state, or checkpoint metadata.
8. THE `api` service SHALL NOT be configured with LLM credentials, and THE LLM_Factory SHALL always pass the header-supplied key explicitly so that provider SDKs never fall back to environment variables.
9. THE API_Service SHALL hold the API key as a `SecretStr` value for the lifetime of the request only.

### Requirement 14: REST API

**User Story:** As an integrator, I want simple REST endpoints to generate and approve pitches and to check service health, so that the Advisor_UI and other clients can drive the workflow.

#### Acceptance Criteria

1. WHEN a valid `POST /pitches/generate` request with a `customer_id` is received, THE REST_API SHALL create a new Thread_ID, run the Pitch_Workflow until it pauses or ends, and respond with HTTP 200 containing the Thread_ID, the status (`awaiting_approval`, `rejected_compliance`, or `no_eligible_products`), the Pitch_Record ID when the run ended, the eligible products, the ineligible products with reasons, the draft and Citations when present, the retrieved sources, the compliance attempts and issues, and the metrics (latency, tokens, estimated cost).
2. IF the `customer_id` does not exist, THEN THE REST_API SHALL respond with HTTP 404 without starting the Pitch_Workflow.
3. WHEN a `POST /pitches/{thread_id}/approve` request is received for a Thread_ID paused at `human_approval`, THE REST_API SHALL apply Requirement 12, resume the Pitch_Workflow with the optional `edited_pitch` text, and respond with HTTP 200 containing the Pitch_Record ID, Record_Status, `advisor_edited` flag, final text, and sources.
4. THE REST_API SHALL NOT require LLM_Headers on `POST /pitches/{thread_id}/approve`, because no chat model call occurs after approval.
5. IF the Thread_ID has no checkpoint, THEN THE REST_API SHALL respond with HTTP 404; IF the Thread_ID exists but is not paused at `human_approval`, THEN THE REST_API SHALL respond with HTTP 409.
6. IF `edited_pitch` is provided but is empty after trimming or longer than 10,000 characters, THEN THE REST_API SHALL respond with HTTP 422 and code `validation_error`; IF it fails the compliance re-check, THEN with HTTP 422 and code `edited_pitch_noncompliant` and the list of issues.
7. WHEN `GET /health` is called, THE REST_API SHALL check PostgreSQL connectivity, the `vector` extension, Redis connectivity, and Embedder readiness, and SHALL respond with HTTP 200 when all checks pass or HTTP 503 listing the failed checks.
8. IF the LLM provider rejects the credentials, THEN THE REST_API SHALL respond with HTTP 502 and code `llm_auth_failed`; IF the provider rate-limits the request, THEN with HTTP 429 and code `llm_rate_limited`; IF another provider error occurs, THEN with HTTP 502 and code `llm_provider_error`.
9. IF PostgreSQL or Redis is unavailable while handling a request, THEN THE REST_API SHALL respond with HTTP 503 and code `dependency_unavailable`.
10. THE REST_API SHALL return every error as JSON in the shape `{"error": {"code": "...", "message": "...", "request_id": "..."}}`, with an optional `details` list, and validation errors SHALL NOT echo submitted input values.
11. THE REST_API SHALL document the LLM_Headers, request bodies, and response schemas in its OpenAPI schema.

### Requirement 15: GraphQL API

**User Story:** As an integrator, I want a GraphQL endpoint for customer profiles, recommended products, and pitch history, so that the Advisor_UI can fetch exactly the data it needs in one request.

#### Acceptance Criteria

1. THE GraphQL_API SHALL be served at `/graphql` with the GraphiQL playground enabled.
2. WHEN the query `customer(id)` is executed for an existing customer, THE GraphQL_API SHALL return the customer's profile, assigned advisor, and policies with their products.
3. WHEN the query `recommendedProducts(customerId)` is executed, THE GraphQL_API SHALL return the eligible products and the ineligible products with failed rule codes and explanations, as computed by the Eligibility_Engine for the configured As_Of_Date.
4. WHEN the query `pitchHistory(customerId, limit)` is executed, THE GraphQL_API SHALL return the customer's Pitch_Records of every Record_Status ordered by creation time, newest first, with `limit` defaulting to 20 and capped at 100.
5. THE GraphQL_API SHALL provide a `customers(limit, offset)` query that lists customers for the Advisor_UI selector.
6. THE GraphQL_API SHALL provide an `approvePitch(threadId, editedPitch)` mutation that uses the same approval service as `POST /pitches/{thread_id}/approve`, and SHALL report a non-compliant edit as a GraphQL error with `extensions.code` equal to `BAD_USER_INPUT` and the issues in `extensions.issues`.
7. IF a requested customer or thread does not exist, THEN THE GraphQL_API SHALL return `null` for that field and a GraphQL error with `extensions.code` equal to `NOT_FOUND`.
8. IF an argument is invalid, such as a non-numeric ID or a `limit` outside the allowed range, THEN THE GraphQL_API SHALL return a GraphQL error with `extensions.code` equal to `BAD_USER_INPUT`.
9. IF an unexpected exception occurs in a resolver, THEN THE GraphQL_API SHALL return a GraphQL error with message "Internal server error" and `extensions.code` equal to `INTERNAL_SERVER_ERROR` without exception details, and SHALL log the exception with the request ID.
10. THE GraphQL_API SHALL load related entities through per-request DataLoaders, so that resolving policies and products for a list of customers issues a constant number of SQL queries.
11. IF a query exceeds a nesting depth of 10, THEN THE GraphQL_API SHALL reject it with a GraphQL error before execution.

### Requirement 16: Advisor UI

**User Story:** As an advisor, I want a simple web interface to pick a customer, generate a pitch, inspect its sources, and approve or edit it, so that I can complete the workflow without writing API calls.

#### Acceptance Criteria

1. THE Advisor_UI SHALL let the advisor select a customer from the list returned by the GraphQL_API `customers` query.
2. WHEN a customer is selected, THE Advisor_UI SHALL display the customer's profile, existing policies, eligible products, and ineligible products with reasons, using the GraphQL_API.
3. THE Advisor_UI SHALL collect the LLM provider, model name, and API key (in a masked input), plus the Azure endpoint when the provider is `azure_openai`, and SHALL keep these values only in the Streamlit session state without writing them to disk or logs.
4. WHEN the advisor triggers generation, THE Advisor_UI SHALL call `POST /pitches/generate` with the LLM_Headers and display the draft, each Citation with its source chunk (product, section, similarity score, and full text), the compliance attempts and issues, and the metrics.
5. WHEN the advisor approves, THE Advisor_UI SHALL send the draft text, edited or unchanged, to `POST /pitches/{thread_id}/approve` and display the saved Pitch_Record ID and Record_Status; IF the API rejects the edit as non-compliant, THEN THE Advisor_UI SHALL list the issues and keep the edited text for correction.
6. WHILE the workflow status is `rejected_compliance` or `no_eligible_products`, THE Advisor_UI SHALL disable approval and display the reasons.
7. THE Advisor_UI SHALL display the selected customer's pitch history, including rejected and no-eligible-product runs, from the GraphQL_API `pitchHistory` query.
8. IF an API call fails, THEN THE Advisor_UI SHALL display the error code and message from the response.

### Requirement 17: Observability

**User Story:** As an operator, I want structured logs with latency, token usage, and estimated cost for every run, so that I can monitor performance and spending.

#### Acceptance Criteria

1. THE Logger SHALL write one JSON object per log line containing at least the timestamp, level, event name, and request ID.
2. THE API_Service SHALL take the request ID from the `X-Request-ID` header or generate a UUID, bind it and any known Thread_ID to every log event of the request, and return it in the `X-Request-ID` response header.
3. WHEN a Pitch_Workflow node completes, THE Logger SHALL record the node name, Thread_ID, and duration in milliseconds.
4. WHEN a chat model call completes, THE Logger SHALL record the provider, model, input tokens, output tokens, latency, and estimated cost in USD.
5. THE Smart_Pitch_Agent SHALL estimate cost from a price table of USD per million input and output tokens per provider and model, and SHALL report a cost of 0.0 with `pricing_known` set to false for models missing from the table.
6. WHEN a Pitch_Workflow run pauses or ends, THE Logger SHALL record a run summary with status, compliance attempts, total generation latency, total tokens, and total estimated cost.
7. THE Logger SHALL replace with `[REDACTED]` the values of sensitive keys (`x-llm-api-key`, `api_key`, `authorization`) and any string matching known API key formats before writing a log line.

### Requirement 18: Evaluation Harness

**User Story:** As a developer, I want a repeatable evaluation over 50 synthetic cases, so that I can measure eligibility accuracy, retrieval quality, compliance, and latency after every change.

#### Acceptance Criteria

1. THE Eval_Harness SHALL evaluate all 50 cases in the Eval_Dataset against the seeded database.
2. THE Eval_Harness SHALL compute eligibility accuracy as the fraction of cases whose eligible product codes and per-product failed rule codes exactly match the expected values, evaluated with each case's As_Of_Date.
3. THE Eval_Harness SHALL compute retrieval precision as the mean, over cases with at least one expected eligible product, of the retrieved chunks that belong to expected eligible products divided by all retrieved chunks, and SHALL report the total number of retrieved chunks that belong to ineligible products.
4. WHERE an LLM provider, model, and API key are supplied, THE Eval_Harness SHALL run the Pitch_Workflow up to `human_approval` for every case with at least one eligible product and SHALL report the compliance pass rate, the first-attempt pass rate, and the mean, p50, and p95 generation latency.
5. THE Eval_Harness SHALL read the API key from the `LLM_API_KEY` environment variable or a hidden interactive prompt, SHALL NOT accept the key as a command-line argument, and SHALL NOT write the key to reports or logs.
6. WHERE no LLM credentials are supplied, THE Eval_Harness SHALL compute the eligibility and retrieval metrics only and SHALL mark the LLM metrics as skipped.
7. THE Eval_Harness SHALL write a Markdown report and a JSON report to `reports/`, including per-case results and every mismatch.
8. IF eligibility accuracy is below 100%, THEN THE Eval_Harness SHALL exit with a non-zero status.
9. THE Eval_Harness SHALL NOT write Pitch_Records, so that evaluation runs stay out of the audit trail.

### Requirement 19: Automated Test Suite

**User Story:** As a developer, I want a test suite that runs without live API keys, so that every change can be verified locally and in CI.

#### Acceptance Criteria

1. THE test suite SHALL run with `pytest` and SHALL NOT require live LLM API keys or network access to any LLM provider.
2. THE file `tests/test_eligibility.py` SHALL cover every rule and boundary listed in Requirement 3.9, including multiple simultaneous rule failures, and SHALL achieve 100% line and branch coverage of `app/eligibility.py`.
3. THE file `tests/test_graphql.py` SHALL test the success path of every query and mutation and the `NOT_FOUND`, `BAD_USER_INPUT`, and `INTERNAL_SERVER_ERROR` responses.
4. THE file `tests/test_retriever.py` SHALL verify against a pgvector database that results never include chunks outside the Eligible_Product_Set, that ordering follows cosine distance, that `top_k` is respected, and that an empty Eligible_Product_Set returns no results without a query.
5. THE file `tests/test_agent_graph.py` SHALL use a scripted fake chat model to test the success path to the interrupt, a compliance failure followed by a successful retry, rejection after 2 retries with its Pitch_Record, the no-eligible-products path with its Pitch_Record, resuming with and without edits, rejection of a non-compliant edit, and the absence of the API key from state and checkpoints.
6. THE test suite SHALL verify that missing LLM_Headers produce HTTP 400 and that the API key never appears in captured log output.
7. THE tests that need PostgreSQL or Redis SHALL read connection URLs from `TEST_DATABASE_URL` and `TEST_REDIS_URL` and SHALL be skipped with an explicit reason when those variables are unset.

### Requirement 20: Continuous Integration

**User Story:** As a maintainer, I want every push and pull request linted, tested, and built automatically, so that regressions are caught before merge.

#### Acceptance Criteria

1. WHEN code is pushed to `main` or a pull request is opened or updated, THE CI_Pipeline SHALL run.
2. THE CI_Pipeline SHALL run `ruff check` and `ruff format --check` and SHALL fail on any finding.
3. THE CI_Pipeline SHALL run the full `pytest` suite with PostgreSQL (`pgvector`) and Redis Stack service containers, setting `TEST_DATABASE_URL` and `TEST_REDIS_URL`, and SHALL fail if any test fails or if coverage of `app/eligibility.py` is below 100%.
4. THE CI_Pipeline SHALL build the `api` and `ui` Docker images without pushing them.
5. THE CI_Pipeline SHALL run with read-only repository permissions and SHALL NOT require any secrets.

### Requirement 21: Project Documentation

**User Story:** As a new contributor, I want clear documentation of the architecture, tradeoffs, and setup, so that I can run and extend the system quickly.

#### Acceptance Criteria

1. THE `README.md` SHALL include a Mermaid architecture diagram that shows the services, the Pitch_Workflow nodes, and the data flows between them.
2. THE `README.md` SHALL include tradeoff notes comparing `pgvector` with Qdrant and Pinecone on transactional consistency, metadata filtering, operational overhead, cost, scale, and data residency.
3. THE `README.md` SHALL include quickstart instructions covering cloning, copying `.env.example` to `.env`, running `docker compose up --build`, obtaining free-tier Groq and Gemini API keys, and generating a pitch with `curl` and with the Advisor_UI.
4. THE `README.md` SHALL document the REST endpoints, the LLM_Headers, example GraphQL queries, the evaluation commands, and how API keys are kept out of storage and logs.
5. THE `.env.example` file SHALL list every non-secret configuration variable with a safe default value.
