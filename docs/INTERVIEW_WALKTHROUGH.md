# Interview walkthrough

The design decisions in Smart Pitch Agent, why each was made, and what would change it. The [README](../README.md) covers setup and usage; the [spec](../.kiro/specs/smart-pitch-agent/) has the full requirements and design.

## The system in one minute

An advisor picks a customer. Deterministic Python rules decide which of the 12 products the customer may be offered. The workflow retrieves brochure clauses for those products only, from pgvector, and asks an LLM for a short pitch that quotes them. Deterministic checks reject prohibited claims, invented quotes, figures that are not in the sources, and ineligible products, and a failed draft is regenerated at most twice. LangGraph then pauses until the advisor approves or edits the draft; an edit passes the same checks. Every finished run writes one audit record. The provider, model, and API key arrive with each request and are never stored.

```text
Streamlit UI --> FastAPI (REST + GraphQL) --> LangGraph workflow
  analyze_profile -> check_eligibility -> retrieve_clauses -> generate_pitch -> compliance_check
  -> human_approval (interrupt, then the approved record)
  -> record_outcome (rejected_compliance or no_eligible_products record)
PostgreSQL 16 + pgvector: customers, products, policies, chunks, pitch records
Redis Stack: LangGraph checkpoints for paused threads
```

## 1. pgvector rather than Qdrant or Pinecone

**Decision.** The 384-dimension brochure embeddings live in the same PostgreSQL database as the customers, products, and audit records, behind an HNSW index with cosine distance.

**Why.**

- The eligibility filter must be exact, so it sits in the same SQL statement as the similarity search: `WHERE c.product_id = ANY(:product_ids)`. Plain HNSW filters after the index scan and can return fewer than `top_k` rows; `SET LOCAL hnsw.iterative_scan = strict_order` (pgvector 0.8) keeps scanning until enough rows pass the filter.
- One ACID store: the seeder writes products and chunks in a single transaction under an advisory lock, so there is no second store to drift out of sync.
- No extra service or cost. The corpus is 84 chunks.

**Tradeoffs.**

- Qdrant applies payload filters during the HNSW search and adds quantization and horizontal scaling, at the cost of another service to run, back up, and keep in sync.
- Pinecone is fully managed and scales without operations work, but the data leaves your environment, and it needs an account, network access, and paid usage beyond the free tier.
- Switch when the corpus reaches millions of chunks, when vector queries compete with transactional load for memory and CPU, or when tenants need hard isolation. The retriever is one module (`app/rag/retriever.py`) with one function, so the change stays local.

**Detail worth knowing.** The inner query orders by distance only, which keeps the `ORDER BY distance LIMIT k` shape the HNSW index can serve. The outer query adds the chunk-ID tie-break; adding it to the inner query would stop the planner from using the index.

## 2. Deterministic rules before RAG

**Decision.** Eligibility is pure Python (`app/eligibility.py`) and runs before retrieval. The LLM never decides who may be offered what.

**Why.**

- Eligibility is a regulated decision. It has to be explainable (every failure carries a rule code and a message), reproducible, and testable without a model.
- Order matters. Running the rules first lets retrieval filter in SQL, so ineligible clauses never reach the prompt. If the model saw them, prompt instructions would be the only safeguard.
- Defense in depth: the compliance checker still rejects any draft that recommends or names an ineligible product, and the issue details it feeds back into a retry never name one.

**Evidence.** CI requires 100% line and branch coverage of the engine. An independent reference oracle in the data generator agrees with it on all 50 eval cases. Hypothesis checks determinism, order independence, that non-active policies are ignored, and that more income never removes eligibility. The eval finds no retrieved chunk from an ineligible product.

**Tradeoff.** The rules are maintained by hand as products change. That is deliberate: a product owner can review five readable rules.

## 3. The API key goes in runtime context, not `config["configurable"]`

**Decision.** The key arrives in `X-LLM-API-Key`, is wrapped in `SecretStr`, and builds a chat model for that request. The model object reaches the graph through `ainvoke(..., context=PitchRunContext(llm=model))`, declared with `StateGraph(PitchState, context_schema=PitchRunContext)`. Only `thread_id` goes into `configurable`.

**Why.**

- Checkpointers copy primitive `config["configurable"]` values into checkpoint metadata. With the Redis saver, a key placed there would be written to Redis with every checkpoint.
- Runtime context reaches nodes through `Runtime.context` and is never serialized. Approval resumes with `llm=None`, because no model call happens after it.
- Workflow state holds the provider and model names only.

**Verification.** Tests look for the key in workflow state, every checkpoint, every Redis key and value, the `pitches` table, API responses, and captured logs, and a Hypothesis property repeats this for random key formats. As a second layer, logging redacts registered secrets and key-shaped strings.

**Tradeoff.** Every generate request builds a new client, and the UI must send the key each time. Both are cheap.

## 4. Redis database 0 for RediSearch

**Constraint.** RediSearch creates indexes only in database 0. `langgraph-checkpoint-redis` creates search indexes in `asetup()`, so the checkpointer has to use database 0.

**Consequences.**

- The suite first pointed `TEST_REDIS_URL` at `/15` and its Redis test failed; tests now use `/0`, with random thread IDs so runs never collide.
- Environments need separate Redis instances. Database numbers cannot isolate them.
- Plain Redis lacks the modules, so the stack uses `redis/redis-stack`, with append-only persistence so paused threads survive a Redis restart.
- CI proves the persistence path: the stack smoke test approves a thread that was paused before the API container restarted.

## 5. Alembic migrations and rollback

**Current setup.**

- One revision, `0001_initial_schema`, creates the `vector` extension, the six tables, and the HNSW and B-tree indexes. Its downgrade drops the tables and leaves the extension, which other schemas may use and which needs elevated rights to drop.
- The `api` container runs `alembic upgrade head` before the seeder and Uvicorn, and a failure stops the container.
- CI tests a full `downgrade base` then `upgrade head` round trip.

**Strategy.**

- Roll forward by default and fix problems with a new revision. Downgrading `0001` deletes every table, including the audit records.
- Use expand and contract for schema changes: add nullable columns or new tables, ship code that handles both shapes, backfill, and drop the old columns in a later release. Each step can be reverted without losing data.
- Before any destructive downgrade, take a `pg_dump`, then run `alembic downgrade <revision>` with the previous image. Keep every downgrade tested in CI, as `0001` is.
- With more than one API replica, move migrations out of container start into a one-shot job so replicas do not race.

## Other points worth raising

- The compliance loop is bounded at three attempts. Every outcome is recorded: `approved` (with the `advisor_edited` flag and an edit diff), `rejected_compliance`, or `no_eligible_products`, and `INSERT ... ON CONFLICT (thread_id) DO NOTHING` keeps it to one record per thread.
- `human_approval` calls `interrupt()` before anything else, because LangGraph re-runs an interrupted node from its first line on resume. Edits are checked before resuming; a non-compliant edit returns `422 edited_pitch_noncompliant` and leaves the thread paused.
- Seeding is idempotent: content hashes cover the model name and embedded text, so only new or changed chunks are re-embedded, and an advisory lock serializes concurrent seeders.
- CI catches problems that a green check can hide:
  - Without `pipefail`, `pytest | tee` once passed while 6 tests were failing.
  - Strawberry extension instances were shared across concurrent requests until they became per-request factories.
  - Unhandled 500 responses lost the request ID, because Starlette's last-resort handler runs outside user middleware.

## Known limits

- No authentication. The stack binds to loopback only.
- CI never calls a live provider; a scripted model drafts pitches there.
- Retrieval relevance has room to improve. Goal-topic coverage is 75%: for 19 of the 76 customer goals that an eligible brochure addresses, none of the top 6 chunks mentions the goal. One query embeds both of a customer's goals; retrieving per goal, or diversifying the top k (for example with MMR), is the next thing to try. The metric is a keyword rubric, not human judgment.
- Prices are a static list-price table that has to be updated by hand.
