#!/usr/bin/env bash
# End-to-end check of a running Docker Compose stack (task 16.4).
#
# Run from the repository root after `cp .env.example .env` and `docker compose up --wait`.
# Needs curl, jq, and uv (for the scripted pause in tests/stack_pause.py; no LLM key needed).
# It checks startup (FastEmbed loaded, embedding dimension verified, Redis checkpointer ready),
# seeding idempotence across an API restart, approval of a thread paused before the restart,
# the 422 edited_pitch_noncompliant path, GraphQL, and the Advisor UI.
set -euo pipefail

API="${API_URL:-http://127.0.0.1:8000}"
UI="${UI_URL:-http://127.0.0.1:8501}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

step() { echo "==> $*"; }
fail() { echo "FAILED: $*" >&2; exit 1; }

graphql() {
  local variables="${2:-}"
  [ -n "$variables" ] || variables='{}'
  jq -n --arg query "$1" --argjson variables "$variables" '{query: $query, variables: $variables}' \
    | curl -fsS -X POST "$API/graphql" -H 'Content-Type: application/json' --data-binary @-
}

# post PATH BODY OUTPUT_FILE -> prints the HTTP status
post() {
  curl -sS -o "$3" -w '%{http_code}' -X POST "$API$1" -H 'Content-Type: application/json' -d "$2"
}

wait_for_health() {
  for _ in $(seq 1 60); do
    if curl -fsS "$API/health" > "$WORK/health.json" 2> /dev/null; then
      return 0
    fi
    sleep 3
  done
  fail "the API did not become healthy"
}

api_log() {
  docker compose logs --no-color --no-log-prefix api > "$WORK/api.log"
}

step "Health: PostgreSQL, pgvector, Redis, and the embedder"
wait_for_health
jq -e '.status == "ok" and ([.checks[]] | all(. == "ok"))' "$WORK/health.json" > /dev/null \
  || fail "health: $(cat "$WORK/health.json")"

step "Startup: FastEmbed loaded, embedding dimension verified, Redis checkpointer set up"
api_log
grep -q 'app.started' "$WORK/api.log" || fail "no app.started event in the API logs"

step "Redis Stack modules and checkpoint indexes"
modules="$(docker compose exec -T redis redis-cli MODULE LIST)"
grep -qi 'search' <<< "$modules" || fail "RediSearch is not loaded"
grep -qi 'ReJSON' <<< "$modules" || fail "RedisJSON is not loaded"
docker compose exec -T redis redis-cli FT._LIST | grep -q checkpoint \
  || fail "no checkpoint index in Redis"

step "First start: migrations ran and the seeder embedded the brochures"
first_seed="$(grep 'seed.completed' "$WORK/api.log" | head -n 1)"
[ -n "$first_seed" ] || fail "no seed.completed event"
jq -e '.embedded > 0 and .document_chunks.inserted > 0' <<< "$first_seed" > /dev/null \
  || fail "first seed: $first_seed"

step "Generation without LLM headers is rejected with 400"
status="$(post /pitches/generate '{"customer_id": 1}' "$WORK/missing.json")"
[ "$status" = 400 ] || fail "expected 400, got $status: $(cat "$WORK/missing.json")"
jq -e '.error.code == "missing_llm_headers"' "$WORK/missing.json" > /dev/null \
  || fail "$(cat "$WORK/missing.json")"

step "GraphQL lists the 60 seeded customers"
graphql '{ customers(limit: 100) { id customerRef } }' > "$WORK/customers.json"
jq -e '.data.customers | length == 60' "$WORK/customers.json" > /dev/null \
  || fail "$(head -c 500 "$WORK/customers.json")"

step "Pause two threads with the scripted model; their checkpoints go to Redis"
uv run --no-sync python -m tests.stack_pause CUST-0037 > "$WORK/paused.json"
uv run --no-sync python -m tests.stack_pause CUST-0037 > "$WORK/paused_edit.json"
jq -e '.status == "awaiting_approval"' "$WORK/paused.json" > /dev/null \
  || fail "$(cat "$WORK/paused.json")"
jq -e '.status == "awaiting_approval"' "$WORK/paused_edit.json" > /dev/null \
  || fail "$(cat "$WORK/paused_edit.json")"
thread="$(jq -r .thread_id "$WORK/paused.json")"
edit_thread="$(jq -r .thread_id "$WORK/paused_edit.json")"
customer_id="$(jq -r .customer_id "$WORK/paused.json")"

step "Restart the API: migrations and seeding run again and change nothing"
docker compose restart api > /dev/null
wait_for_health
api_log
[ "$(grep -c 'seed.completed' "$WORK/api.log")" -ge 2 ] || fail "the restart did not seed again"
last_seed="$(grep 'seed.completed' "$WORK/api.log" | tail -n 1)"
jq -e '.embedded == 0
  and ([.advisors, .products, .customers, .policies, .document_chunks]
       | all(.inserted == 0 and .updated == 0 and .deleted == 0))' <<< "$last_seed" > /dev/null \
  || fail "the second seed changed data: $last_seed"

step "A non-compliant edit is rejected with 422 and the thread stays paused"
edit='{"edited_pitch": "This plan offers guaranteed returns with no risk."}'
status="$(post "/pitches/$edit_thread/approve" "$edit" "$WORK/rejected.json")"
[ "$status" = 422 ] || fail "expected 422, got $status: $(cat "$WORK/rejected.json")"
jq -e '.error.code == "edited_pitch_noncompliant"
  and (.error.details | map(.code) | index("PROHIBITED_CLAIM") != null)' \
  "$WORK/rejected.json" > /dev/null || fail "$(cat "$WORK/rejected.json")"

step "The restarted API approves the thread paused before the restart"
status="$(post "/pitches/$thread/approve" '{}' "$WORK/approved.json")"
[ "$status" = 200 ] || fail "expected 200, got $status: $(cat "$WORK/approved.json")"
jq -e '.status == "approved" and .advisor_edited == false and (.pitch_id | type == "number")' \
  "$WORK/approved.json" > /dev/null || fail "$(cat "$WORK/approved.json")"

step "A second approval of the same thread is refused with 409"
status="$(post "/pitches/$thread/approve" '{}' "$WORK/again.json")"
[ "$status" = 409 ] || fail "expected 409, got $status: $(cat "$WORK/again.json")"

step "The thread whose edit was rejected can still be approved"
status="$(post "/pitches/$edit_thread/approve" '{}' "$WORK/approved_edit.json")"
[ "$status" = 200 ] || fail "expected 200, got $status: $(cat "$WORK/approved_edit.json")"

step "Pitch history shows both approved records"
variables="$(jq -n --arg id "$customer_id" '{id: $id}')"
graphql 'query($id: ID!) { pitchHistory(customerId: $id) { status } }' "$variables" \
  > "$WORK/history.json"
jq -e '[.data.pitchHistory[].status] == ["APPROVED", "APPROVED"]' "$WORK/history.json" \
  > /dev/null || fail "$(cat "$WORK/history.json")"

step "The Advisor UI is up"
curl -fsS "$UI/_stcore/health" | grep -q ok || fail "the UI health check failed"
curl -fsS "$UI/" | grep -qi '<html' || fail "the UI did not serve its page"

echo "Stack smoke test passed."
