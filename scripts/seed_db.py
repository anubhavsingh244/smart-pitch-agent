"""Idempotently load the synthetic dataset and brochure embeddings into PostgreSQL.

Usage:
    python -m scripts.seed_db [--data-dir data]

Rows are upserted by natural key: missing keys are inserted and rows whose values differ are
updated. Chunk embeddings are recomputed only when a chunk's content hash changes, and chunks no
longer produced by the brochures are deleted. A transaction-scoped advisory lock serializes
concurrent runs, and all writes happen in one transaction, so a failed run changes nothing
(Requirement 4).
"""

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import Table, bindparam, func, insert, select, text, update
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.config import Settings, get_settings
from app.database import create_engine
from app.models import EMBEDDING_DIM, Advisor, Customer, DocumentChunk, Policy, Product
from app.rag.chunker import (
    BrochureChunk,
    BrochureFormatError,
    chunk_brochure,
    content_hash,
    embedding_text,
    parse_front_matter,
)
from app.rag.embeddings import Embedder, PassageEmbedder, vector_literal

# Arbitrary constant shared by every seeder run for pg_advisory_xact_lock.
SEED_LOCK_KEY = 815_004_221

INSERT_CHUNK_SQL = """
INSERT INTO document_chunks
    (chunk_key, product_id, source_file, section, chunk_index, content, content_hash, embedding)
VALUES
    (:chunk_key, :product_id, :source_file, :section, :chunk_index, :content, :content_hash,
     CAST(CAST(:embedding AS text) AS vector))
"""
UPDATE_CHUNK_SQL = """
UPDATE document_chunks
SET product_id = :product_id, source_file = :source_file, section = :section,
    chunk_index = :chunk_index, content = :content, content_hash = :content_hash,
    embedding = CAST(CAST(:embedding AS text) AS vector), updated_at = now()
WHERE chunk_key = :chunk_key
"""
UPDATE_CHUNK_METADATA_SQL = """
UPDATE document_chunks
SET product_id = :product_id, source_file = :source_file, section = :section,
    chunk_index = :chunk_index, content = :content, updated_at = now()
WHERE chunk_key = :chunk_key
"""
DELETE_CHUNKS_SQL = "DELETE FROM document_chunks WHERE chunk_key = ANY(:chunk_keys)"

log = structlog.get_logger("seed_db")


class SeedError(RuntimeError):
    """Raised when the seed files are invalid; nothing is written."""


@dataclass
class TableStats:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0


@dataclass
class SeedReport:
    tables: dict[str, TableStats] = field(default_factory=dict)
    embedded: int = 0

    def as_dict(self) -> dict[str, Any]:
        counts = {name: vars(stats) for name, stats in self.tables.items()}
        return {"embedded": self.embedded, **counts}


@dataclass(frozen=True)
class SeedInput:
    advisors: list[dict[str, Any]]
    products: list[dict[str, Any]]
    customers: list[dict[str, Any]]
    policies: list[dict[str, Any]]
    chunks: list[BrochureChunk]
    product_names: dict[str, str]


def load_seed_input(data_dir: Path, max_chars: int = 1000, overlap_chars: int = 150) -> SeedInput:
    """Read and validate ``seed_data.json`` and the brochures before touching the database."""
    path = data_dir / "seed_data.json"
    if not path.is_file():
        raise SeedError(f"{path} not found; run scripts/generate_synthetic_data.py first")
    raw = json.loads(path.read_text(encoding="utf-8"))
    advisors = [_advisor_row(item) for item in raw["advisors"]]
    products = [_product_row(item) for item in raw["products"]]
    customers = [_customer_row(item) for item in raw["customers"]]
    policies = [_policy_row(item) for item in raw["policies"]]
    _require_unique("advisors", advisors, "advisor_code")
    _require_unique("products", products, "code")
    _require_unique("customers", customers, "customer_ref")
    _require_unique("policies", policies, "policy_number")
    _require_refs("customers", customers, "advisor_code", advisors)
    _require_refs("policies", policies, "customer_ref", customers)
    _require_refs("policies", policies, "product_code", products, target_key="code")
    product_names = {product["code"]: product["name"] for product in products}
    chunks = load_chunks(data_dir / "seed_brochures", set(product_names), max_chars, overlap_chars)
    return SeedInput(advisors, products, customers, policies, chunks, product_names)


def load_chunks(
    brochure_dir: Path,
    product_codes: set[str],
    max_chars: int,
    overlap_chars: int,
) -> list[BrochureChunk]:
    if not brochure_dir.is_dir():
        raise SeedError(f"{brochure_dir} not found")
    chunks: list[BrochureChunk] = []
    seen_codes: set[str] = set()
    for path in sorted(brochure_dir.glob("*.md")):
        try:
            meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
            code = meta.get("product_code", "")
            if code not in product_codes:
                raise SeedError(f"{path.name}: unknown product_code {code!r}")
            if code in seen_codes:
                raise SeedError(f"{path.name}: second brochure for product_code {code!r}")
            file_chunks = chunk_brochure(code, body, path.name, max_chars, overlap_chars)
        except BrochureFormatError as exc:
            raise SeedError(f"{path.name}: {exc}") from exc
        if not file_chunks:
            raise SeedError(f"{path.name}: no '## ' sections found")
        seen_codes.add(code)
        chunks.extend(file_chunks)
    missing = sorted(product_codes - seen_codes)
    if missing:
        raise SeedError(f"no brochure for products: {', '.join(missing)}")
    return chunks


def _advisor_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "advisor_code": item["advisor_code"],
        "full_name": item["full_name"],
        "email": item["email"],
        "region": item["region"],
    }


def _product_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": item["code"],
        "name": item["name"],
        "category": item["category"],
        "risk_tier": item["risk_tier"],
        "min_age": int(item["min_age"]),
        "max_age": int(item["max_age"]),
        "min_annual_income": Decimal(item["min_annual_income"]),
        "conflicting_categories": list(item.get("conflicting_categories", [])),
        "summary": item["summary"],
        "brochure_file": item["brochure_file"],
    }


def _customer_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "customer_ref": item["customer_ref"],
        "advisor_code": item["advisor_code"],
        "full_name": item["full_name"],
        "date_of_birth": date.fromisoformat(item["date_of_birth"]),
        "email": item["email"],
        "phone": item["phone"],
        "city": item["city"],
        "occupation": item["occupation"],
        "marital_status": item["marital_status"],
        "dependents": int(item["dependents"]),
        "annual_income": Decimal(item["annual_income"]),
        "risk_tier": item["risk_tier"],
        "financial_goals": list(item.get("financial_goals", [])),
    }


def _policy_row(item: dict[str, Any]) -> dict[str, Any]:
    end_date = item.get("end_date")
    return {
        "policy_number": item["policy_number"],
        "customer_ref": item["customer_ref"],
        "product_code": item["product_code"],
        "status": item["status"],
        "start_date": date.fromisoformat(item["start_date"]),
        "end_date": date.fromisoformat(end_date) if end_date else None,
        "sum_assured": Decimal(item["sum_assured"]),
        "annual_premium": Decimal(item["annual_premium"]),
    }


def _require_unique(name: str, rows: list[dict[str, Any]], key: str) -> None:
    seen: set[str] = set()
    for row in rows:
        if row[key] in seen:
            raise SeedError(f"{name}: duplicate {key} {row[key]!r}")
        seen.add(row[key])


def _require_refs(
    name: str,
    rows: list[dict[str, Any]],
    key: str,
    targets: list[dict[str, Any]],
    target_key: str | None = None,
) -> None:
    known = {target[target_key or key] for target in targets}
    for row in rows:
        if row[key] not in known:
            raise SeedError(f"{name}: unknown {key} {row[key]!r}")


def _with_ids(row: dict[str, Any], references: dict[str, tuple[str, dict[str, int]]]) -> dict:
    """Replace natural-key references (e.g. advisor_code) with database IDs."""
    resolved = {key: value for key, value in row.items() if key not in references}
    for source_key, (target_key, ids) in references.items():
        resolved[target_key] = ids[row[source_key]]
    return resolved


async def _sync_rows(
    conn: AsyncConnection,
    table: Table,
    key: str,
    rows: list[dict[str, Any]],
) -> TableStats:
    """Insert rows with new natural keys and update rows whose values changed."""
    stats = TableStats()
    if not rows:
        return stats
    columns = [name for name in rows[0] if name != key]
    result = await conn.execute(select(table.c[key], *(table.c[name] for name in columns)))
    existing = {row[0]: tuple(row[1:]) for row in result}
    new_rows = [row for row in rows if row[key] not in existing]
    changed = [
        row
        for row in rows
        if row[key] in existing and existing[row[key]] != tuple(row[name] for name in columns)
    ]
    if new_rows:
        await conn.execute(insert(table), new_rows)
    if changed:
        assignments: dict[str, Any] = {name: bindparam(f"new_{name}") for name in columns}
        assignments["updated_at"] = func.now()
        statement = update(table).where(table.c[key] == bindparam("match_key"))
        statement = statement.values(assignments)
        params = [
            {"match_key": row[key], **{f"new_{name}": row[name] for name in columns}}
            for row in changed
        ]
        await conn.execute(statement, params)
    stats.inserted = len(new_rows)
    stats.updated = len(changed)
    stats.unchanged = len(rows) - len(new_rows) - len(changed)
    return stats


async def _id_map(conn: AsyncConnection, table: Table, key: str) -> dict[str, int]:
    result = await conn.execute(select(table.c[key], table.c.id))
    return {row[0]: row[1] for row in result}


async def _sync_chunks(
    conn: AsyncConnection,
    chunks: list[BrochureChunk],
    product_ids: dict[str, int],
    product_names: dict[str, str],
    embedder: PassageEmbedder,
) -> tuple[TableStats, int]:
    """Upsert chunks, embedding only those whose content hash is new or changed."""
    table = DocumentChunk.__table__
    columns = ("chunk_key", "content_hash", "product_id", "source_file", "section")
    query = select(*(table.c[name] for name in columns), table.c.chunk_index, table.c.content)
    existing = {row.chunk_key: row for row in await conn.execute(query)}
    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        embedded = embedding_text(product_names[chunk.product_code], chunk.section, chunk.content)
        rows.append(
            {
                "chunk_key": chunk.chunk_key,
                "product_id": product_ids[chunk.product_code],
                "source_file": chunk.source_file,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "content_hash": content_hash(embedder.model_name, embedded),
                "embedded_text": embedded,
            }
        )
    stale = [row["chunk_key"] for row in rows if row["chunk_key"] not in existing]
    stale = sorted(set(existing) - {row["chunk_key"] for row in rows})
    new_rows = [row for row in rows if row["chunk_key"] not in existing]
    changed = [
        row
        for row in rows
        if row["chunk_key"] in existing
        and existing[row["chunk_key"]].content_hash != row["content_hash"]
    ]
    metadata_only = [
        row
        for row in rows
        if row["chunk_key"] in existing
        and existing[row["chunk_key"]].content_hash == row["content_hash"]
        and _chunk_metadata(existing[row["chunk_key"]]) != _chunk_metadata(row)
    ]
    to_embed = new_rows + changed
    if to_embed:
        texts = [row["embedded_text"] for row in to_embed]
        vectors = await asyncio.to_thread(embedder.embed_passages, texts)
        for row, vector in zip(to_embed, vectors, strict=True):
            row["embedding"] = vector_literal(vector)
    for row in rows:
        row.pop("embedded_text")
    if new_rows:
        await conn.execute(text(INSERT_CHUNK_SQL), new_rows)
    if changed:
        await conn.execute(text(UPDATE_CHUNK_SQL), changed)
    if metadata_only:
        params = [{k: v for k, v in row.items() if k != "content_hash"} for row in metadata_only]
        await conn.execute(text(UPDATE_CHUNK_METADATA_SQL), params)
    if stale:
        await conn.execute(text(DELETE_CHUNKS_SQL), {"chunk_keys": stale})
    stats = TableStats(
        inserted=len(new_rows),
        updated=len(changed) + len(metadata_only),
        unchanged=len(rows) - len(new_rows) - len(changed) - len(metadata_only),
        deleted=len(stale),
    )
    return stats, len(to_embed)


def _chunk_metadata(row: Any) -> tuple[Any, ...]:
    if isinstance(row, dict):
        return tuple(row[name] for name in ("product_id", "source_file", "section", "chunk_index"))
    return (row.product_id, row.source_file, row.section, row.chunk_index)


async def seed(engine: AsyncEngine, seed_input: SeedInput, embedder: PassageEmbedder) -> SeedReport:
    """Apply the seed input in one transaction under an advisory lock."""
    if embedder.dim != EMBEDDING_DIM:
        message = f"embedder dimension {embedder.dim} does not match the schema ({EMBEDDING_DIM})"
        raise SeedError(message)
    report = SeedReport()
    async with engine.begin() as conn:
        await conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": SEED_LOCK_KEY})
        advisors = Advisor.__table__
        products = Product.__table__
        customers = Customer.__table__
        report.tables["advisors"] = await _sync_rows(
            conn, advisors, "advisor_code", seed_input.advisors
        )
        report.tables["products"] = await _sync_rows(conn, products, "code", seed_input.products)
        advisor_ids = await _id_map(conn, advisors, "advisor_code")
        customer_rows = [
            _with_ids(row, {"advisor_code": ("advisor_id", advisor_ids)})
            for row in seed_input.customers
        ]
        report.tables["customers"] = await _sync_rows(
            conn, customers, "customer_ref", customer_rows
        )
        customer_ids = await _id_map(conn, customers, "customer_ref")
        product_ids = await _id_map(conn, products, "code")
        references = {
            "customer_ref": ("customer_id", customer_ids),
            "product_code": ("product_id", product_ids),
        }
        policy_rows = [_with_ids(row, references) for row in seed_input.policies]
        report.tables["policies"] = await _sync_rows(
            conn, Policy.__table__, "policy_number", policy_rows
        )
        chunk_stats, embedded = await _sync_chunks(
            conn, seed_input.chunks, product_ids, seed_input.product_names, embedder
        )
        report.tables["document_chunks"] = chunk_stats
        report.embedded = embedded
    return report


async def run(
    data_dir: Path | None = None,
    settings: Settings | None = None,
    embedder: PassageEmbedder | None = None,
    engine: AsyncEngine | None = None,
) -> SeedReport:
    """Load the seed files and seed the configured database."""
    settings = settings or get_settings()
    seed_input = load_seed_input(
        data_dir or Path(settings.seed_data_dir),
        settings.chunk_max_chars,
        settings.chunk_overlap_chars,
    )
    if embedder is None:
        embedder = Embedder(settings.embedding_model, cache_dir=settings.fastembed_cache_path)
    owns_engine = engine is None
    engine = engine or create_engine(settings.database_url)
    try:
        report = await seed(engine, seed_input, embedder)
    finally:
        if owns_engine:
            await engine.dispose()
    log.info("seed.completed", **report.as_dict())
    return report


def _configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed PostgreSQL with the synthetic dataset.")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    _configure_logging()
    try:
        asyncio.run(run(args.data_dir))
    except SeedError as exc:
        log.error("seed.failed", error=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
