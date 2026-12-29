"""Tests for the synthetic data generator and the idempotent seeder (Requirements 3 and 4)."""

import ast
import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.models import Advisor, DocumentChunk
from app.rag.chunker import parse_front_matter, split_sections
from scripts import generate_synthetic_data as generator
from scripts.seed_db import SeedError, load_seed_input, seed
from tests.fakes import FakeEmbedder

REQUIRED_SECTIONS = [
    "Overview",
    "Key Benefits",
    "Eligibility",
    "Premiums and Charges",
    "Exclusions",
    "Claims Process",
    "Important Disclosures",
]
SNAPSHOT_COLUMNS = {
    "advisors": "*",
    "products": "*",
    "customers": "*",
    "policies": "*",
    "document_chunks": "id, chunk_key, content_hash, embedding::text, updated_at",
}


class ExplodingEmbedder(FakeEmbedder):
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("embedding failed")


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


async def _snapshot(engine: AsyncEngine) -> dict[str, list[tuple[object, ...]]]:
    snapshot: dict[str, list[tuple[object, ...]]] = {}
    async with engine.connect() as conn:
        for table, columns in SNAPSHOT_COLUMNS.items():
            result = await conn.execute(text(f"SELECT {columns} FROM {table} ORDER BY id"))
            snapshot[table] = [tuple(row) for row in result]
    return snapshot


async def _count(engine: AsyncEngine, model: type) -> int:
    async with engine.connect() as conn:
        return (await conn.execute(select(func.count()).select_from(model))).scalar_one()


def test_generator_produces_required_volumes() -> None:
    dataset = generator.generate()
    seed_data = dataset.seed_data
    assert len(seed_data["advisors"]) >= 3
    assert len(seed_data["customers"]) >= 50
    assert 10 <= len(seed_data["products"]) <= 15
    statuses = {policy["status"] for policy in seed_data["policies"]}
    assert {"ACTIVE", "LAPSED", "CANCELLED"} <= statuses
    brochure_files = sorted(product["brochure_file"] for product in seed_data["products"])
    assert sorted(dataset.brochures) == brochure_files
    cases = dataset.eval_dataset["cases"]
    assert len(cases) == 50
    assert len({case["case_id"] for case in cases}) == 50
    refs = {customer["customer_ref"] for customer in seed_data["customers"]}
    assert all(case["customer_ref"] in refs for case in cases)


def test_generator_output_is_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    generator.write_dataset(generator.generate(seed=7), first)
    generator.write_dataset(generator.generate(seed=7), second)
    assert _files(first) == _files(second)
    assert len(_files(first)) == len(generator.PRODUCTS) + 2


def test_brochures_follow_the_template() -> None:
    for name, brochure in generator.generate().brochures.items():
        meta, body = parse_front_matter(brochure)
        assert set(meta) == {"product_code", "product_name", "version"}
        assert name == f"{meta['product_code']}.md"
        assert [title for title, _ in split_sections(body)] == REQUIRED_SECTIONS
        assert "synthetic document" in brochure.lower()
        assert not any(pattern.search(brochure) for pattern in generator.PROHIBITED_PATTERNS)


def test_eval_dataset_tags_cover_the_boundaries() -> None:
    cases = generator.generate().eval_dataset["cases"]
    tags = {tag for case in cases for tag in case["tags"]}
    expected = {
        "leap_day_birthday",
        "no_eligible_products",
        "multiple_failures",
        "holds_term_lapsed",
        "rule_already_holds",
        "rule_policy_conflict",
        "rule_risk_tier_mismatch",
    }
    assert expected <= tags


def test_coverage_check_rejects_incomplete_cases() -> None:
    dataset = generator.generate()
    customers = dataset.seed_data["customers"]
    policies = dataset.seed_data["policies"]
    with pytest.raises(ValueError, match="coverage is incomplete"):
        generator.check_coverage(dataset.eval_dataset["cases"][:10], customers, policies)


def test_generator_never_imports_the_app_package() -> None:
    tree = ast.parse(Path(generator.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "app" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "app"


def test_unknown_brochure_product_code_is_rejected(data_dir: Path) -> None:
    ghost = "---\nproduct_code: GHOST\n---\n\n## Overview\n\nText.\n"
    (data_dir / "seed_brochures" / "GHOST.md").write_text(ghost, encoding="utf-8")
    with pytest.raises(SeedError, match="GHOST.md: unknown product_code 'GHOST'"):
        load_seed_input(data_dir)


def test_missing_seed_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SeedError, match="seed_data.json not found"):
        load_seed_input(tmp_path)


@pytest.mark.db
async def test_seed_inserts_everything_then_is_idempotent(
    clean_engine: AsyncEngine,
    data_dir: Path,
) -> None:
    seed_input = load_seed_input(data_dir)
    embedder = FakeEmbedder()
    first = await seed(clean_engine, seed_input, embedder)
    assert first.tables["advisors"].inserted == len(seed_input.advisors)
    assert first.tables["products"].inserted == len(seed_input.products)
    assert first.tables["customers"].inserted == len(seed_input.customers)
    assert first.tables["policies"].inserted == len(seed_input.policies)
    assert first.tables["document_chunks"].inserted == len(seed_input.chunks)
    assert first.embedded == len(seed_input.chunks)
    before = await _snapshot(clean_engine)
    second = await seed(clean_engine, load_seed_input(data_dir), embedder)
    assert second.embedded == 0
    for stats in second.tables.values():
        assert (stats.inserted, stats.updated, stats.deleted) == (0, 0, 0)
    assert await _snapshot(clean_engine) == before


@pytest.mark.db
async def test_seed_reembeds_only_changed_chunks(clean_engine: AsyncEngine, data_dir: Path) -> None:
    embedder = FakeEmbedder()
    await seed(clean_engine, load_seed_input(data_dir), embedder)
    brochure = data_dir / "seed_brochures" / "TERM-SHIELD.md"
    original = brochure.read_text(encoding="utf-8")
    edited = original.replace("decided within 30 days", "decided within 20 days")
    assert edited != original
    brochure.write_text(edited, encoding="utf-8")
    embedder.calls.clear()
    report = await seed(clean_engine, load_seed_input(data_dir), embedder)
    assert report.embedded == 1
    assert report.tables["document_chunks"].updated == 1
    assert len(embedder.calls) == 1
    assert "20 days" in embedder.calls[0]


@pytest.mark.db
async def test_seed_deletes_chunks_of_removed_sections(
    clean_engine: AsyncEngine,
    data_dir: Path,
) -> None:
    embedder = FakeEmbedder()
    await seed(clean_engine, load_seed_input(data_dir), embedder)
    brochure = data_dir / "seed_brochures" / "WEALTH-PLUS.md"
    without_exclusions = re.sub(
        r"## Exclusions\n.*?(?=## Claims Process)",
        "",
        brochure.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    brochure.write_text(without_exclusions, encoding="utf-8")
    report = await seed(clean_engine, load_seed_input(data_dir), embedder)
    assert report.tables["document_chunks"].deleted == 1
    async with clean_engine.connect() as conn:
        keys = set((await conn.execute(select(DocumentChunk.chunk_key))).scalars())
    assert "WEALTH-PLUS:exclusions:0" not in keys
    assert "WEALTH-PLUS:claims-process:0" in keys


@pytest.mark.db
async def test_failed_seed_leaves_database_unchanged(
    clean_engine: AsyncEngine,
    data_dir: Path,
) -> None:
    with pytest.raises(RuntimeError, match="embedding failed"):
        await seed(clean_engine, load_seed_input(data_dir), ExplodingEmbedder())
    assert await _count(clean_engine, Advisor) == 0


@pytest.mark.db
async def test_dimension_mismatch_is_rejected(clean_engine: AsyncEngine, data_dir: Path) -> None:
    with pytest.raises(SeedError, match="dimension"):
        await seed(clean_engine, load_seed_input(data_dir), FakeEmbedder(dim=8))


@pytest.mark.db
async def test_concurrent_seeds_are_serialized(clean_engine: AsyncEngine, data_dir: Path) -> None:
    seed_input = load_seed_input(data_dir)
    reports = await asyncio.gather(
        seed(clean_engine, seed_input, FakeEmbedder()),
        seed(clean_engine, seed_input, FakeEmbedder()),
    )
    inserted = sorted(report.tables["advisors"].inserted for report in reports)
    assert inserted == [0, len(seed_input.advisors)]
    assert await _count(clean_engine, Advisor) == len(seed_input.advisors)
