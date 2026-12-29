"""Tests for brochure parsing and chunking (Requirement 4.4)."""

from itertools import pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.rag.chunker import (
    BrochureFormatError,
    chunk_brochure,
    content_hash,
    embedding_text,
    parse_front_matter,
    slugify,
    split_sections,
    split_text,
)
from scripts.generate_synthetic_data import generate

BROCHURE = """\
---
product_code: DEMO
product_name: "Demo Plan"
version: 1.0
---

# Demo Plan

> Synthetic document.

## Overview

First section.

## Key Benefits

- One.
- Two.
"""


def test_parse_front_matter_returns_metadata_and_body() -> None:
    meta, body = parse_front_matter(BROCHURE)
    assert meta == {"product_code": "DEMO", "product_name": "Demo Plan", "version": "1.0"}
    assert body.startswith("\n# Demo Plan")


def test_parse_front_matter_without_header_returns_text() -> None:
    assert parse_front_matter("## Overview\n\nText") == ({}, "## Overview\n\nText")


@pytest.mark.parametrize("text", ["---\nproduct_code: DEMO\n", "---\nnot a pair\n---\nbody"])
def test_parse_front_matter_rejects_malformed_headers(text: str) -> None:
    with pytest.raises(BrochureFormatError):
        parse_front_matter(text)


def test_split_sections_drops_the_preamble() -> None:
    _, body = parse_front_matter(BROCHURE)
    assert split_sections(body) == [
        ("Overview", "First section."),
        ("Key Benefits", "- One.\n- Two."),
    ]


def test_generated_brochure_yields_one_chunk_per_section() -> None:
    _, body = parse_front_matter(generate().brochures["TERM-SHIELD.md"])
    chunks = chunk_brochure("TERM-SHIELD", body, "TERM-SHIELD.md")
    assert len(chunks) == 7
    assert chunks[0].chunk_key == "TERM-SHIELD:overview:0"
    assert chunks[1].chunk_key == "TERM-SHIELD:key-benefits:0"
    assert len({chunk.chunk_key for chunk in chunks}) == len(chunks)
    assert all(chunk.source_file == "TERM-SHIELD.md" for chunk in chunks)


def test_duplicate_sections_are_rejected() -> None:
    with pytest.raises(BrochureFormatError, match="duplicate section"):
        chunk_brochure("X", "## A\n\none\n\n## A\n\ntwo\n", "x.md")


def test_long_sections_are_split_into_overlapping_windows() -> None:
    sentences = (f"Sentence {index} explains one more policy detail." for index in range(60))
    pieces = split_text(" ".join(sentences), max_chars=300, overlap_chars=60)
    assert len(pieces) > 1
    assert all(len(piece) <= 300 for piece in pieces)
    assert all(piece.endswith(".") for piece in pieces)
    for previous, current in pairwise(pieces):
        assert current.split()[0] in previous[-80:]


def test_split_text_validates_settings() -> None:
    with pytest.raises(ValueError):
        split_text("abc", max_chars=10, overlap_chars=10)


def test_short_and_empty_text() -> None:
    assert split_text("  short  ", 100, 10) == ["short"]
    assert split_text("   ", 100, 10) == []


def test_text_without_spaces_is_cut_hard() -> None:
    pieces = split_text("x" * 250, max_chars=100, overlap_chars=10)
    assert [len(piece) for piece in pieces] == [100, 100, 50]


def test_slugify_and_hashes() -> None:
    assert slugify("Premiums and Charges") == "premiums-and-charges"
    embedded = embedding_text("Demo Plan", "Overview", "Body")
    assert embedded == "Demo Plan | Overview\nBody"
    assert content_hash("model-a", embedded) != content_hash("model-b", embedded)
    assert len(content_hash("model-a", embedded)) == 64


words = st.text(alphabet="abcdefghij", min_size=1, max_size=12)


@settings(max_examples=100, deadline=None)
@given(st.lists(words, min_size=1, max_size=300), st.integers(min_value=200, max_value=600))
def test_property_chunks_are_bounded_and_cover_every_word(
    word_list: list[str],
    max_chars: int,
) -> None:
    text = " ".join(word_list)
    pieces = split_text(text, max_chars=max_chars, overlap_chars=50)
    assert pieces == split_text(text, max_chars=max_chars, overlap_chars=50)
    assert all(len(piece) <= max_chars for piece in pieces)
    covered = {word for piece in pieces for word in piece.split()}
    assert set(word_list) <= covered
