"""Split Markdown brochures into section-aware chunks for embedding (Requirement 4.4).

A brochure is YAML-style front matter (``key: value`` lines between ``---`` markers) followed by
Markdown. Each ``## `` heading starts a section; text before the first section (the document
title and the synthetic-data banner) is not chunked. Sections longer than ``max_chars`` are cut
into overlapping windows that end at sentence boundaries where possible.
"""

import hashlib
import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")
WHITESPACE = re.compile(r"\s")
FRONT_MATTER_END = "\n---\n"


class BrochureFormatError(ValueError):
    """Raised when a brochure's front matter or sections cannot be parsed."""


@dataclass(frozen=True, slots=True)
class BrochureChunk:
    chunk_key: str
    product_code: str
    section: str
    chunk_index: int
    content: str
    source_file: str


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return the front matter as a dict and the remaining Markdown body."""
    text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return {}, text
    end = text.find(FRONT_MATTER_END, 3)
    if end == -1:
        raise BrochureFormatError("front matter is not closed by a '---' line")
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        if not separator or not key.strip():
            raise BrochureFormatError(f"invalid front matter line: {line!r}")
        meta[key.strip()] = value.strip().strip("\"'")
    body_start = end + len(FRONT_MATTER_END)
    return meta, text[body_start:]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return ``(title, content)`` pairs for each non-empty ``## `` section."""
    sections: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
    result: list[tuple[str, str]] = []
    for title, lines in sections:
        content = "\n".join(lines).strip()
        if content:
            result.append((title, content))
    return result


def split_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Cut text into windows of at most ``max_chars`` that overlap by up to ``overlap_chars``."""
    if max_chars <= 0 or not 0 <= overlap_chars < max_chars:
        raise ValueError("require max_chars > 0 and 0 <= overlap_chars < max_chars")
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            end = _cut_point(text, start, end)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap_chars, start + 1)
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return pieces


def _cut_point(text: str, start: int, end: int) -> int:
    """Prefer the last sentence end, then the last space, in the second half of the window."""
    window = text[start:end]
    floor = len(window) // 2
    for pattern in (SENTENCE_END, WHITESPACE):
        ends = [match.end() for match in pattern.finditer(window) if match.end() > floor]
        if ends:
            return start + ends[-1]
    return end


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def chunk_brochure(
    product_code: str,
    body: str,
    source_file: str,
    max_chars: int = 1000,
    overlap_chars: int = 150,
) -> list[BrochureChunk]:
    """Chunk one brochure body; keys look like ``TERM-SHIELD:key-benefits:0``."""
    chunks: list[BrochureChunk] = []
    seen: set[str] = set()
    for title, content in split_sections(body):
        slug = slugify(title)
        if slug in seen:
            raise BrochureFormatError(f"duplicate section {title!r} in {source_file}")
        seen.add(slug)
        for index, piece in enumerate(split_text(content, max_chars, overlap_chars)):
            chunk = BrochureChunk(
                chunk_key=f"{product_code}:{slug}:{index}",
                product_code=product_code,
                section=title,
                chunk_index=index,
                content=piece,
                source_file=source_file,
            )
            chunks.append(chunk)
    return chunks


def embedding_text(product_name: str, section: str, content: str) -> str:
    """Return the text embedded for a chunk; the stored content stays as written."""
    return f"{product_name} | {section}\n{content}"


def content_hash(model_name: str, text: str) -> str:
    """Hash the model name with the embedded text, so a model change forces re-embedding."""
    return hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()
