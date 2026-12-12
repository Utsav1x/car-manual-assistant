"""
Day 10 - Chunking with overlap, keeping page metadata.

Why chunk at all?
  An embedding represents one piece of text. A whole 500-page manual can't be one
  vector, and a single sentence carries too little context. Chunks of roughly
  400-800 tokens are a common middle ground: big enough to hold a full procedure
  ("how to change a tyre"), small enough that retrieval stays precise.

How it works:
  1. Split each page into small units (sentences / short paragraphs), each tagged
     with its page.
  2. Pack units into a chunk until adding the next one would pass `chunk_size` tokens.
  3. Start the next chunk with the last ~`overlap` tokens of the previous one, so a
     step that straddles a chunk boundary is still found whole in one of them.
  4. Every chunk records which pages it came from, so answers can cite pages.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from src.pdf_loader import ManualPage


# ---------------- Token counting ----------------
@lru_cache(maxsize=1)
def _encoder():
    """tiktoken's cl100k_base tokenizer (downloads a small file on first use)."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None  # offline: fall back to an estimate


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text))
    # Offline estimate: count words and punctuation marks separately (close to real tokenizers)
    return len(re.findall(r"\w+|[^\w\s]", text))


def tokenizer_name() -> str:
    return "tiktoken cl100k_base" if _encoder() is not None else "offline estimate (tiktoken unavailable)"


# ---------------- Data model ----------------
@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    token_count: int
    page_start: int                 # first PDF page this chunk covers
    page_end: int                   # last PDF page this chunk covers
    page_labels: list[str] = field(default_factory=list)  # printed labels, e.g. ["4-12", "4-13"]
    sections: list[str] = field(default_factory=list)     # manual sections this chunk covers

    @property
    def pages_display(self) -> str:
        labels = list(dict.fromkeys(self.page_labels))  # unique, in order
        return labels[0] if len(labels) == 1 else f"{labels[0]}–{labels[-1]}"

    @property
    def section_display(self) -> str:
        names = [s for s in dict.fromkeys(self.sections) if s]
        return "; ".join(names[:2]) + ("; ..." if len(names) > 2 else "")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Unit:
    text: str
    tokens: int
    page_number: int
    page_label: str
    section: str


# ---------------- Splitting ----------------
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Break a unit that is bigger than a whole chunk into word-based pieces."""
    words, pieces, current = text.split(), [], []
    for w in words:
        current.append(w)
        if count_tokens(" ".join(current)) >= max_tokens:
            pieces.append(" ".join(current))
            current = []
    if current:
        pieces.append(" ".join(current))
    return pieces


def _page_units(page: ManualPage, chunk_size: int) -> list[_Unit]:
    units = []
    for part in _SENTENCE_END.split(page.text):
        part = part.strip()
        if not part:
            continue
        for piece in _split_long(part, chunk_size) if count_tokens(part) > chunk_size else [part]:
            # +1 for the newline that joins units inside a chunk
            units.append(_Unit(piece, count_tokens(piece) + 1, page.page_number, page.page_label, page.section))
    return units


# ---------------- Chunking ----------------
def chunk_pages(pages: list[ManualPage], chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Turn extracted pages into overlapping chunks that remember their pages."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    units = [u for p in pages if p.has_text for u in _page_units(p, chunk_size)]
    if not units:
        return []
    source = pages[0].source

    chunks: list[Chunk] = []
    current: list[_Unit] = []
    current_tokens = 0

    def emit():
        text = "\n".join(u.text for u in current)
        chunks.append(
            Chunk(
                chunk_id=f"{source}::chunk-{len(chunks):04d}",
                source=source,
                text=text,
                token_count=count_tokens(text),
                page_start=current[0].page_number,
                page_end=current[-1].page_number,
                page_labels=[u.page_label for u in current],
                sections=[u.section for u in current],
            )
        )

    for unit in units:
        if current and current_tokens + unit.tokens > chunk_size:
            emit()
            # Overlap: carry the tail of the previous chunk into the next one
            carried, carried_tokens = [], 0
            for prev in reversed(current):
                if carried_tokens + prev.tokens > overlap:
                    break
                carried.insert(0, prev)
                carried_tokens += prev.tokens
            # Make sure overlap + the next unit still fits inside chunk_size
            while carried and carried_tokens + unit.tokens > chunk_size:
                carried_tokens -= carried.pop(0).tokens
            current, current_tokens = carried, carried_tokens
        current.append(unit)
        current_tokens += unit.tokens

    if current:
        emit()
    return chunks


def chunk_stats(chunks: list[Chunk]) -> dict:
    """Numbers for comparing chunk sizes."""
    if not chunks:
        return {"chunks": 0}
    sizes = [c.token_count for c in chunks]
    multi_page = sum(c.page_start != c.page_end for c in chunks)
    return {
        "chunks": len(chunks),
        "avg_tokens": round(sum(sizes) / len(sizes)),
        "min_tokens": min(sizes),
        "max_tokens": max(sizes),
        "multi_page_pct": round(100 * multi_page / len(chunks)),
    }
