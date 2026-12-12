"""
Day 12 - Top-k retrieval with everything you need to debug it.

retrieve() asks the vector store for the k closest chunks to a question and
returns them with their rank, similarity score, pages and section, plus timing.
A minimum-score threshold drops weak matches, so the LLM (Day 13) is never
handed text that has nothing to do with the question.

Rule of thumb for similarity scores with nomic embeddings (check on your manual!):
  ~0.6+ strong match · 0.45-0.6 related · below ~0.4 usually unrelated
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.vector_store import ManualIndex


@dataclass
class Hit:
    rank: int
    chunk_id: str
    text: str
    score: float          # cosine similarity, higher = closer
    distance: float       # cosine distance = 1 - score
    pages: str            # printed page labels, e.g. "4-12" or "4-12–4-13"
    page_start: int
    page_end: int
    section: str
    token_count: int
    source: str


@dataclass
class RetrievalResult:
    query: str
    k: int
    min_score: float
    hits: list[Hit] = field(default_factory=list)      # kept: score >= min_score
    dropped: list[Hit] = field(default_factory=list)   # returned by the DB but below the threshold
    latency_ms: float = 0.0

    @property
    def best_score(self) -> float:
        all_hits = self.hits + self.dropped
        return max((h.score for h in all_hits), default=0.0)

    def as_rows(self) -> list[dict]:
        """Table rows for the debug view."""
        return [
            {
                "rank": h.rank,
                "score": h.score,
                "kept": h in self.hits,
                "pages": h.pages,
                "section": h.section,
                "tokens": h.token_count,
                "chunk_id": h.chunk_id,
                "preview": h.text[:120].replace("\n", " ") + "...",
            }
            for h in self.hits + self.dropped
        ]


def retrieve(index: ManualIndex, collection: str, query: str, k: int = 4, min_score: float = 0.0) -> RetrievalResult:
    query = query.strip()
    result = RetrievalResult(query=query, k=k, min_score=min_score)
    if not query:
        return result
    start = time.perf_counter()
    raw = index.search(collection, query, k)
    result.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    for rank, r in enumerate(raw, 1):
        hit = Hit(
            rank=rank,
            chunk_id=r.get("chunk_id", ""),
            text=r["text"],
            score=r["score"],
            distance=r.get("distance", round(1 - r["score"], 4)),
            pages=r.get("pages", ""),
            page_start=r.get("page_start", 0),
            page_end=r.get("page_end", 0),
            section=r.get("section", ""),
            token_count=r.get("token_count", 0),
            source=r.get("source", ""),
        )
        (result.hits if hit.score >= min_score else result.dropped).append(hit)
    return result


# ---------------- Retrieval evaluation ----------------
def evaluate(index: ManualIndex, collection: str, questions: list[dict], k: int = 4) -> dict:
    """
    questions: [{"question": "...", "expected_pages": [142, 143]}, ...]  (PDF page numbers)
    A question counts as a hit if any of the top-k chunks covers one of its expected pages.
    Returns hit rate @k and MRR (mean reciprocal rank: 1 if the right chunk is first, 1/2 if second...).
    """
    rows, hits, rr_total = [], 0, 0.0
    for q in questions:
        expected = set(q["expected_pages"])
        res = retrieve(index, collection, q["question"], k)
        first_rank = next(
            (h.rank for h in res.hits if expected & set(range(h.page_start, h.page_end + 1))), None
        )
        hits += first_rank is not None
        rr_total += 1 / first_rank if first_rank else 0
        rows.append({
            "question": q["question"],
            "expected_pages": sorted(expected),
            "found_at_rank": first_rank,
            "top_pages": [h.pages for h in res.hits],
        })
    n = max(len(questions), 1)
    return {"k": k, "hit_rate": round(hits / n, 3), "mrr": round(rr_total / n, 3), "questions": rows}
