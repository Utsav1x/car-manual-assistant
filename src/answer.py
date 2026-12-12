"""
Day 13 - Answers grounded in the manual, with page and section citations.

How it works:
  1. The retrieved chunks are numbered [S1], [S2], ... and given to the LLM together
     with their page and section.
  2. The prompt requires a citation after every fact and says exactly what to reply
     when the manual doesn't contain the answer.
  3. After the LLM answers, the app CHECKS the citations: it keeps only ones that point
     to a real excerpt, flags answers with no citations, and turns [S2] into a readable
     "(p. 4-12, Changing a wheel)".
  4. If retrieval found nothing relevant (all scores below the threshold), the LLM is
     not called at all, so it can't make something up.

Why the LLM cites [S1] instead of writing page numbers itself: small models copy page
numbers wrongly. Mapping ids back to the stored metadata keeps every citation exact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.retriever import Hit, RetrievalResult

NOT_FOUND = "I couldn't find this in the manual."

SYSTEM_PROMPT = f"""You are Car Manual Assistant. You answer questions about the user's car using ONLY the numbered manual excerpts you are given.

Rules:
1. Use only facts stated in the excerpts. Never add outside knowledge, even if you are sure it is correct.
2. After every sentence or bullet that states a fact, cite the excerpt(s) it came from, like [S1] or [S1][S3].
3. If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}" and nothing else.
4. Copy numbers, units, part names and warnings exactly as written in the excerpts.
5. If an excerpt says to stop driving, contact a dealer or get professional help, say so clearly.
6. Be concise. Use short numbered steps for procedures."""


# ---------------- Prompt ----------------
def short_section(section: str) -> str:
    """'Tyres › Changing a wheel; Battery › Jump starting' -> 'Changing a wheel / Jump starting'
    (the most specific part of each section, at most two)."""
    parts = [p.strip().split("›")[-1].strip() for p in section.split(";") if p.strip() and p.strip() != "..."]
    return " / ".join(dict.fromkeys(parts[:2]))


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        section = h.section or "unknown"
        blocks.append(f"[S{i}] (page {h.pages}; section: {section})\n{h.text}")
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = (
        f"Manual excerpts:\n\n{build_context(hits)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts, citing them like [S1]."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------- Citations ----------------
_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S?\d+)*)\s*\]", re.IGNORECASE)


def _ids_in(group: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", group)]


def cited_ids(text: str) -> list[int]:
    """All source numbers cited in the text, in order of first appearance."""
    seen: dict[int, None] = {}
    for m in _CITATION.finditer(text):
        for n in _ids_in(m.group(1)):
            seen.setdefault(n, None)
    return list(seen)


def format_source(h: Hit) -> str:
    section = short_section(h.section)
    return f"p. {h.pages}, {section}" if section else f"p. {h.pages}"


def render_citations(text: str, hits: list[Hit]) -> str:
    """Replace [S1][S3] with a readable '(p. 4-12, Changing a wheel; p. 5-3, Jack)'. Unknown ids are dropped."""

    def replace(m):
        labels = [format_source(hits[n - 1]) for n in _ids_in(m.group(1)) if 1 <= n <= len(hits)]
        return f" *({'; '.join(dict.fromkeys(labels))})*" if labels else ""

    rendered = re.sub(r"[ \t]*" + _CITATION.pattern, replace, text, flags=re.IGNORECASE)
    # neighbouring groups like [S1][S2] become two brackets side by side; merge them
    rendered = re.sub(r"\)\*\s*\*\(", "; ", rendered)
    return re.sub(r"[ \t]+([.,;:])", r"\1", rendered).strip()


# ---------------- Checking the answer ----------------
@dataclass
class Answer:
    status: str                 # "answered" | "not_found" | "no_citations" | "no_context"
    raw: str                    # exactly what the LLM wrote
    rendered: str               # with readable citations
    sources: list[Hit] = field(default_factory=list)  # excerpts actually cited
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return self.status == "answered"


def no_context_answer(retrieval: RetrievalResult) -> Answer:
    """Used when nothing passed the similarity threshold: don't call the LLM at all."""
    msg = (
        f"{NOT_FOUND} The closest passage only scored {retrieval.best_score:.2f} similarity, "
        "below the relevance threshold. Try rephrasing, using words the manual might use."
    )
    return Answer("no_context", msg, msg)


def check_answer(raw: str, hits: list[Hit]) -> Answer:
    raw = raw.strip()
    if NOT_FOUND.lower().rstrip(".") in raw.lower():
        return Answer("not_found", raw, NOT_FOUND)
    ids = cited_ids(raw)
    valid = [n for n in ids if 1 <= n <= len(hits)]
    invalid = [n for n in ids if n not in valid]
    sources = [hits[n - 1] for n in valid]
    status = "answered" if valid else "no_citations"
    return Answer(status, raw, render_citations(raw, hits), sources, invalid)
