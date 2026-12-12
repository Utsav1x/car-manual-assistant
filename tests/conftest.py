"""Shared test helpers: a fake embedder (no Ollama needed) and a sample-PDF builder."""
import hashlib
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import src...` works

from src.vector_store import ManualIndex  # noqa: E402


def fake_vector(text, dim=128):
    """Bag-of-words hashed into a vector: texts sharing words get similar vectors."""
    v = np.zeros(dim)
    for word in text.lower().replace(".", " ").replace("?", " ").replace(":", " ").split():
        if word in {"search_document", "search_query"}:
            continue
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


def fake_embed_docs(texts, on_progress=None):
    if on_progress:
        on_progress(len(texts), len(texts))
    return [fake_vector(t) for t in texts]


@pytest.fixture
def make_index(tmp_path):
    def _make(name="db"):
        return ManualIndex(db_path=str(tmp_path / name), embed_docs=fake_embed_docs, embed_q=fake_vector)
    return _make


def make_pdf(pages, bookmarks=None):
    """pages: list of page texts. bookmarks: list of (page_index, title, level)."""
    buf = BytesIO()
    c = canvas.Canvas(buf)
    marks = {}
    for i, title, level in bookmarks or []:
        marks.setdefault(i, []).append((title, level))
    for i, text in enumerate(pages):
        for j, (title, level) in enumerate(marks.get(i, [])):
            key = f"p{i}-{j}"
            c.bookmarkPage(key)
            c.addOutlineEntry(title, key, level=level)
        y = 800
        for line in text.split("\n"):
            if line:
                c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()
