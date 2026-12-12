"""
Vector store tests. Uses a tiny fake embedder (word hashing) so the tests run
without Ollama; the real app uses nomic-embed-text.
"""
import hashlib

import numpy as np
import pytest

from src.chunker import Chunk
from src.vector_store import ManualIndex, collection_name


def fake_vector(text, dim=128):
    v = np.zeros(dim)
    for word in text.lower().replace(".", " ").replace("?", " ").split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


def fake_embed_docs(texts, on_progress=None):
    if on_progress:
        on_progress(len(texts), len(texts))
    return [fake_vector(t) for t in texts]


def make_chunk(i, text, page):
    return Chunk(f"m.pdf::chunk-{i:04d}", "m.pdf", text, len(text.split()), page, page, [f"4-{page}"])


@pytest.fixture
def index(tmp_path):
    return ManualIndex(db_path=str(tmp_path / "chroma"), embed_docs=fake_embed_docs, embed_q=fake_vector)


@pytest.fixture
def chunks():
    return [
        make_chunk(0, "Check the tyre pressure monthly when the tyres are cold.", 12),
        make_chunk(1, "To change the engine oil, open the bonnet and remove the dipstick.", 30),
        make_chunk(2, "The airbag warning light means the airbag system needs service.", 45),
    ]


def test_build_and_count(index, chunks):
    assert index.build("test-col", chunks) == 3
    assert index.count("test-col") == 3


def test_search_returns_best_match_with_pages(index, chunks):
    index.build("test-col", chunks)
    hits = index.search("test-col", "how often should I check tyre pressure", k=2)
    assert len(hits) == 2
    assert "tyre pressure" in hits[0]["text"]
    assert hits[0]["page_start"] == 12 and hits[0]["pages"] == "4-12"
    assert hits[0]["score"] >= hits[1]["score"]


def test_index_survives_restart(tmp_path, chunks):
    path = str(tmp_path / "chroma")
    ManualIndex(path, fake_embed_docs, fake_vector).build("test-col", chunks)
    reopened = ManualIndex(path, fake_embed_docs, fake_vector)
    assert reopened.count("test-col") == 3


def test_rebuild_replaces_old_chunks(index, chunks):
    index.build("test-col", chunks)
    index.build("test-col", chunks[:1])
    assert index.count("test-col") == 1


def test_missing_collection_counts_zero(index):
    assert index.count("does-not-exist") == 0


def test_collection_name_depends_on_file_and_settings():
    a = collection_name(b"pdf-1", 600, 100)
    assert a != collection_name(b"pdf-2", 600, 100)
    assert a != collection_name(b"pdf-1", 800, 100)
    assert a == collection_name(b"pdf-1", 600, 100)


def test_search_returns_chunk_id_section_and_distance(index):
    c = Chunk("m.pdf::chunk-0007", "m.pdf", "Jump start with red lead first.", 6, 50, 51, ["7-1", "7-2"], ["Battery › Jump starting"])
    index.build("test-col", [c])
    h = index.search("test-col", "jump start", k=1)[0]
    assert h["chunk_id"] == "m.pdf::chunk-0007"
    assert h["section"] == "Battery › Jump starting" and h["pages"] == "7-1–7-2"
    assert abs(h["score"] + h["distance"] - 1) < 1e-3


def test_different_embedding_models_get_different_collections():
    assert collection_name(b"pdf", 600, 100, model="ollama-nomic") != collection_name(b"pdf", 600, 100, model="fastembed-nomic")
