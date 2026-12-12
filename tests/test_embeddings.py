"""Embedding backends: switching between Ollama and fastembed (models are faked)."""
import numpy as np
import pytest

from src import embeddings


class FakeModel:
    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen.extend(texts)
        return (np.ones(4) * len(t) for t in texts)


def test_fastembed_backend_adds_nomic_prefixes(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "fastembed")
    fake = FakeModel()
    monkeypatch.setattr(embeddings, "_fastembed_model", lambda: fake)
    docs = embeddings.embed_documents(["oil change", "tyre pressure"])
    q = embeddings.embed_query("how often?")
    assert len(docs) == 2 and len(q) == 4
    assert fake.seen == ["search_document: oil change", "search_document: tyre pressure", "search_query: how often?"]
    assert embeddings.model_name() == "nomic-ai/nomic-embed-text-v1.5-Q"


def test_model_slug_differs_per_backend(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "ollama")
    ollama = embeddings.model_slug()
    monkeypatch.setenv("EMBED_BACKEND", "fastembed")
    assert embeddings.model_slug() != ollama


def test_progress_callback_reports_batches(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "fastembed")
    monkeypatch.setattr(embeddings, "_fastembed_model", lambda: FakeModel())
    calls = []
    embeddings.embed_documents([f"t{i}" for i in range(40)], on_progress=lambda d, t: calls.append((d, t)))
    assert calls == [(16, 40), (32, 40), (40, 40)]


def test_unknown_backend(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "magic")
    with pytest.raises(embeddings.EmbeddingError, match="Unknown EMBED_BACKEND"):
        embeddings.embed_query("x")


def test_ollama_not_running_gives_clear_error(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "ollama")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens here
    with pytest.raises(embeddings.EmbeddingError, match="Can't reach Ollama"):
        embeddings.embed_query("x")
