"""
Day 11 - Embeddings with Ollama.

Model: nomic-embed-text (free, runs locally through Ollama).
  Install once:  ollama pull nomic-embed-text
Why this model: our chunks are 400-800 tokens, and many small embedding models
(like all-MiniLM-L6-v2) silently cut text off after 256 tokens. nomic-embed-text
reads much longer inputs, so the whole chunk counts.

nomic-embed-text expects a prefix that says what the text is:
  "search_document: " for chunks we store, "search_query: " for questions.
"""
from __future__ import annotations

import os

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
BATCH_SIZE = 16


class EmbeddingError(RuntimeError):
    pass


def _embed(texts: list[str]) -> list[list[float]]:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=300
        )
    except requests.ConnectionError as e:
        raise EmbeddingError(f"Can't reach Ollama at {OLLAMA_URL}. Is it running? (run: ollama serve)") from e
    if r.status_code == 404 or "not found" in r.text.lower():
        raise EmbeddingError(f"Model '{EMBED_MODEL}' isn't installed. Run: ollama pull {EMBED_MODEL}")
    if not r.ok:
        raise EmbeddingError(f"Ollama error {r.status_code}: {r.text[:200]}")
    return r.json()["embeddings"]


def embed_documents(texts: list[str], on_progress=None) -> list[list[float]]:
    """Embed chunks in batches. on_progress(done, total) is called after each batch."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = [f"search_document: {t}" for t in texts[i : i + BATCH_SIZE]]
        vectors.extend(_embed(batch))
        if on_progress:
            on_progress(min(i + BATCH_SIZE, len(texts)), len(texts))
    return vectors


def embed_query(text: str) -> list[float]:
    return _embed([f"search_query: {text}"])[0]
