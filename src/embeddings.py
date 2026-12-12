"""
Embeddings: turn text into vectors.

Two interchangeable backends, both running the nomic embedding model:
  - "ollama"    (default, local):  uses Ollama's nomic-embed-text.  One-time: ollama pull nomic-embed-text
  - "fastembed" (for deployment):  runs nomic-embed-text-v1.5 (quantized, ~130 MB) inside Python,
                                   so the app works on Streamlit Cloud where there is no Ollama.
Pick one with the EMBED_BACKEND setting (environment variable or Streamlit secret).

Why nomic: our chunks are 400-800 tokens. Many small embedding models (like
all-MiniLM-L6-v2) silently cut text off after 256 tokens; nomic reads up to 8192.

nomic models expect a prefix saying what the text is:
  "search_document: " for chunks we store, "search_query: " for questions.
"""
from __future__ import annotations

import os
from functools import lru_cache

import requests

BATCH_SIZE = 16


class EmbeddingError(RuntimeError):
    pass


def backend() -> str:
    return os.getenv("EMBED_BACKEND", "ollama").lower()


def model_name() -> str:
    if backend() == "fastembed":
        return os.getenv("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5-Q")
    return os.getenv("EMBED_MODEL", "nomic-embed-text")


def model_slug() -> str:
    """Short id used in collection names, so vectors from different models never mix."""
    return f"{backend()}-{model_name()}".replace("/", "-").replace(":", "-").replace(".", "-")[:40]


# ---------------- Ollama ----------------
def _ollama_embed(texts: list[str]) -> list[list[float]]:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    try:
        r = requests.post(f"{url}/api/embed", json={"model": model_name(), "input": texts}, timeout=300)
    except requests.ConnectionError as e:
        raise EmbeddingError(f"Can't reach Ollama at {url}. Is it running? (run: ollama serve)") from e
    if r.status_code == 404 or "not found" in r.text.lower():
        raise EmbeddingError(f"Model '{model_name()}' isn't installed. Run: ollama pull {model_name()}")
    if not r.ok:
        raise EmbeddingError(f"Ollama error {r.status_code}: {r.text[:200]}")
    return r.json()["embeddings"]


# ---------------- fastembed ----------------
@lru_cache(maxsize=1)
def _fastembed_model():
    try:
        from fastembed import TextEmbedding
    except ImportError as e:
        raise EmbeddingError("fastembed isn't installed. Run: pip install fastembed") from e
    return TextEmbedding(model_name())  # downloads the model on first use


def _fastembed_embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _fastembed_model().embed(texts)]


# ---------------- Public API ----------------
def _embed(texts: list[str]) -> list[list[float]]:
    if backend() == "fastembed":
        return _fastembed_embed(texts)
    if backend() == "ollama":
        return _ollama_embed(texts)
    raise EmbeddingError(f"Unknown EMBED_BACKEND '{backend()}'. Use 'ollama' or 'fastembed'.")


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
