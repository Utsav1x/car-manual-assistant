"""
Day 11 - Store chunk embeddings in ChromaDB and search them.

Why ChromaDB (instead of plain FAISS):
  FAISS only stores vectors; you'd have to keep the text and page numbers in a
  separate file and match them up by position. ChromaDB stores the vector, the
  chunk text and its metadata (pages, source) together, and saves to disk.
  So the manual is indexed once and is still there after a restart.

Each manual + chunk setting gets its own collection, named from a hash of the
PDF, so uploading the same manual again reuses the saved index.
"""
from __future__ import annotations

import hashlib
import sqlite3
import sys

# Streamlit Cloud ships an SQLite older than ChromaDB needs (3.35+). If so, swap in the
# newer copy from the pysqlite3-binary package. Does nothing on machines with a new SQLite.
if tuple(map(int, sqlite3.sqlite_version.split("."))) < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

import chromadb  # noqa: E402  (must come after the SQLite swap)

from src.chunker import Chunk  # noqa: E402
from src.embeddings import embed_documents, embed_query, model_slug  # noqa: E402

DEFAULT_DB_PATH = "data/chroma"
ADD_BATCH = 64


def collection_name(file_bytes: bytes, chunk_size: int, overlap: int, model: str | None = None) -> str:
    """One collection per manual + chunk settings + embedding model (vectors from different models can't mix)."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"manual-{digest}-c{chunk_size}-o{overlap}-{model or model_slug()}".rstrip("-_.")


class ManualIndex:
    def __init__(self, db_path: str = DEFAULT_DB_PATH, embed_docs=embed_documents, embed_q=embed_query):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embed_docs = embed_docs  # swappable, so tests can use a fake embedder
        self.embed_q = embed_q

    def _collection(self, name: str):
        # embedding_function=None: we pass our own vectors. Cosine distance suits text embeddings.
        return self.client.get_or_create_collection(
            name=name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def count(self, name: str) -> int:
        try:
            return self.client.get_collection(name, embedding_function=None).count()
        except Exception:
            return 0

    def build(self, name: str, chunks: list[Chunk], on_progress=None) -> int:
        """(Re)build the index for one manual. Returns the number of chunks stored."""
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        col = self._collection(name)
        vectors = self.embed_docs([c.text for c in chunks], on_progress=on_progress)
        for i in range(0, len(chunks), ADD_BATCH):
            batch = chunks[i : i + ADD_BATCH]
            col.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors[i : i + ADD_BATCH],
                metadatas=[
                    {
                        "source": c.source,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                        "pages": c.pages_display,  # printed labels, e.g. "4-12–4-13"
                        "section": c.section_display,
                        "token_count": c.token_count,
                    }
                    for c in batch
                ],
            )
        return col.count()

    def search(self, name: str, query: str, k: int = 4) -> list[dict]:
        """Return the k chunks closest in meaning to the query, best first."""
        col = self._collection(name)
        if col.count() == 0:
            return []
        res = col.query(
            query_embeddings=[self.embed_q(query)],
            n_results=min(k, col.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            # cosine similarity = 1 - cosine distance
            {"chunk_id": cid, "text": doc, "score": round(1 - dist, 3), "distance": round(dist, 4), **meta}
            for cid, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
