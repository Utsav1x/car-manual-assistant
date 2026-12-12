"""
Day 12 - Query the manual from the terminal and see exactly what retrieval returns.

  python -m scripts.query data/manuals/my_manual.pdf "How do I check the tyre pressure?"
  python -m scripts.query data/manuals/my_manual.pdf "jump start" -k 6 --min-score 0.4 --full

Builds the index the first time (same settings as the app), then prints the top-k
chunks with score, pages and section.
"""
import argparse
from pathlib import Path

from src.chunker import chunk_pages
from src.pdf_loader import extract_pages
from src.retriever import retrieve
from src.vector_store import ManualIndex, collection_name


def get_index(pdf: Path, chunk_size: int, overlap: int):
    data = pdf.read_bytes()
    index = ManualIndex()
    name = collection_name(data, chunk_size, overlap)
    if not index.count(name):
        print("Index not found - building it (one time)...")
        chunks = chunk_pages(extract_pages(data, pdf.name), chunk_size, overlap)
        index.build(name, chunks, on_progress=lambda d, t: print(f"  embedded {d}/{t}", end="\r"))
        print()
    return index, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--chunk-size", type=int, default=600)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--full", action="store_true", help="print whole chunks, not previews")
    a = ap.parse_args()

    index, name = get_index(a.pdf, a.chunk_size, a.overlap)
    res = retrieve(index, name, a.question, a.k, a.min_score)
    print(f'\nQuery: "{res.query}"   top-{a.k}   {res.latency_ms} ms\n')
    for h in res.hits + res.dropped:
        flag = "" if h in res.hits else "  [below min score]"
        print(f"#{h.rank}  score {h.score:.3f}  page {h.pages}  section: {h.section or '-'}  ({h.token_count} tok){flag}")
        text = h.text if a.full else h.text[:300].replace("\n", " ") + "..."
        print(f"    {text}\n")


if __name__ == "__main__":
    main()
