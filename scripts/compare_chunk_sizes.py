"""
Day 10 experiment - compare chunk sizes on a real manual.

Run from the project root:
  python -m scripts.compare_chunk_sizes data/manuals/my_manual.pdf

Prints, for each chunk size, how many chunks you get, their token sizes, and how
many chunks span more than one page. Copy the table into the README.
"""
import sys
from pathlib import Path

from src.chunker import chunk_pages, chunk_stats, tokenizer_name
from src.pdf_loader import extract_pages

SETTINGS = [(400, 50), (400, 100), (600, 100), (600, 150), (800, 100), (800, 200)]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m scripts.compare_chunk_sizes <path-to-manual.pdf>")
    path = Path(sys.argv[1])
    pages = extract_pages(path.read_bytes(), path.name)
    print(f"Manual: {path.name} ({len(pages)} pages)   Tokenizer: {tokenizer_name()}\n")

    header = f"| {'chunk size':>10} | {'overlap':>7} | {'chunks':>6} | {'avg tok':>7} | {'min':>4} | {'max':>4} | {'multi-page %':>12} |"
    print(header)
    print("|" + "|".join("-" * (len(col)) for col in header.split("|")[1:-1]) + "|")
    for size, overlap in SETTINGS:
        s = chunk_stats(chunk_pages(pages, chunk_size=size, overlap=overlap))
        print(
            f"| {size:>10} | {overlap:>7} | {s['chunks']:>6} | {s.get('avg_tokens', 0):>7} | "
            f"{s.get('min_tokens', 0):>4} | {s.get('max_tokens', 0):>4} | {s.get('multi_page_pct', 0):>12} |"
        )


if __name__ == "__main__":
    main()
