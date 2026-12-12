"""
Day 12 - Measure retrieval quality on your own test questions.

1. Copy eval/questions.example.json to eval/questions.json
2. Write 10-20 real questions and the PDF page numbers where the answer is
3. Run:
   python -m scripts.eval_retrieval data/manuals/my_manual.pdf eval/questions.json -k 4

Prints hit rate@k (how often a right page is in the top k) and MRR (how high it ranks).
Try different chunk sizes with --chunk-size to see which retrieves best.
"""
import argparse
import json
from pathlib import Path

from scripts.query import get_index
from src.retriever import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=600)
    ap.add_argument("--overlap", type=int, default=100)
    a = ap.parse_args()

    questions = json.loads(a.questions.read_text(encoding="utf-8"))
    index, name = get_index(a.pdf, a.chunk_size, a.overlap)
    report = evaluate(index, name, questions, a.k)

    for row in report["questions"]:
        mark = f"rank {row['found_at_rank']}" if row["found_at_rank"] else "MISS"
        print(f"[{mark:>6}] {row['question']}  (expected {row['expected_pages']}, got {row['top_pages']})")
    print(
        f"\nchunk size {a.chunk_size}, overlap {a.overlap}:  "
        f"hit rate@{report['k']} = {report['hit_rate']:.0%}   MRR = {report['mrr']:.2f}"
    )


if __name__ == "__main__":
    main()
