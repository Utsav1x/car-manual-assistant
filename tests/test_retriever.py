"""Day 12: top-k retrieval, thresholds and evaluation."""
import pytest

from src.chunker import Chunk
from src.retriever import evaluate, retrieve


def chunk(i, text, page, section):
    return Chunk(f"m.pdf::chunk-{i:04d}", "m.pdf", text, len(text.split()), page, page, [f"4-{page}"], [section])


@pytest.fixture
def index(make_index):
    idx = make_index()
    idx.build("col", [
        chunk(0, "Check the tyre pressure monthly when the tyres are cold.", 12, "Tyres › Tyre pressure"),
        chunk(1, "To change the engine oil, open the bonnet and remove the dipstick.", 30, "Maintenance › Engine oil"),
        chunk(2, "The airbag warning light means the airbag system needs service.", 45, "Warning lights"),
        chunk(3, "Connect the red jump lead to the positive terminal of the flat battery.", 50, "Battery › Jump starting"),
    ])
    return idx


def test_top_k_returns_k_ranked_hits_with_metadata(index):
    res = retrieve(index, "col", "how often should I check tyre pressure", k=3)
    assert [h.rank for h in res.hits] == [1, 2, 3]
    best = res.hits[0]
    assert "tyre pressure" in best.text
    assert best.pages == "4-12" and best.page_start == 12
    assert best.section == "Tyres › Tyre pressure"
    assert best.chunk_id == "m.pdf::chunk-0000"
    assert abs(best.score + best.distance - 1) < 1e-3
    assert res.hits[0].score >= res.hits[1].score >= res.hits[2].score
    assert res.latency_ms >= 0


def test_threshold_moves_weak_hits_to_dropped(index):
    res = retrieve(index, "col", "tyre pressure", k=4, min_score=0.3)
    assert res.hits and res.dropped
    assert all(h.score >= 0.3 for h in res.hits)
    assert all(h.score < 0.3 for h in res.dropped)
    assert len(res.as_rows()) == 4


def test_nothing_passes_a_very_high_threshold(index):
    res = retrieve(index, "col", "capital of France", k=4, min_score=0.99)
    assert res.hits == [] and len(res.dropped) == 4
    assert res.best_score < 0.99


def test_empty_query(index):
    assert retrieve(index, "col", "   ").hits == []


def test_k_larger_than_collection(index):
    assert len(retrieve(index, "col", "battery", k=10).hits) == 4


def test_evaluate_hit_rate_and_mrr(index):
    report = evaluate(index, "col", [
        {"question": "tyre pressure monthly", "expected_pages": [12]},
        {"question": "jump lead battery terminal", "expected_pages": [50]},
        {"question": "tyre pressure", "expected_pages": [999]},  # impossible: a miss
    ], k=2)
    assert report["hit_rate"] == pytest.approx(2 / 3, abs=0.01)
    assert report["questions"][0]["found_at_rank"] == 1
    assert report["questions"][2]["found_at_rank"] is None
    assert 0 < report["mrr"] <= report["hit_rate"]
