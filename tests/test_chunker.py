import pytest

from src.chunker import chunk_pages, chunk_stats, count_tokens
from src.pdf_loader import ManualPage


def page(n, text, label=None):
    return ManualPage("manual.pdf", n, label or str(n), 10, text, len(text))


def numbered_sentences(prefix, count):
    return " ".join(f"{prefix} sentence {i} explains a step of the procedure." for i in range(count))


@pytest.fixture
def pages():
    return [
        page(1, numbered_sentences("Engine", 60), "1-1"),
        page(2, ""),  # an image-only page
        page(3, numbered_sentences("Tyre", 60), "1-3"),
    ]


def test_chunks_stay_under_the_size_limit(pages):
    for size in (400, 600, 800):
        chunks = chunk_pages(pages, chunk_size=size, overlap=50)
        assert chunks, "expected at least one chunk"
        assert all(c.token_count <= size for c in chunks)


def test_bigger_chunk_size_means_fewer_chunks(pages):
    n400 = len(chunk_pages(pages, 400, 50))
    n800 = len(chunk_pages(pages, 800, 50))
    assert n800 < n400


def test_overlap_repeats_text_between_neighbours(pages):
    chunks = chunk_pages(pages, chunk_size=400, overlap=100)
    last_sentence_of_first = chunks[0].text.splitlines()[-1]
    assert last_sentence_of_first in chunks[1].text


def test_no_overlap_means_no_repeats(pages):
    chunks = chunk_pages(pages, chunk_size=400, overlap=0)
    assert chunks[0].text.splitlines()[-1] not in chunks[1].text


def test_page_metadata_is_kept(pages):
    chunks = chunk_pages(pages, chunk_size=400, overlap=50)
    assert chunks[0].page_start == 1 and chunks[0].page_labels[0] == "1-1"
    assert chunks[-1].page_end == 3 and chunks[-1].page_labels[-1] == "1-3"
    assert all(2 not in (c.page_start, c.page_end) for c in chunks)  # empty page skipped
    # every chunk's text really comes from the pages it claims
    for c in chunks:
        if c.page_start == c.page_end == 1:
            assert "Tyre" not in c.text


def test_chunk_ids_are_unique(pages):
    ids = [c.chunk_id for c in chunk_pages(pages, 400, 50)]
    assert len(ids) == len(set(ids))


def test_one_giant_sentence_is_split():
    giant = "word " * 3000  # no punctuation at all
    chunks = chunk_pages([page(1, giant.strip())], chunk_size=400, overlap=0)
    assert len(chunks) > 1 and all(c.token_count <= 400 for c in chunks)


def test_invalid_settings():
    with pytest.raises(ValueError):
        chunk_pages([page(1, "text")], chunk_size=400, overlap=400)


def test_stats(pages):
    s = chunk_stats(chunk_pages(pages, 400, 50))
    assert s["chunks"] > 0 and s["min_tokens"] <= s["avg_tokens"] <= s["max_tokens"]
    assert count_tokens("") == 0
