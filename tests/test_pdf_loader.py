"""
Tests for the PDF loader. Run from the project root:  pytest -q
Builds a small PDF in memory, so no real manual is needed.
"""
import json
from io import BytesIO

import pytest
from reportlab.pdfgen import canvas

from src.pdf_loader import clean_text, extract_pages, search_pages, summarize, to_json


def make_pdf(page_texts):
    """Create a PDF in memory; an empty string makes a page with no text."""
    buf = BytesIO()
    c = canvas.Canvas(buf)
    for text in page_texts:
        y = 800
        for line in text.split("\n"):
            if line:
                c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def manual_pages():
    pdf = make_pdf([
        "Owner's Manual\nModel X 2026",
        "",  # e.g. a full-page diagram
        "Tyre pressure\nCheck tyre pressure monthly when the tyres are cold.",
    ])
    return extract_pages(pdf, "test_manual.pdf")


def test_one_record_per_page_with_metadata(manual_pages):
    assert len(manual_pages) == 3
    assert [p.page_number for p in manual_pages] == [1, 2, 3]
    assert all(p.total_pages == 3 for p in manual_pages)
    assert all(p.source == "test_manual.pdf" for p in manual_pages)
    assert manual_pages[0].page_label == "1"


def test_text_lands_on_the_right_page(manual_pages):
    assert "Owner's Manual" in manual_pages[0].text
    assert "Check tyre pressure monthly" in manual_pages[2].text


def test_empty_pages_are_flagged(manual_pages):
    assert not manual_pages[1].has_text
    assert summarize(manual_pages)["empty_pages"] == [2]


def test_search_finds_pages(manual_pages):
    assert [p.page_number for p in search_pages(manual_pages, "TYRE")] == [3]
    assert search_pages(manual_pages, "") == []


def test_json_export_keeps_metadata(manual_pages):
    data = json.loads(to_json(manual_pages))
    assert data[2]["page_number"] == 3 and data[2]["source"] == "test_manual.pdf"


def test_clean_text():
    assert clean_text("brake-\nfluid   level\n\n\n\nnext") == "brakefluid level\n\nnext"


def test_not_a_pdf_gives_clear_error():
    with pytest.raises(ValueError, match="Could not read"):
        extract_pages(b"this is not a pdf", "notes.txt")
