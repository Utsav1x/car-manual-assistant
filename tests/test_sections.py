"""Section detection (Day 13): from PDF bookmarks, or guessed from headings."""
from conftest import make_pdf

from src.chunker import chunk_pages
from src.pdf_loader import extract_pages


def test_sections_come_from_bookmarks():
    pdf = make_pdf(
        ["Tyre text one.", "Tyre text two.", "Wheel change steps.", "Engine light info."],
        bookmarks=[(0, "Tyres", 0), (0, "Tyre pressure", 1), (2, "Changing a wheel", 1), (3, "Warning lights", 0)],
    )
    pages = extract_pages(pdf, "m.pdf")
    assert [p.section for p in pages] == [
        "Tyres › Tyre pressure",
        "Tyres › Tyre pressure",       # no new bookmark: section carries forward
        "Tyres › Changing a wheel",
        "Warning lights",
    ]


def test_sections_guessed_from_headings_without_bookmarks():
    header = "My Car Owner's Manual"  # running header on every page: must be ignored
    pdf = make_pdf([
        f"{header}\nTyre Pressure\nCheck the pressure monthly.",
        f"{header}\nThe pressure should be checked when cold.",
        f"{header}\nJump Starting\nConnect the red lead first.",
        f"{header}\nEngine Oil\nUse the recommended grade.",
    ])
    sections = [p.section for p in extract_pages(pdf, "m.pdf")]
    assert sections == ["Tyre Pressure", "Tyre Pressure", "Jump Starting", "Engine Oil"]


def test_chunks_carry_sections():
    pdf = make_pdf(
        ["Check tyre pressure monthly. " * 5, "Connect the red lead first. " * 5],
        bookmarks=[(0, "Tyres", 0), (1, "Battery", 0)],
    )
    chunks = chunk_pages(extract_pages(pdf, "m.pdf"), chunk_size=400, overlap=0)
    assert chunks[0].section_display == "Tyres; Battery"
