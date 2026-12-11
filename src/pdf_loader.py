"""
Step 2 - PDF upload and text extraction, preserving page metadata.

Every page of the manual becomes a ManualPage record that remembers:
  - which file it came from
  - its physical page number (1, 2, 3, ...)
  - its printed page label (car manuals often print labels like "4-12" or "iii")
  - its cleaned text

Keeping the page information now lets the assistant cite exact pages later
("see page 4-12 of the manual").
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from io import BytesIO

from pypdf import PdfReader


@dataclass
class ManualPage:
    source: str        # file name of the manual
    page_number: int   # physical page in the PDF, starting at 1
    page_label: str    # page number printed in the manual, e.g. "4-12"; same as page_number if none
    total_pages: int
    text: str
    char_count: int

    @property
    def has_text(self) -> bool:
        return self.char_count > 0


def clean_text(text: str) -> str:
    """Tidy up text from a PDF page without changing its meaning."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # re-join words split by a hyphen at line end
    text = re.sub(r"[ \t]+", " ", text)            # collapse runs of spaces/tabs
    text = re.sub(r" *\n *", "\n", text)           # trim spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)         # at most one blank line in a row
    return text.strip()


def _page_labels(reader: PdfReader) -> list[str]:
    """Printed page labels if the PDF defines them, otherwise 1, 2, 3..."""
    count = len(reader.pages)
    try:
        labels = list(reader.page_labels)
        if len(labels) == count:
            return labels
    except Exception:
        pass
    return [str(i + 1) for i in range(count)]


def extract_pages(file_bytes: bytes, source: str) -> list[ManualPage]:
    """Read a PDF (as bytes) and return one ManualPage per page."""
    try:
        reader = PdfReader(BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Could not read '{source}' as a PDF: {e}") from e

    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):  # many manuals are "encrypted" with an empty password
                raise ValueError
        except Exception as e:
            raise ValueError(f"'{source}' is password-protected. Remove the password and try again.") from e

    labels = _page_labels(reader)
    total = len(reader.pages)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""  # one broken page shouldn't stop the whole manual
        text = clean_text(raw)
        pages.append(ManualPage(source, i + 1, labels[i], total, text, len(text)))
    return pages


def summarize(pages: list[ManualPage]) -> dict:
    """Quick stats for the sidebar."""
    empty = [p.page_number for p in pages if not p.has_text]
    return {
        "total_pages": len(pages),
        "pages_with_text": len(pages) - len(empty),
        "empty_pages": empty,  # usually scanned images or full-page diagrams
        "total_chars": sum(p.char_count for p in pages),
    }


def to_json(pages: list[ManualPage]) -> str:
    """Export the extracted pages, metadata included, as JSON."""
    return json.dumps([asdict(p) for p in pages], indent=2, ensure_ascii=False)


def search_pages(pages: list[ManualPage], query: str) -> list[ManualPage]:
    """Simple case-insensitive keyword search, used by the page browser."""
    q = query.lower().strip()
    return [p for p in pages if q and q in p.text.lower()]
