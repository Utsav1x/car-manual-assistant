"""Smoke test: the Streamlit app starts and shows the welcome screen without errors."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_starts_with_upload_prompt():
    at = AppTest.from_file(APP).run(timeout=60)
    assert not at.exception
    assert at.title[0].value == "🚗 Car Manual Assistant"
    assert "Upload your car's owner's manual" in at.info[0].value
