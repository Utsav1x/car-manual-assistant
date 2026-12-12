"""
Settings loader. Values can come from (first match wins):
  1. real environment variables
  2. a local .env file (git-ignored)                 -> for running on your laptop
  3. Streamlit secrets (.streamlit/secrets.toml or the Streamlit Cloud "Secrets" box) -> for deployment
"""
import os

KEYS = ["EMBED_BACKEND", "EMBED_MODEL", "OLLAMA_URL", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"]


def load_settings() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    try:
        import streamlit as st

        for key in KEYS:
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass  # no secrets file: that's fine locally
