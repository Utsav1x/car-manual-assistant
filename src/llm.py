"""
LLM client. Works with any OpenAI-compatible endpoint:
  - Ollama, local and free (default):  LLM_BASE_URL=http://localhost:11434/v1   LLM_MODEL=llama3.2
  - Groq, OpenAI, etc. (used when deployed):  set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY
Settings come from environment variables or Streamlit secrets.
"""
from __future__ import annotations

import os

from openai import APIConnectionError, AuthenticationError, NotFoundError, OpenAI, RateLimitError


class LLMError(RuntimeError):
    pass


def settings() -> dict:
    return {
        "base_url": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        "model": os.getenv("LLM_MODEL", "llama3.2"),
        "api_key": os.getenv("LLM_API_KEY") or "not-needed",  # Ollama ignores the key
    }


def stream_chat(messages: list[dict], temperature: float = 0.1, model: str | None = None):
    """Yield the reply piece by piece. Low temperature = stick to the facts."""
    cfg = settings()
    model = model or cfg["model"]
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], max_retries=1)
    try:
        stream = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, stream=True
        )
        for chunk in stream:
            if chunk.choices:
                yield chunk.choices[0].delta.content or ""
    except APIConnectionError as e:
        raise LLMError(f"Can't reach the LLM at {cfg['base_url']}. Is Ollama running? (ollama serve)") from e
    except AuthenticationError as e:
        raise LLMError("The LLM API key was rejected. Check LLM_API_KEY.") from e
    except NotFoundError as e:
        raise LLMError(f"Model '{model}' not found. With Ollama, run: ollama pull {model}") from e
    except RateLimitError as e:
        raise LLMError("Rate limit reached on the LLM API. Wait a minute and try again.") from e
