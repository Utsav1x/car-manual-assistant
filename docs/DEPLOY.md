# Deploying to Streamlit Community Cloud (free)

Streamlit Cloud can't run Ollama, so the deployed app uses:
- **fastembed** for embeddings. It runs the same nomic embedding model inside Python (~130 MB download on first use).
- **A hosted LLM** with an OpenAI-compatible API. Groq has a free tier.

The code doesn't change; only the settings do.

## 1. Get a free Groq API key
1. Go to https://console.groq.com and sign in.
2. **API Keys → Create API Key**, then copy it. It's shown only once.
3. Open https://console.groq.com/docs/models and copy the **model ID** of a current production chat model (a Llama model is a good choice).

## 2. Make sure the code is on GitHub
The repo must be pushed, including `requirements.txt`. Never commit `.env` or `.streamlit/secrets.toml`; they are already in `.gitignore`.

## 3. Create the app
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**.
3. Repository: `Utsav1x/car-manual-assistant` · Branch: `main` · Main file: `app.py`
4. Optional: pick a nice URL, e.g. `car-manual-assistant`.
5. Open **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste this, filling in your values:
     ```toml
     EMBED_BACKEND = "fastembed"
     LLM_BASE_URL = "https://api.groq.com/openai/v1"
     LLM_MODEL = "<model id from step 1>"
     LLM_API_KEY = "<your Groq API key>"
     ```
6. Click **Deploy**. The first build takes a few minutes.

## 4. Try it
Upload a manual, click **Build index** and ask a question. The first index build also downloads the embedding model, so it's slower.

## Good to know
- **Storage is temporary:** the cloud app forgets indexes when it restarts, so you may need to click **Build index** again. That's expected on the free tier.
- **Updating:** every `git push` to `main` redeploys automatically.
- **The app sleeps** after a few days without visitors; opening the link wakes it up.
- **Big manuals** take a few minutes to embed on the free CPU.

## Troubleshooting
| Error | Fix |
|---|---|
| `unsupported version of sqlite3` | `pysqlite3-binary` is in `requirements.txt` and `src/vector_store.py` swaps it in automatically. If you still see this, reboot the app from the Streamlit Cloud menu. |
| `The LLM API key was rejected` | Re-check `LLM_API_KEY` in **Settings → Secrets** (no extra spaces or quotes inside). |
| `Model '...' not found` | The model ID is wrong or retired. Copy a current one from Groq's models page. |
| `Rate limit reached` | The free tier has per-minute limits. Wait a minute. |
| Installation fails on a package | Delete the app and redeploy with Python 3.12 selected in Advanced settings. |
