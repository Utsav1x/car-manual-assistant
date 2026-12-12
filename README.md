# 🚗 Car Manual Assistant

**Ask questions about your car and get answers taken only from its owner's manual, with the page and section for every fact.**

Upload a car manual PDF, then ask things like *"What should my tyre pressure be?"* or *"What does the flashing engine light mean?"*. The assistant finds the relevant passages, answers from them only, and cites them, for example *(p. 4-12, Changing a wheel)*. If the manual doesn't cover the question, it says so instead of guessing.

> **Live demo:** _add your Streamlit Cloud link here_  ·  **Video:** _add your demo video link here_

<!-- After adding your screenshot (see docs/DEMO.md), remove these comment markers: ![Ask tab](docs/screenshots/ask.png) -->

## Features
- 📄 **Page-aware PDF extraction:** keeps PDF page numbers, the **printed page labels** (like `4-12`) and **sections** (from the PDF's bookmarks, or detected from headings)
- 🧩 **Token-based chunking:** 400–800-token chunks with overlap; each chunk remembers its pages and sections
- 🔢 **Local embeddings:** `nomic-embed-text` (8192-token context, so whole chunks are embedded)
- 🗄️ **ChromaDB vector store:** saved on disk, so a manual is indexed once
- 🔎 **Top-k retrieval with a debug view:** similarity scores, threshold, the exact prompt sent to the LLM
- 💬 **Grounded answers with citations:** the LLM must cite `[S1]`-style sources; the app checks the citations and turns them into page + section
- 🛑 **Refuses instead of guessing:** if nothing relevant is retrieved, the LLM isn't called at all
- ✅ **48 automated tests** (pytest), runnable without Ollama

## How it works
```
           ┌────────────── indexing (once per manual) ──────────────┐
PDF ──► pages + page labels + sections ──► overlapping chunks (400–800 tokens)
                                        ──► embeddings (nomic) ──► ChromaDB
           └────────────────────────────────────────────────────────┘

question ──► embedding ──► top-k similar chunks (score ≥ threshold)
         ──► prompt with numbered sources [S1]…[Sk] + strict rules
         ──► LLM answer ──► citation check ──► "(p. 4-12, Changing a wheel)"
```

### Key design decisions
| Decision | Why |
|---|---|
| Keep page labels and sections from the start | Answers can cite the page number printed in the manual, not just the PDF page index |
| Chunks of 400–800 tokens with ~100-token overlap | Big enough for a full procedure; the overlap stops steps getting cut in half. Sizes compared with `scripts/compare_chunk_sizes.py` |
| `nomic-embed-text` instead of `all-MiniLM-L6-v2` | MiniLM truncates at 256 tokens and would ignore most of each chunk; nomic reads up to 8192 |
| ChromaDB instead of FAISS | It stores vectors, text and page metadata together and saves to disk; FAISS would need a separate metadata store |
| The LLM cites `[S1]`, and the app adds page numbers | Small models copy page numbers wrongly; mapping ids back to stored metadata keeps every citation exact |
| Similarity threshold before calling the LLM | If no passage is relevant, the model never sees unrelated text, so it can't make up an answer from it |
| OpenAI-compatible LLM client | The same code runs with local Ollama or a hosted API like Groq |

## Results
_Fill these in after running the scripts on your manual (see "Evaluate" below)._

**Chunk size comparison** (`scripts/compare_chunk_sizes.py`, manual: ______, ___ pages)

| chunk size | overlap | chunks | avg tokens | spans 2+ pages |
|-----------:|--------:|-------:|-----------:|---------------:|
| 400 | 100 | | | |
| 600 | 100 | | | |
| 800 | 100 | | | |

**Retrieval quality** (`scripts/eval_retrieval.py`, 10 test questions)

| chunk size | hit rate @4 | MRR |
|-----------:|------------:|----:|
| 400 | | |
| 600 | | |
| 800 | | |

**What I found:** _e.g. "600 tokens gave the best hit rate; 400 split procedures across chunks, 800 mixed unrelated topics."_

## Run locally
Needs Python 3.10+ and [Ollama](https://ollama.com). On Windows, use WSL (Ubuntu).
```bash
git clone https://github.com/Utsav1x/car-manual-assistant.git
cd car-manual-assistant
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text      # embeddings
ollama pull llama3.2              # answers

streamlit run app.py
```
Open http://localhost:8501, upload a manual, click **Build index**, and ask away.

Settings (embedding backend, LLM endpoint and model) can be changed in a `.env` file; see `.env.example`.

## Evaluate
```bash
# compare chunk sizes
python -m scripts.compare_chunk_sizes data/manuals/<manual>.pdf

# ask from the terminal and see the retrieved chunks
python -m scripts.query data/manuals/<manual>.pdf "How do I change a flat tyre?" -k 4

# retrieval quality: write questions + the PDF pages that answer them
cp eval/questions.example.json eval/questions.json      # then edit it
python -m scripts.eval_retrieval data/manuals/<manual>.pdf eval/questions.json --chunk-size 600
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
The tests cover extraction, sections, chunking, the vector store, retrieval, citation checking, embedding backends and an app smoke test. They use a fake embedder, so they run without Ollama.

## Deploy
The app runs on **Streamlit Community Cloud** (free), using `fastembed` for embeddings and a hosted LLM such as Groq. Step-by-step: [docs/DEPLOY.md](docs/DEPLOY.md).

## Project structure
```
car-manual-assistant/
├── app.py                        # Streamlit UI: upload, index, chat, debug views
├── src/
│   ├── pdf_loader.py             # PDF → pages with page labels + sections
│   ├── chunker.py                # pages → overlapping token chunks
│   ├── embeddings.py             # nomic embeddings via Ollama or fastembed
│   ├── vector_store.py           # ChromaDB index + search
│   ├── retriever.py              # top-k retrieval, threshold, evaluation
│   ├── answer.py                 # grounded prompt, citation checking/rendering
│   ├── llm.py                    # OpenAI-compatible client (Ollama/Groq)
│   └── config.py                 # settings from .env / Streamlit secrets
├── scripts/                      # compare_chunk_sizes, query, eval_retrieval
├── eval/questions.example.json   # template for retrieval evaluation
├── tests/                        # 48 pytest tests
├── docs/                         # deploy guide, demo guide, screenshots
└── requirements.txt
```

## Limitations and next steps
- Scanned pages (images) have no text; adding OCR (e.g. Tesseract) would cover them
- Tables and diagrams lose their layout when converted to text
- Possible next steps: hybrid search (keywords + vectors), a reranker, multi-turn follow-up questions

## Built over 7 days
| Day | Work |
|---|---|
| 8 | Repository, folder structure, requirements, Streamlit layout |
| 9 | PDF upload and text extraction with page metadata |
| 10 | Chunking with overlap; compared 400–800-token chunks |
| 11 | Embeddings stored in ChromaDB |
| 12 | Top-k retrieval with a debug view and an evaluation script |
| 13 | LLM answers with checked page and section citations |
| 14 | Chat UI, tests, deployment, docs and demo |

---
*Answers come only from the uploaded manual and can still be wrong. For safety-critical issues, follow the official manual and consult an authorised service centre.*
