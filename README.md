# 🚗 Car Manual Assistant

Upload your car's owner's manual (PDF) and ask questions about it. Answers come straight from the manual, with the page numbers they came from.

Built with **Python**, **Streamlit**, **pypdf**, **tiktoken**, **Ollama** (`nomic-embed-text`) and **ChromaDB**.

## Progress
- [x] **Day 8 — Project scaffold:** repository, folder structure, requirements and Streamlit layout
- [x] **Day 9 — PDF extraction:** text kept page by page with page number, printed page label and source file
- [x] **Day 10 — Chunking:** 400–800-token chunks with overlap, each remembering its pages; chunk sizes compared
- [x] **Day 11 — Vector database:** chunks embedded locally and stored in ChromaDB; semantic search works
- [ ] LLM answers with page citations

## How it works
```
PDF ──► pages (+ page numbers) ──► overlapping chunks (400–800 tokens, + pages)
    ──► embeddings (nomic-embed-text via Ollama) ──► ChromaDB (saved to disk)
question ──► embedding ──► closest chunks ──► shown with page numbers
```

### Chunking (Day 10)
- Each page is split into sentences, and sentences are packed into chunks up to the chosen token limit. Token counts come from **tiktoken**.
- **Overlap:** each chunk starts with the last ~100 tokens of the previous one, so a procedure that crosses a chunk boundary is still found whole.
- A chunk can cross pages; it records its first and last page and the printed labels, so answers can cite "page 4-12–4-13".
- Very long sentences or tables without punctuation are split by words, so no chunk goes over the limit.

### Embeddings and vector store (Day 11)
- **Model:** `nomic-embed-text` through Ollama, which is free and local. I picked it because chunks are 400–800 tokens, and small models like `all-MiniLM-L6-v2` cut text off after 256 tokens.
- **Why ChromaDB over FAISS:** ChromaDB stores the vector, the chunk text and the page metadata together and saves to disk. FAISS stores only vectors, so the text and pages would need separate bookkeeping.
- Each manual + chunk setting gets its own collection (named from a hash of the PDF), so a manual is only embedded once.
- Similarity is cosine; the app shows `similarity = 1 − cosine distance`.

## Chunk-size experiment
Run on a real manual:
```bash
python -m scripts.compare_chunk_sizes data/manuals/<your_manual>.pdf
```
Results for *(manual name, number of pages)*:

| chunk size | overlap | chunks | avg tokens | min | max | spans 2+ pages |
|-----------:|--------:|-------:|-----------:|----:|----:|---------------:|
| 400 | 50 | | | | | |
| 400 | 100 | | | | | |
| 600 | 100 | | | | | |
| 600 | 150 | | | | | |
| 800 | 100 | | | | | |
| 800 | 200 | | | | | |

**What I found:** *(fill in: which size returned the most useful chunks for questions like "how do I change a tyre?" and why)*

## Project structure
```
car-manual-assistant/
├── app.py                       # Streamlit app: upload, chunk, index, search
├── src/
│   ├── pdf_loader.py            # PDF → pages with metadata
│   ├── chunker.py               # pages → overlapping chunks with page ranges
│   ├── embeddings.py            # Ollama nomic-embed-text client
│   └── vector_store.py          # ChromaDB: build index, search
├── scripts/
│   └── compare_chunk_sizes.py   # chunk-size experiment
├── tests/                       # pytest (uses a fake embedder, no Ollama needed)
├── data/manuals/                # your manuals (git-ignored)
├── data/chroma/                 # the vector database (git-ignored)
└── requirements.txt
```

## Run it
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text        # embedding model, one time
streamlit run app.py
```
Open http://localhost:8501, upload a manual, pick a chunk size, click **Build index**, then search in the **Ask** tab.

## Tests
```bash
pytest -q
```
