# Screenshots and demo video

## Pick a manual
Download a real owner's manual PDF from a car maker's website (most are free). A popular Indian car works well for interviews. Put it in `data/manuals/`; it's git-ignored, so it won't be uploaded to GitHub.

Before recording, ask 5–6 questions and keep the ones with the best answers.

## Screenshots (save in `docs/screenshots/`)
Use the Windows **Snipping Tool** (`Win + Shift + S`), Chrome at full width.

| File | What to show |
|---|---|
| `ask.png` | **Ask** tab: a question and a cited answer, with "Sources cited" expanded. This is the main image at the top of the README. |
| `not-found.png` | A question the manual doesn't cover (e.g. "What's the best car insurance?") and the assistant saying it couldn't find it |
| `debug.png` | **Retrieval debug** tab: the scores table plus the prompt expander |
| `chunks.png` | **Chunks** tab with the stats row |
| `upload.png` | Sidebar after upload: pages, chunks, indexed |

After adding them, link the extra ones in the README, e.g. `![Retrieval debug](docs/screenshots/debug.png)`.

## Demo video (about 2 minutes)
**Recording:** Windows **Xbox Game Bar** (`Win + Alt + R` starts/stops recording the active window), or OBS Studio. Upload to YouTube as *Unlisted* or to Google Drive, and put the link in the README.

**Script:**
1. **(0:00–0:15) Problem:** "Car manuals are 500 pages long. This app lets you ask questions and get answers straight from your manual, with page numbers."
2. **(0:15–0:35) Upload and index:** upload the PDF, point at the page, chunk and indexed counts, click Build index (cut the waiting in editing).
3. **(0:35–1:05) Ask:** click an example question, then type your own (e.g. a warning light). Point at the citation and expand **Sources cited** to show the exact manual text.
4. **(1:05–1:20) Honesty:** ask something not in the manual and show that it says so instead of making something up.
5. **(1:20–1:45) Under the hood:** open **Retrieval debug**, show the similarity scores, the threshold and the prompt with the [S1] sources.
6. **(1:45–2:00) Wrap-up:** "Built with pypdf, tiktoken, nomic embeddings, ChromaDB and Llama; 48 tests; deployed on Streamlit Cloud."

## Interview talking points
- Why chunk overlap, and how you picked the chunk size (show your comparison numbers)
- Why the model cites `[S1]` instead of page numbers (small models copy numbers wrongly)
- How hallucinations are reduced: similarity threshold, strict prompt, citation checking
- What you'd do next: OCR for scanned pages, hybrid search, a reranker
