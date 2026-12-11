"""
Car Manual Assistant - Streamlit app.

Run:  streamlit run app.py

Built so far:
  Day 8  - project scaffold and page layout
  Day 9  - PDF upload and text extraction with page metadata
  Day 10 - chunking with overlap (400-800 tokens), keeping page numbers
  Day 11 - embeddings (Ollama nomic-embed-text) stored in ChromaDB, semantic search
Coming next: LLM answers with page citations.
"""
import streamlit as st

from src.chunker import chunk_pages, chunk_stats, tokenizer_name
from src.embeddings import EMBED_MODEL, EmbeddingError
from src.pdf_loader import extract_pages, search_pages, summarize, to_json
from src.vector_store import ManualIndex, collection_name

st.set_page_config(page_title="Car Manual Assistant", page_icon="🚗", layout="wide")


@st.cache_data(show_spinner="Reading the manual...")
def load_manual(file_bytes: bytes, file_name: str):
    # cache_data: the same PDF is only processed once, not on every rerun
    return extract_pages(file_bytes, file_name)


@st.cache_data(show_spinner="Chunking...")
def make_chunks(file_bytes: bytes, file_name: str, chunk_size: int, overlap: int):
    return chunk_pages(load_manual(file_bytes, file_name), chunk_size, overlap)


@st.cache_resource
def get_index():
    # cache_resource: one database connection shared across reruns
    return ManualIndex()


# ---------------- Sidebar: upload, stats, indexing ----------------
pages = chunks = None
col_name = None

with st.sidebar:
    st.header("📘 Your manual")
    uploaded = st.file_uploader("Upload your car's owner's manual", type="pdf")

    if uploaded:
        try:
            pages = load_manual(uploaded.getvalue(), uploaded.name)
        except ValueError as e:
            st.error(str(e))

    if pages:
        stats = summarize(pages)
        st.success(f"Loaded **{uploaded.name}**")
        c1, c2 = st.columns(2)
        c1.metric("Pages", stats["total_pages"])
        c2.metric("With text", stats["pages_with_text"])
        if stats["empty_pages"]:
            shown = ", ".join(map(str, stats["empty_pages"][:10]))
            more = "..." if len(stats["empty_pages"]) > 10 else ""
            st.warning(f"{len(stats['empty_pages'])} page(s) have no text (images or scans): {shown}{more}")
        st.download_button(
            "⬇️ Extracted pages (JSON)",
            data=to_json(pages),
            file_name=uploaded.name.rsplit(".", 1)[0] + "_pages.json",
            mime="application/json",
        )

        st.header("🧩 Chunking")
        chunk_size = st.slider("Chunk size (tokens)", 400, 800, 600, step=100)
        overlap = st.slider("Overlap (tokens)", 0, 200, 100, step=25)
        chunks = make_chunks(uploaded.getvalue(), uploaded.name, chunk_size, overlap)
        st.caption(f"{len(chunks)} chunks · tokenizer: {tokenizer_name()}")

        st.header("🗄️ Vector database")
        index = get_index()
        col_name = collection_name(uploaded.getvalue(), chunk_size, overlap)
        stored = index.count(col_name)
        if stored:
            st.success(f"Indexed: {stored} chunks saved in ChromaDB")
        else:
            st.info(f"Not indexed yet. Embeds {len(chunks)} chunks with **{EMBED_MODEL}**.")
        if st.button("Re-build index" if stored else "Build index", disabled=not chunks):
            bar = st.progress(0.0, text="Embedding chunks...")
            try:
                n = index.build(
                    col_name,
                    chunks,
                    on_progress=lambda done, total: bar.progress(done / total, text=f"Embedded {done}/{total}"),
                )
                bar.empty()
                st.success(f"Stored {n} chunks")
                st.rerun()
            except EmbeddingError as e:
                bar.empty()
                st.error(str(e))

# ---------------- Main area ----------------
st.title("🚗 Car Manual Assistant")
st.caption("Ask questions about your car and get answers straight from its owner's manual, with page numbers.")

if not pages:
    st.info("👈 Upload a PDF manual in the sidebar to get started.")
    st.stop()

ask_tab, chunks_tab, browse_tab = st.tabs(["💬 Ask", "🧩 Chunks", "📄 Browse pages"])

# ----- Ask: semantic search over the vector database -----
with ask_tab:
    st.subheader("Search the manual by meaning")
    if not get_index().count(col_name):
        st.info("👈 Click **Build index** in the sidebar first.")
    else:
        query = st.text_input("Your question", placeholder="e.g. How do I reset the tyre pressure warning light?")
        k = st.slider("Results", 1, 10, 4)
        if query:
            try:
                hits = get_index().search(col_name, query, k)
            except EmbeddingError as e:
                st.error(str(e))
                hits = []
            for rank, h in enumerate(hits, 1):
                with st.container(border=True):
                    st.markdown(f"**#{rank} · Page {h['pages']}** · similarity {h['score']:.2f} · {h['token_count']} tokens")
                    st.text(h["text"])
            st.caption("Next step: send these chunks to an LLM to write the answer, with page citations.")

# ----- Chunks: inspect what chunking produced -----
with chunks_tab:
    s = chunk_stats(chunks)
    if not s["chunks"]:
        st.warning("No chunks: this PDF has no extractable text.")
    else:
        c = st.columns(5)
        c[0].metric("Chunks", s["chunks"])
        c[1].metric("Avg tokens", s["avg_tokens"])
        c[2].metric("Min", s["min_tokens"])
        c[3].metric("Max", s["max_tokens"])
        c[4].metric("Span 2+ pages", f"{s['multi_page_pct']}%")
        i = st.number_input("Chunk", 1, len(chunks), 1) - 1
        ch = chunks[i]
        st.caption(f"{ch.chunk_id} · page {ch.pages_display} (PDF {ch.page_start}–{ch.page_end}) · {ch.token_count} tokens")
        with st.container(height=400, border=True):
            st.text(ch.text)
        if i + 1 < len(chunks) and overlap:
            st.caption("The start of the next chunk repeats the end of this one; that's the overlap.")

# ----- Browse: raw pages -----
with browse_tab:
    query = st.text_input("🔍 Keyword search", placeholder="e.g. tyre pressure, oil change")
    if query:
        matches = search_pages(pages, query)
        st.write(f"**{len(matches)}** page(s) mention “{query}”")
        for p in matches[:20]:
            idx = p.text.lower().find(query.lower())
            snippet = p.text[max(0, idx - 120) : idx + 200].replace("\n", " ")
            with st.expander(f"Page {p.page_label}  (PDF page {p.page_number})"):
                st.text("..." + snippet + "...")
    else:
        page_no = st.number_input("PDF page", min_value=1, max_value=len(pages), value=1, step=1)
        p = pages[page_no - 1]
        st.caption(
            f"Source: {p.source} · PDF page {p.page_number} of {p.total_pages} · "
            f"printed label: {p.page_label} · {p.char_count:,} characters"
        )
        with st.container(height=450, border=True):
            if p.has_text:
                st.text(p.text)
            else:
                st.warning("No text found on this page. It's probably an image, diagram or scan.")
