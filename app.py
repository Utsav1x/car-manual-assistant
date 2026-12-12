"""
Car Manual Assistant - ask questions about your car, answered from its owner's manual with page citations.

Run:  streamlit run app.py

  Day 8  - project scaffold and page layout
  Day 9  - PDF upload and text extraction with page metadata (+ sections)
  Day 10 - chunking with overlap (400-800 tokens), keeping pages and sections
  Day 11 - embeddings (nomic) stored in ChromaDB
  Day 12 - top-k retrieval with a debug view
  Day 13 - LLM answers that must cite page and section
  Day 14 - polished chat UI, deploy-ready settings
"""
import streamlit as st

from src.config import load_settings

load_settings()  # must run before the modules below read their settings

from src.answer import build_messages, check_answer, no_context_answer  # noqa: E402
from src.chunker import chunk_pages, chunk_stats, tokenizer_name  # noqa: E402
from src.embeddings import EmbeddingError, model_name  # noqa: E402
from src.llm import LLMError, settings as llm_settings, stream_chat  # noqa: E402
from src.pdf_loader import extract_pages, search_pages, summarize, to_json  # noqa: E402
from src.retriever import retrieve  # noqa: E402
from src.vector_store import ManualIndex, collection_name  # noqa: E402

st.set_page_config(page_title="Car Manual Assistant", page_icon="🚗", layout="wide")

EXAMPLE_QUESTIONS = [
    "What should my tyre pressure be?",
    "How do I change a flat tyre?",
    "What does the engine warning light mean?",
    "How do I jump start the car?",
]


# ---------------- Cached helpers ----------------
@st.cache_data(show_spinner="Reading the manual...")
def load_manual(file_bytes: bytes, file_name: str):
    return extract_pages(file_bytes, file_name)


@st.cache_data(show_spinner="Chunking...")
def make_chunks(file_bytes: bytes, file_name: str, chunk_size: int, overlap: int):
    return chunk_pages(load_manual(file_bytes, file_name), chunk_size, overlap)


@st.cache_resource
def get_index():
    return ManualIndex()


# ---------------- Sidebar ----------------
pages = chunks = col_name = None
indexed = 0

with st.sidebar:
    st.header("📘 Your manual")
    uploaded = st.file_uploader("Upload your car's owner's manual (PDF)", type="pdf")
    if uploaded:
        try:
            pages = load_manual(uploaded.getvalue(), uploaded.name)
        except ValueError as e:
            st.error(str(e))

    with st.expander("⚙️ Settings"):
        chunk_size = st.slider("Chunk size (tokens)", 400, 800, 600, step=100)
        overlap = st.slider("Chunk overlap (tokens)", 0, 200, 100, step=25)
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)
        min_score = st.slider(
            "Minimum similarity", 0.0, 1.0, 0.35, step=0.05,
            help="Chunks scoring below this are ignored. If nothing passes, the assistant says it "
                 "couldn't find the answer instead of guessing.",
        )
        llm_model = st.text_input("LLM model", llm_settings()["model"])

    if pages:
        stats = summarize(pages)
        chunks = make_chunks(uploaded.getvalue(), uploaded.name, chunk_size, overlap)
        index = get_index()
        col_name = collection_name(uploaded.getvalue(), chunk_size, overlap)
        indexed = index.count(col_name)

        c1, c2, c3 = st.columns(3)
        c1.metric("Pages", stats["total_pages"])
        c2.metric("Chunks", len(chunks))
        c3.metric("Indexed", indexed)
        if stats["empty_pages"]:
            st.caption(f"⚠️ {len(stats['empty_pages'])} page(s) without text (images or scans)")

        if not indexed:
            st.info("Next: build the search index for this manual (one time).")
        if st.button("🔨 Build index" if not indexed else "Rebuild index", type="primary" if not indexed else "secondary",
                     disabled=not chunks, width="stretch"):
            bar = st.progress(0.0, text="Embedding chunks...")
            try:
                index.build(col_name, chunks,
                            on_progress=lambda d, t: bar.progress(d / t, text=f"Embedding chunks {d}/{t}"))
                st.rerun()
            except EmbeddingError as e:
                bar.empty()
                st.error(str(e))

        st.download_button("⬇️ Extracted pages (JSON)", to_json(pages),
                           file_name=uploaded.name.rsplit(".", 1)[0] + "_pages.json",
                           mime="application/json", width="stretch")

    st.divider()
    st.caption(f"Embeddings: `{model_name()}`  \nLLM: `{llm_model}`")


# ---------------- Header ----------------
st.title("🚗 Car Manual Assistant")
st.caption("Ask questions about your car. Answers come only from its owner's manual, with page and section citations.")

if not pages:
    st.info("👈 Upload your car's owner's manual (PDF) in the sidebar to start. Most car makers publish them free on their websites.")
    cols = st.columns(4)
    for col, (icon, title, text) in zip(cols, [
        ("📄", "Extract", "Text is read page by page, keeping page numbers and sections."),
        ("🧩", "Chunk", "Pages are split into overlapping 400-800 token chunks."),
        ("🔎", "Retrieve", "Your question finds the most similar chunks by meaning."),
        ("💬", "Answer", "An LLM answers from those chunks only, citing pages."),
    ]):
        with col.container(border=True):
            st.markdown(f"### {icon} {title}")
            st.caption(text)
    st.stop()

ask_tab, debug_tab, chunks_tab, pages_tab = st.tabs(["💬 Ask", "🔎 Retrieval debug", "🧩 Chunks", "📄 Pages"])


def show_sources(hits, title):
    with st.expander(title):
        for h in hits:
            st.markdown(f"**p. {h.pages}** · {h.section or 'section unknown'} · similarity {h.score:.2f}")
            st.text(h.text[:1500] + ("..." if len(h.text) > 1500 else ""))
            st.divider()


# ---------------- Ask (Day 13) ----------------
with ask_tab:
    if not indexed:
        st.info("👈 Click **Build index** in the sidebar first. It takes a few minutes for a big manual, and only once.")
    else:
        chats = st.session_state.setdefault("chats", {})
        history = chats.setdefault(col_name, [])

        if not history:
            st.markdown("**Try asking:**")
            cols = st.columns(len(EXAMPLE_QUESTIONS))
            for col, q in zip(cols, EXAMPLE_QUESTIONS):
                if col.button(q, width="stretch"):
                    st.session_state.pending_question = q

        for msg in history:
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🚗"):
                st.markdown(msg["content"])
                if msg.get("status") == "no_citations":
                    st.warning("⚠️ This answer has no citations, so it may not come from the manual. Check the sources.")
                if msg.get("sources"):
                    show_sources(msg["sources"], f"📑 Sources cited ({len(msg['sources'])})")
                elif msg.get("retrieved"):
                    show_sources(msg["retrieved"], f"🔎 Passages retrieved ({len(msg['retrieved'])})")

        question = st.chat_input("Ask about your car, e.g. How do I reset the tyre pressure light?")
        question = question or st.session_state.pop("pending_question", None)

        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user", avatar="🧑"):
                st.markdown(question)

            with st.chat_message("assistant", avatar="🚗"):
                try:
                    with st.spinner("Searching the manual..."):
                        result = retrieve(get_index(), col_name, question, top_k, min_score)
                    if not result.hits:
                        answer = no_context_answer(result)
                        st.markdown(answer.rendered)
                    else:
                        box, raw = st.empty(), ""
                        for piece in stream_chat(build_messages(question, result.hits), model=llm_model):
                            raw += piece
                            box.markdown(raw + "▌")
                        answer = check_answer(raw, result.hits)
                        box.markdown(answer.rendered)
                        if answer.status == "no_citations":
                            st.warning("⚠️ This answer has no citations, so it may not come from the manual. Check the sources.")
                        if answer.invalid_citations:
                            st.caption(f"Removed citations to excerpts that don't exist: {answer.invalid_citations}")
                        if answer.sources:
                            show_sources(answer.sources, f"📑 Sources cited ({len(answer.sources)})")
                        else:
                            show_sources(result.hits, f"🔎 Passages retrieved ({len(result.hits)})")
                    history.append({
                        "role": "assistant", "content": answer.rendered, "status": answer.status,
                        "sources": answer.sources, "retrieved": result.hits,
                    })
                except (EmbeddingError, LLMError) as e:
                    st.error(str(e))
                    history.pop()  # forget the question that got no answer

        if history and st.button("🗑️ Clear chat"):
            chats[col_name] = []
            st.rerun()

# ---------------- Retrieval debug (Day 12) ----------------
with debug_tab:
    st.markdown("See exactly which chunks the retriever returns for a question, and the prompt the LLM would get.")
    if not indexed:
        st.info("👈 Build the index first.")
    else:
        dq = st.text_input("Test question", placeholder="e.g. tyre pressure for a fully loaded car")
        c1, c2 = st.columns(2)
        dk = c1.slider("top-k", 1, 20, top_k, key="debug_k")
        dmin = c2.slider("minimum similarity", 0.0, 1.0, min_score, step=0.05, key="debug_min")
        res = None
        if dq:
            try:
                res = retrieve(get_index(), col_name, dq, dk, dmin)
            except EmbeddingError as e:
                st.error(str(e))
        if res:
            m = st.columns(4)
            m[0].metric("Kept", len(res.hits))
            m[1].metric("Below threshold", len(res.dropped))
            m[2].metric("Best similarity", f"{res.best_score:.2f}")
            m[3].metric("Search time", f"{res.latency_ms:.0f} ms")
            st.dataframe(
                res.as_rows(), width="stretch", hide_index=True,
                column_config={"score": st.column_config.ProgressColumn("similarity", min_value=0, max_value=1, format="%.3f")},
            )
            for h in res.hits + res.dropped:
                kept = "✅" if h in res.hits else "❌ below threshold"
                with st.expander(f"#{h.rank} · {h.score:.3f} · p. {h.pages} · {h.section or '-'} {kept}"):
                    st.caption(f"{h.chunk_id} · {h.token_count} tokens · distance {h.distance}")
                    st.text(h.text)
            with st.expander("🧾 Prompt sent to the LLM"):
                if res.hits:
                    for msg in build_messages(dq, res.hits):
                        st.markdown(f"**{msg['role']}**")
                        st.code(msg["content"], language=None, wrap_lines=True)
                else:
                    st.write("No chunk passed the threshold, so the LLM would not be called.")

# ---------------- Chunks (Day 10) ----------------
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
        st.caption(f"Tokenizer: {tokenizer_name()}")
        i = st.number_input("Chunk", 1, len(chunks), 1) - 1
        ch = chunks[i]
        st.caption(f"{ch.chunk_id} · page {ch.pages_display} · section: {ch.section_display or '-'} · {ch.token_count} tokens")
        with st.container(height=400, border=True):
            st.text(ch.text)

# ---------------- Pages (Day 9) ----------------
with pages_tab:
    query = st.text_input("🔍 Keyword search", placeholder="e.g. tyre pressure, oil change")
    if query:
        matches = search_pages(pages, query)
        st.write(f"**{len(matches)}** page(s) mention “{query}”")
        for p in matches[:20]:
            idx = p.text.lower().find(query.lower())
            snippet = p.text[max(0, idx - 120): idx + 200].replace("\n", " ")
            with st.expander(f"Page {p.page_label} (PDF page {p.page_number}) · {p.section or '-'}"):
                st.text("..." + snippet + "...")
    else:
        page_no = st.number_input("PDF page", min_value=1, max_value=len(pages), value=1, step=1)
        p = pages[page_no - 1]
        st.caption(f"PDF page {p.page_number} of {p.total_pages} · printed label {p.page_label} · "
                   f"section: {p.section or '-'} · {p.char_count:,} characters")
        with st.container(height=450, border=True):
            if p.has_text:
                st.text(p.text)
            else:
                st.warning("No text on this page (image, diagram or scan).")

st.divider()
st.caption("Answers come only from the manual you uploaded and can still be wrong. For safety-critical issues "
           "(brakes, airbags, warning lights) follow the official manual and consult an authorised service centre.")
