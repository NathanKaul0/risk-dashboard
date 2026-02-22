"""
sections/research.py
─────────────────────
RAG-powered document research tab.

Features:
  - Document library management (upload, index, clear)
  - Direct Q&A against indexed documents with source citations
  - Persistent chat history with RAG context on every message
  - Cross-document synthesis queries
  - Integration with market data context for grounded analysis
"""

import streamlit as st
import pandas as pd
from openai import OpenAI

from utils.pdf_parser import extract_text
from utils.rag_engine import (
    CHROMA_AVAILABLE, index_document, retrieve,
    format_context_for_prompt, rag_generate, rag_stream,
    get_indexed_doc_names, get_doc_chunk_count,
    clear_vectorstore, doc_is_indexed,
)

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#08090a",
    plot_bgcolor="#0c0e10",
    font=dict(family="IBM Plex Mono, monospace", size=11, color="#8b96a2"),
    title_font=dict(family="IBM Plex Mono, monospace", size=12, color="#c8d0d8"),
    margin=dict(l=0, r=0, t=44, b=0),
)

SYSTEM_PROMPT = """You are a senior financial analyst at an institutional asset manager.
You have access to uploaded research documents, regulatory filings, earnings transcripts,
and macroeconomic reports. Answer questions by grounding your response in the retrieved
document context provided, citing specific sources inline as [Source: filename, ~p.N].

When documents don't cover a topic, clearly say so and supplement with your general
financial knowledge. Always be precise, cite figures and dates when available,
and flag any material risks or inconsistencies you find in the documents."""

SUGGESTED_QUERIES = [
    "What are the key risk factors disclosed in these documents?",
    "Summarise the macroeconomic outlook described across these reports.",
    "What does management say about interest rate sensitivity?",
    "Identify any liquidity risk disclosures or going concern warnings.",
    "What are the main revenue drivers and how exposed are they to market conditions?",
    "Summarise credit risk exposure and any covenant or default risk mentioned.",
    "What forward guidance or outlook statements are included?",
    "Are there any material litigation or regulatory risks disclosed?",
]


def _info_card(text: str, color: str = "#4a90d9"):
    st.markdown(
        f"<div style='background:#0e1114; border-left:3px solid {color}; "
        f"border:1px solid #1e2227; border-left:3px solid {color}; "
        f"border-radius:3px; padding:12px 16px; margin:8px 0; "
        f"font-size:0.8rem; color:#8b96a2; line-height:1.55;'>{text}</div>",
        unsafe_allow_html=True
    )


def _render_citations(chunks: list[dict]):
    """Render a compact source citation block."""
    if not chunks:
        return
    st.markdown(
        "<div style='margin-top:16px; padding-top:12px; border-top:1px solid #1e2227;'>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.62rem; "
        "color:#4a5260; text-transform:uppercase; letter-spacing:0.8px; "
        "margin-bottom:8px;'>Retrieved Sources</div>",
        unsafe_allow_html=True
    )
    seen = set()
    for chunk in chunks:
        key = f"{chunk['source']}_{chunk['page_est']}"
        if key in seen:
            continue
        seen.add(key)
        score = 1 - chunk["distance"]
        bar_width = int(score * 100)
        bar_color = "#34d399" if score > 0.7 else "#fbbf24" if score > 0.5 else "#f87171"
        st.markdown(
            f"<div style='margin-bottom:6px; padding:8px 12px; background:#0a0c0f; "
            f"border:1px solid #1e2227; border-radius:2px;'>"
            f"<span style='font-family:IBM Plex Mono,monospace; font-size:0.72rem; "
            f"color:#c8d0d8;'>{chunk['source']}</span>"
            f"<span style='color:#4a5260; font-size:0.68rem;'> &nbsp;~p.{chunk['page_est']}"
            f" &nbsp;|&nbsp; chunk {chunk['chunk_index']}</span><br>"
            f"<div style='margin-top:4px; height:3px; background:#1e2227; border-radius:2px;'>"
            f"<div style='width:{bar_width}%; height:3px; background:{bar_color}; "
            f"border-radius:2px;'></div></div>"
            f"<span style='font-size:0.62rem; color:#4a5260;'>Relevance: {score:.3f}</span>"
            f"</div>",
            unsafe_allow_html=True
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render(holdings: pd.DataFrame | None):
    st.markdown("## Document Research — RAG")
    st.markdown(
        "<div style='font-size:0.8rem; color:#5a6370; margin-bottom:20px; line-height:1.6;'>"
        "Upload financial documents — 10-Ks, earnings transcripts, Fed minutes, "
        "prospectuses, research reports — and query them directly. "
        "Responses are grounded in the documents with inline source citations."
        "</div>",
        unsafe_allow_html=True
    )

    # ── ChromaDB availability check ───────────────────────────────────────
    if not CHROMA_AVAILABLE:
        st.error(
            "ChromaDB is not installed. Run:  \n"
            "```\n.venv\\Scripts\\pip.exe install chromadb\n```\n"
            "then restart the app."
        )
        return

    # ── OpenAI client ─────────────────────────────────────────────────────
    try:
        client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
    except Exception as e:
        st.error(f"OpenAI client error: {e}")
        return

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1 — DOCUMENT LIBRARY
    # ════════════════════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a90d9; text-transform:uppercase; letter-spacing:0.9px; "
        "margin:0 0 12px 0;'>Document Library</div>",
        unsafe_allow_html=True
    )

    col_up, col_status = st.columns([2, 1])

    with col_up:
        new_docs = st.file_uploader(
            "Upload documents",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="rag_doc_uploader",
            help="PDF only. 10-Ks, prospectuses, transcripts, research reports, Fed minutes."
        )

    with col_status:
        n_docs   = len(get_indexed_doc_names())
        n_chunks = get_doc_chunk_count()
        st.markdown(
            f"<div style='background:#0e1114; border:1px solid #1e2227; border-radius:3px; "
            f"padding:12px 16px; font-family:IBM Plex Mono,monospace;'>"
            f"<div style='font-size:0.6rem; color:#4a5260; text-transform:uppercase; "
            f"letter-spacing:0.8px;'>Index Status</div>"
            f"<div style='font-size:1.1rem; color:#e8ecf0; margin-top:4px;'>"
            f"{n_docs} docs &nbsp;/&nbsp; {n_chunks} chunks</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    # ── Index new documents ───────────────────────────────────────────────
    if new_docs:
        to_index = [d for d in new_docs if not doc_is_indexed(d.name)]
        if to_index:
            prog = st.progress(0, text="Preparing documents…")
            for i, doc in enumerate(to_index):
                try:
                    raw_text = extract_text(doc)
                    if not raw_text.strip():
                        st.warning(f"{doc.name}: no extractable text found.")
                        continue

                    def _cb(pct, msg, _doc=doc):
                        prog.progress(
                            (i + pct) / len(to_index),
                            text=msg
                        )

                    n_indexed = index_document(
                        filename=doc.name,
                        raw_text=raw_text,
                        openai_client=client,
                        progress_callback=_cb,
                    )
                    st.success(f"{doc.name} — {n_indexed} chunks indexed.")
                except Exception as e:
                    st.error(f"Failed to index {doc.name}: {e}")
            prog.empty()
        else:
            st.info("All uploaded documents are already indexed.")

    # ── Indexed document list ─────────────────────────────────────────────
    indexed = get_indexed_doc_names()
    if indexed:
        with st.expander(f"Indexed Documents ({len(indexed)})"):
            for doc_name in indexed:
                st.markdown(
                    f"<div style='font-family:IBM Plex Mono,monospace; font-size:0.75rem; "
                    f"color:#8b96a2; padding:4px 0; border-bottom:1px solid #1e2227;'>"
                    f"&nbsp; {doc_name}</div>",
                    unsafe_allow_html=True
                )
            if st.button("Clear All Documents", key="clear_docs_btn"):
                clear_vectorstore()
                st.rerun()
    else:
        _info_card(
            "No documents indexed yet. Upload PDFs above to begin. "
            "Suggested documents: company 10-K or 10-Q, earnings call transcript, "
            "Federal Reserve meeting minutes, research analyst report, fund prospectus.",
            color="#2a3a4a"
        )

    if not indexed:
        return

    st.divider()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2 — DOCUMENT Q&A CHAT
    # ════════════════════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a90d9; text-transform:uppercase; letter-spacing:0.9px; "
        "margin:0 0 12px 0;'>Document Q&A</div>",
        unsafe_allow_html=True
    )

    # Optional: filter to a specific document
    filter_options = ["All documents"] + indexed
    source_filter_label = st.selectbox(
        "Search scope",
        filter_options,
        key="rag_source_filter",
        label_visibility="collapsed"
    )
    source_filter = None if source_filter_label == "All documents" else source_filter_label

    # Suggested queries
    with st.expander("Suggested Queries"):
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED_QUERIES):
            if cols[i % 2].button(q, key=f"sug_{i}"):
                st.session_state["rag_prefill"] = q

    # ── Chat interface ────────────────────────────────────────────────────
    hist_key = "rag_chat_history"
    if hist_key not in st.session_state:
        st.session_state[hist_key] = []

    # Render history
    for msg in st.session_state[hist_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("chunks"):
                _render_citations(msg["chunks"])

    # Handle pre-filled query from suggested queries
    prefill = st.session_state.pop("rag_prefill", None)

    user_input = st.chat_input(
        "Ask a question about your documents…",
        key="rag_chat_input"
    )
    query = prefill or user_input

    if query:
        st.session_state[hist_key].append({"role": "user", "content": query, "chunks": []})
        with st.chat_message("user"):
            st.markdown(query)

        # Build extra context from market data if holdings are available
        extra_ctx = ""
        if holdings is not None:
            extra_ctx = f"Portfolio holdings: {holdings[['ticker','weight']].to_string()}"

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            retrieved_chunks = []

            try:
                for text_chunk, chunks in rag_stream(
                    query=query,
                    system_prompt=SYSTEM_PROMPT,
                    openai_client=client,
                    top_k=6,
                    extra_context=extra_ctx,
                ):
                    full_response += text_chunk
                    response_placeholder.markdown(full_response + "▌")
                    if chunks:
                        retrieved_chunks = chunks

                response_placeholder.markdown(full_response)
                if retrieved_chunks:
                    _render_citations(retrieved_chunks)

            except Exception as e:
                full_response = f"Error generating response: {e}"
                response_placeholder.markdown(full_response)

        st.session_state[hist_key].append({
            "role":    "assistant",
            "content": full_response,
            "chunks":  retrieved_chunks,
        })

    # ── Chat controls ─────────────────────────────────────────────────────
    if st.session_state[hist_key]:
        col_cl, col_ex = st.columns([1, 3])
        with col_cl:
            if st.button("Clear Chat", key="rag_clear_chat"):
                st.session_state[hist_key] = []
                st.rerun()

    st.divider()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3 — DOCUMENT SYNTHESIS REPORT
    # ════════════════════════════════════════════════════════════════════════
    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace; font-size:0.65rem; "
        "color:#4a90d9; text-transform:uppercase; letter-spacing:0.9px; "
        "margin:0 0 12px 0;'>Cross-Document Synthesis</div>",
        unsafe_allow_html=True
    )

    _info_card(
        "Generate a structured risk report synthesising all indexed documents. "
        "GPT will retrieve the most relevant passages across all files and produce "
        "a consolidated analysis with inline source citations.",
        color="#4a90d9"
    )

    report_type = st.selectbox(
        "Report type",
        [
            "Comprehensive Risk Assessment",
            "Key Risk Factors Summary",
            "Macroeconomic Outlook Synthesis",
            "Credit & Liquidity Risk Review",
            "Management Guidance & Forward Outlook",
            "Regulatory & Compliance Risk Scan",
        ],
        key="rag_report_type",
        label_visibility="collapsed",
    )

    SYNTHESIS_PROMPTS = {
        "Comprehensive Risk Assessment": (
            "Generate a comprehensive risk assessment synthesising all indexed documents. "
            "Structure as: (1) RISK SUMMARY with severity ratings, "
            "(2) Market & Macro Risks, (3) Credit & Liquidity Risks, "
            "(4) Operational & Regulatory Risks, (5) Key Disclosures & Red Flags, "
            "(6) Recommendations. Cite all sources inline."
        ),
        "Key Risk Factors Summary": (
            "Extract and summarise all material risk factors disclosed across the indexed documents. "
            "Group by category (market, credit, liquidity, operational, regulatory). "
            "For each risk, note which document disclosed it and any quantitative figures provided."
        ),
        "Macroeconomic Outlook Synthesis": (
            "Synthesise the macroeconomic outlook described across all indexed documents. "
            "Cover: interest rate views, inflation expectations, growth outlook, "
            "central bank policy expectations, and key macro risks. Cite all sources."
        ),
        "Credit & Liquidity Risk Review": (
            "Review and summarise all credit risk and liquidity risk disclosures across the documents. "
            "Include: debt levels, covenant terms, maturity profile, credit ratings, "
            "liquidity ratios, going concern language, and any stress test results mentioned."
        ),
        "Management Guidance & Forward Outlook": (
            "Extract all forward-looking statements, guidance, and outlook commentary "
            "from the indexed documents. Include revenue/earnings guidance, "
            "capital allocation plans, risk factor changes, and any cautionary language."
        ),
        "Regulatory & Compliance Risk Scan": (
            "Identify all regulatory, legal, and compliance risks disclosed across the documents. "
            "Include pending litigation, regulatory investigations, capital adequacy disclosures, "
            "Basel/Solvency framework references, and any material compliance issues."
        ),
    }

    if st.button("Generate Synthesis Report", key="rag_synthesis_btn"):
        prompt = SYNTHESIS_PROMPTS[report_type]
        with st.spinner("Retrieving relevant passages and generating report…"):
            try:
                report, chunks = rag_generate(
                    query=prompt,
                    system_prompt=SYSTEM_PROMPT,
                    openai_client=client,
                    top_k=10,
                    extra_context=(
                        f"Portfolio: {holdings[['ticker','weight']].to_string()}"
                        if holdings is not None else ""
                    ),
                )
                st.session_state["rag_synthesis_report"] = report
                st.session_state["rag_synthesis_chunks"] = chunks
            except Exception as e:
                st.error(f"Synthesis failed: {e}")

    if "rag_synthesis_report" in st.session_state:
        st.markdown(
            "<div style='background:#0e1114; border:1px solid #1e2227; border-radius:3px; "
            "padding:20px 24px; margin-top:12px; font-size:0.84rem; line-height:1.75;'>",
            unsafe_allow_html=True
        )
        st.markdown(st.session_state["rag_synthesis_report"])
        st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.get("rag_synthesis_chunks"):
            _render_citations(st.session_state["rag_synthesis_chunks"])

        from utils.report_exporter import render_download_button
        render_download_button(
            "Document Synthesis Report",
            st.session_state["rag_synthesis_report"],
            key="rag_export"
        )