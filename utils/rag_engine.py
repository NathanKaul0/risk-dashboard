"""
rag_engine.py
─────────────
Retrieval-Augmented Generation engine for financial documents.

Architecture:
  1. PDF text extraction → overlapping chunk splits
  2. OpenAI text-embedding-3-small → dense vector per chunk
  3. ChromaDB in-memory vector store (session-scoped, no disk)
  4. Cosine similarity retrieval → top-k chunks
  5. Retrieved context injected into GPT prompt with source citations

Design references:
  - Lewis et al. (2020) "Retrieval-Augmented Generation for
    Knowledge-Intensive NLP Tasks", NeurIPS.
  - Gao et al. (2023) "Retrieval-Augmented Generation for Large
    Language Models: A Survey", arXiv:2312.10997.
"""

import re
import hashlib
import streamlit as st
from typing import Optional
from openai import OpenAI

# ── ChromaDB import with graceful fallback ────────────────────────────────────
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


# ── Constants ────────────────────────────────────────────────────────────────
EMBED_MODEL      = "text-embedding-3-small"
CHUNK_SIZE       = 400       # words per chunk
CHUNK_OVERLAP    = 80        # word overlap between chunks
DEFAULT_TOP_K    = 6         # chunks to retrieve per query
MAX_CONTEXT_CHARS = 6000     # max chars injected into GPT prompt
COLLECTION_NAME  = "risk_dashboard_docs"


# ── Text processing ───────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Normalise whitespace and remove artefacts from PDF extraction."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\.{3,}', ' ', text)          # remove leader dots
    text = re.sub(r'-{2,}', ' ', text)            # remove long dashes
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)   # remove non-ASCII
    return text.strip()


def chunk_text(text: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split text into overlapping word-level chunks.
    Returns list of dicts with 'text' and 'chunk_index'.

    Overlap preserves sentence context across chunk boundaries,
    reducing the risk of splitting mid-sentence on key facts.
    """
    words  = text.split()
    chunks = []
    i      = 0
    idx    = 0
    while i < len(words):
        chunk_words = words[i: i + chunk_size]
        chunks.append({
            "text":        " ".join(chunk_words),
            "chunk_index": idx,
            "word_start":  i,
            "word_end":    min(i + chunk_size, len(words)),
        })
        i   += chunk_size - overlap
        idx += 1
    return chunks


def estimate_page(word_start: int, words_per_page: int = 400) -> int:
    """Rough page estimate based on word offset (assumes ~400 words/page)."""
    return max(1, word_start // words_per_page + 1)


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str, client: OpenAI) -> list[float]:
    """Embed a single string using OpenAI text-embedding-3-small."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text.replace("\n", " "),
    )
    return response.data[0].embedding


def get_embeddings_batch(texts: list[str], client: OpenAI,
                          batch_size: int = 100) -> list[list[float]]:
    """Embed a list of strings in batches to respect API limits."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch    = texts[i: i + batch_size]
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=[t.replace("\n", " ") for t in batch],
        )
        all_embeddings.extend([d.embedding for d in response.data])
    return all_embeddings


# ── Vector store ──────────────────────────────────────────────────────────────

def get_or_create_vectorstore():
    """
    Return (or create) a ChromaDB in-memory client stored in session state.
    In-memory means it resets each session — appropriate for a web dashboard
    where documents are uploaded per session.
    """
    if not CHROMA_AVAILABLE:
        return None

    if "chroma_client" not in st.session_state:
        st.session_state["chroma_client"] = chromadb.Client(
            Settings(anonymized_telemetry=False)
        )
    return st.session_state["chroma_client"]


def get_or_create_collection():
    """Return the ChromaDB collection, creating it if needed."""
    client = get_or_create_vectorstore()
    if client is None:
        return None
    try:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception:
        return None


def doc_is_indexed(filename: str) -> bool:
    """Check whether a document has already been indexed this session."""
    indexed = st.session_state.get("indexed_docs", set())
    return filename in indexed


def mark_doc_indexed(filename: str):
    if "indexed_docs" not in st.session_state:
        st.session_state["indexed_docs"] = set()
    st.session_state["indexed_docs"].add(filename)


# ── Indexing pipeline ─────────────────────────────────────────────────────────

def index_document(filename: str, raw_text: str, openai_client: OpenAI,
                   progress_callback=None) -> int:
    """
    Full indexing pipeline for a single document:
    clean → chunk → embed → upsert into ChromaDB.

    Returns number of chunks indexed.
    """
    collection = get_or_create_collection()
    if collection is None:
        return 0

    text   = clean_text(raw_text)
    chunks = chunk_text(text)

    if not chunks:
        return 0

    chunk_texts = [c["text"] for c in chunks]

    if progress_callback:
        progress_callback(0.1, f"Embedding {len(chunks)} chunks from {filename}…")

    embeddings = get_embeddings_batch(chunk_texts, openai_client)

    if progress_callback:
        progress_callback(0.8, f"Indexing {filename} into vector store…")

    # Build unique IDs: hash(filename + chunk_index)
    ids       = []
    metadatas = []
    for i, chunk in enumerate(chunks):
        uid = hashlib.md5(f"{filename}_{i}".encode()).hexdigest()
        ids.append(uid)
        metadatas.append({
            "source":      filename,
            "chunk_index": chunk["chunk_index"],
            "page_est":    estimate_page(chunk["word_start"]),
            "word_start":  chunk["word_start"],
            "word_end":    chunk["word_end"],
        })

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunk_texts,
        metadatas=metadatas,
    )

    mark_doc_indexed(filename)

    if progress_callback:
        progress_callback(1.0, f"{filename} indexed successfully.")

    return len(chunks)


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, openai_client: OpenAI,
             top_k: int = DEFAULT_TOP_K,
             source_filter: Optional[str] = None) -> list[dict]:
    """
    Retrieve top-k most relevant chunks for a query.

    Returns list of dicts:
      { text, source, page_est, chunk_index, distance }
    """
    collection = get_or_create_collection()
    if collection is None:
        return []

    n_items = collection.count()
    if n_items == 0:
        return []

    top_k = min(top_k, n_items)
    query_embedding = get_embedding(query, openai_client)

    where = {"source": source_filter} if source_filter else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append({
            "text":        results["documents"][0][i],
            "source":      results["metadatas"][0][i]["source"],
            "page_est":    results["metadatas"][0][i]["page_est"],
            "chunk_index": results["metadatas"][0][i]["chunk_index"],
            "distance":    results["distances"][0][i],
        })

    return retrieved


def format_context_for_prompt(chunks: list[dict],
                               max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    Format retrieved chunks into a prompt-ready context block.
    Includes source filename and estimated page for traceability.
    Truncates to max_chars to stay within token limits.
    """
    if not chunks:
        return ""

    lines = ["RETRIEVED DOCUMENT CONTEXT (use to ground your analysis):\n"]
    total = 0
    for i, chunk in enumerate(chunks):
        block = (
            f"[{i+1}] Source: {chunk['source']} | "
            f"Est. Page: {chunk['page_est']} | "
            f"Relevance score: {1 - chunk['distance']:.3f}\n"
            f"{chunk['text']}\n"
        )
        if total + len(block) > max_chars:
            break
        lines.append(block)
        total += len(block)

    return "\n".join(lines)


# ── RAG-enhanced generation ───────────────────────────────────────────────────

def rag_generate(query: str,
                 system_prompt: str,
                 openai_client: OpenAI,
                 top_k: int = DEFAULT_TOP_K,
                 extra_context: str = "",
                 model: str = "gpt-4o",
                 temperature: float = 0.3) -> tuple[str, list[dict]]:
    """
    Full RAG pipeline: retrieve → augment prompt → generate.

    Returns (response_text, retrieved_chunks) so the UI can
    display source citations alongside the answer.
    """
    chunks  = retrieve(query, openai_client, top_k=top_k)
    doc_ctx = format_context_for_prompt(chunks)

    full_system = system_prompt
    if doc_ctx:
        full_system += f"\n\n{doc_ctx}"
    if extra_context:
        full_system += f"\n\nADDITIONAL MARKET CONTEXT:\n{extra_context}"

    # Instruct GPT to cite sources
    full_system += (
        "\n\nWhen your answer draws on the retrieved document context above, "
        "cite the source using [Source: filename, ~p.N] inline. "
        "If the documents do not contain relevant information for part of the answer, "
        "clearly state that and rely on your general knowledge."
    )

    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": full_system},
            {"role": "user",   "content": query},
        ],
        temperature=temperature,
    )

    return response.choices[0].message.content, chunks


def rag_stream(query: str,
               system_prompt: str,
               openai_client: OpenAI,
               top_k: int = DEFAULT_TOP_K,
               extra_context: str = "",
               model: str = "gpt-4o"):
    """
    Streaming version of rag_generate.
    Yields (chunk_text, retrieved_chunks) — retrieved_chunks only on first yield.
    """
    chunks  = retrieve(query, openai_client, top_k=top_k)
    doc_ctx = format_context_for_prompt(chunks)

    full_system = system_prompt
    if doc_ctx:
        full_system += f"\n\n{doc_ctx}"
    if extra_context:
        full_system += f"\n\nADDITIONAL MARKET CONTEXT:\n{extra_context}"

    full_system += (
        "\n\nWhen your answer draws on the retrieved document context above, "
        "cite the source using [Source: filename, ~p.N] inline."
    )

    stream = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": full_system},
            {"role": "user",   "content": query},
        ],
        temperature=0.4,
        stream=True,
    )

    first = True
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            if first:
                yield delta.content, chunks
                first = False
            else:
                yield delta.content, []


# ── Session state helpers ─────────────────────────────────────────────────────

def get_indexed_doc_names() -> list[str]:
    return sorted(st.session_state.get("indexed_docs", set()))


def get_doc_chunk_count() -> int:
    collection = get_or_create_collection()
    if collection is None:
        return 0
    try:
        return collection.count()
    except Exception:
        return 0


def clear_vectorstore():
    """Wipe the collection and reset session state."""
    client = get_or_create_vectorstore()
    if client:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    st.session_state.pop("indexed_docs", None)
    st.session_state.pop("chroma_client", None)