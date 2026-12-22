"""Full RAG Pipeline: PDF loading, cleaning, chunking (800/100), ChromaDB, top-4 retrieval."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

from pypdf import PdfReader

from studypilot.config import (
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    KNOWLEDGE_BASE_DIR,
    RETRIEVAL_TOP_K,
)
from studypilot.schemas import CourseChunk, CourseSearchResult


def clean_text(raw_text: str) -> str:
    """Normalize whitespace, remove hyphenated line breaks, and strip control artifacts."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def load_pdf_documents(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> List[Dict[str, object]]:
    """Load and clean all PDF files from the knowledge base directory."""
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    pdf_files = sorted(kb_dir.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF documents found in {kb_dir}")

    pages: List[Dict[str, object]] = []
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            cleaned = clean_text(extracted)
            if cleaned:
                pages.append(
                    {
                        "source": pdf_path.name,
                        "page": page_idx,
                        "text": cleaned,
                    }
                )
    return pages


def split_text_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks of ~800 characters with 100-character overlap."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer splitting on sentence or word boundaries when possible
            split_at = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if split_at > start + int(chunk_size * 0.5):
                end = split_at + 1
            else:
                space_at = text.rfind(" ", start, end)
                if space_at > start + int(chunk_size * 0.5):
                    end = space_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def build_chunk_records(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> List[Dict[str, object]]:
    """Load all PDFs, clean them, and return chunk records with source & page metadata."""
    pages = load_pdf_documents(kb_dir)
    records: List[Dict[str, object]] = []
    for page in pages:
        for idx, chunk in enumerate(split_text_chunks(str(page["text"]))):
            records.append(
                {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": idx,
                    "content": chunk,
                }
            )
    return records


def _get_embeddings():
    """Return configured LangChain embedding model."""
    if EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_chroma_index(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    persist_dir: Path = CHROMA_PERSIST_DIR,
) -> Tuple[int, int]:
    """Ingest all PDFs into a persistent Chroma vector database.

    Returns (num_documents, num_chunks).
    """
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    pdf_count = len(list(kb_dir.glob("*.pdf")))
    records = build_chunk_records(kb_dir)
    docs = [
        Document(
            page_content=str(r["content"]),
            metadata={
                "source": str(r["source"]),
                "page": int(r["page"]),
                "chunk_index": int(r["chunk_index"]),
            },
        )
        for r in records
    ]
    embeddings = _get_embeddings()
    persist_dir.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name="studypilot_courses",
    )
    return pdf_count, len(docs)


def _keyword_fallback_search(
    query: str,
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    k: int = RETRIEVAL_TOP_K,
) -> CourseSearchResult:
    """Lightweight local keyword-overlap fallback when Chroma index is unavailable."""
    tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9_]+", query) if len(w) >= 3}
    if not tokens:
        return CourseSearchResult(
            query=query,
            found=False,
            results=[],
            message="Query was too short or empty. Please provide specific course keywords.",
        )

    scored: List[Tuple[int, Dict[str, object]]] = []
    for rec in build_chunk_records(kb_dir):
        haystack = f"{rec['source']} {rec['content']}".lower()
        score = sum(1 for tok in tokens if tok in haystack)
        if score > 0:
            scored.append((score, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_hits = scored[:k]
    if not top_hits:
        return CourseSearchResult(
            query=query,
            found=False,
            results=[],
            message="No matching course material found in the local knowledge base.",
        )
    chunks = [
        CourseChunk(
            source=str(rec["source"]),
            page=int(rec["page"]),
            content=str(rec["content"]),
        )
        for _, rec in top_hits
    ]
    return CourseSearchResult(
        query=query,
        found=True,
        results=chunks,
        message=f"Retrieved {len(chunks)} relevant course excerpts.",
    )


def retrieve_course_material(
    query: str,
    k: int = RETRIEVAL_TOP_K,
    persist_dir: Path = CHROMA_PERSIST_DIR,
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
) -> CourseSearchResult:
    """Retrieve top-k chunks from ChromaDB (with safe fallback if index not built yet)."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return CourseSearchResult(
            query="",
            found=False,
            results=[],
            message="Error: Search query cannot be empty.",
        )

    try:
        if persist_dir.exists() and any(persist_dir.iterdir()):
            from langchain_chroma import Chroma

            vectorstore = Chroma(
                persist_directory=str(persist_dir),
                embedding_function=_get_embeddings(),
                collection_name="studypilot_courses",
            )
            docs = vectorstore.similarity_search(cleaned_query, k=k)
            if not docs:
                return CourseSearchResult(
                    query=cleaned_query,
                    found=False,
                    results=[],
                    message="No relevant passages found in ChromaDB.",
                )
            chunks = [
                CourseChunk(
                    source=str(d.metadata.get("source", "unknown.pdf")),
                    page=int(d.metadata.get("page", 1)),
                    content=d.page_content,
                )
                for d in docs
            ]
            return CourseSearchResult(
                query=cleaned_query,
                found=True,
                results=chunks,
                message=f"Retrieved top {len(chunks)} chunks from ChromaDB.",
            )
    except Exception:
        # Graceful degradation to local keyword search if Chroma/embeddings fail
        pass

    return _keyword_fallback_search(cleaned_query, kb_dir=kb_dir, k=k)
