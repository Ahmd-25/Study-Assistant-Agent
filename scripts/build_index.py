"""Ingest all PDFs in knowledge_base/ into the persistent Chroma vector store."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from studypilot.rag_pipeline import build_chroma_index


def main() -> None:
    num_docs, num_chunks = build_chroma_index()
    print(f"Indexed {num_docs} PDF documents into {num_chunks} chunks in ChromaDB.")


if __name__ == "__main__":
    main()
