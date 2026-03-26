"""Indexer: PDFs → text chunks → embeddings → FAISS vector store."""

from pathlib import Path

import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDINGS_MODEL = "sentence-transformers/all-mpnet-base-v2"


def extract_texts(pdf_dir: str) -> list[dict]:
    """Read all PDFs in pdf_dir. Return list of {text, source, page, title} per non-empty page."""
    pdf_files = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found.")
        return []

    pages = []
    for pdf_path in pdf_files:
        try:
            reader = pypdf.PdfReader(str(pdf_path))
            title = (
                reader.metadata
                and reader.metadata.title
                and reader.metadata.title.strip()
            ) or pdf_path.name
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(
                        {
                            "text": text,
                            "source": pdf_path.name,
                            "page": i + 1,
                            "title": title,
                        }
                    )
        except pypdf.errors.PdfReadError:
            print(f"Skipping unreadable PDF: {pdf_path.name}")
    return pages


def split_chunks(
    pages: list[dict], chunk_size: int = 1000, overlap: int = 200
) -> list[Document]:
    """Split pages into LangChain Documents, preserving source+page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=min(overlap, chunk_size - 1)
    )
    chunks = []
    for page in pages:
        docs = splitter.create_documents(
            [page["text"]],
            metadatas=[
                {
                    "source": page["source"],
                    "title": page.get("title", page["source"]),
                    "page": page["page"],
                }
            ],
        )
        chunks.extend(docs)
    return chunks


def build_vectorstore(chunks: list[Document], save_path: str, embeddings=None) -> FAISS:
    """Embed chunks with sentence-transformers and save FAISS index to disk."""
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(save_path)
    return store


if __name__ == "__main__":
    pages = extract_texts("papers")
    if pages:
        chunks = split_chunks(pages)
        build_vectorstore(chunks, "vectorstore")
