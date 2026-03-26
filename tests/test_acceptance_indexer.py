"""Acceptance tests for the indexer pipeline.

Verify end-to-end: PDFs → chunks → FAISS vectorstore with correct metadata.
"""

import pypdf
import pytest
from langchain_huggingface import HuggingFaceEmbeddings

from indexer import build_vectorstore, extract_texts, split_chunks
from tests.helpers import make_pdf_page


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory):
    """Build a vectorstore once for all slow tests in this module."""
    tmp = tmp_path_factory.mktemp("indexer_acceptance")
    pdf_dir = tmp / "papers"
    pdf_dir.mkdir()

    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Page one about neural networks."))
    writer.add_page(make_pdf_page("Page two about gradient descent."))

    with open(pdf_dir / "test_paper.pdf", "wb") as f:
        writer.write(f)

    save_path = str(tmp / "vectorstore")
    pages = extract_texts(str(pdf_dir))
    chunks = split_chunks(pages)
    store = build_vectorstore(chunks, save_path)
    return store, tmp / "vectorstore"


@pytest.mark.slow
def test_indexer_processes_pdfs_creates_faiss_index(indexed_store):
    """Full pipeline produces index.faiss on disk."""
    _, store_path = indexed_store
    assert (store_path / "index.faiss").exists()


@pytest.mark.slow
def test_indexer_processes_pdfs_creates_pkl_file(indexed_store):
    """Full pipeline produces index.pkl on disk."""
    _, store_path = indexed_store
    assert (store_path / "index.pkl").exists()


@pytest.mark.slow
def test_indexer_vectorstore_similarity_search_returns_results(indexed_store):
    """Indexed content is retrievable via similarity search."""
    store, _ = indexed_store
    results = store.similarity_search("neural networks", k=2)
    assert len(results) >= 1
    assert any(r.page_content.strip() for r in results)


@pytest.mark.slow
def test_indexer_vectorstore_results_contain_source_and_page_metadata(indexed_store):
    """Search results carry source filename and 1-indexed page number."""
    store, _ = indexed_store
    results = store.similarity_search("neural networks", k=1)
    doc = results[0]
    assert doc.metadata["source"] == "test_paper.pdf"
    assert isinstance(doc.metadata["page"], int)
    assert doc.metadata["page"] >= 1


def test_indexer_empty_directory_exits_gracefully(tmp_path, capsys):
    """Empty papers directory prints message, no crash."""
    empty_dir = tmp_path / "empty_papers"
    empty_dir.mkdir()

    pages = extract_texts(str(empty_dir))

    assert pages == []
    captured = capsys.readouterr()
    assert "no pdf" in captured.out.lower()


@pytest.mark.slow
def test_indexer_build_vectorstore_accepts_custom_embeddings(tmp_path):
    """build_vectorstore works with externally provided embeddings."""
    pages = [
        {"text": "Content about machine learning.", "source": "test.pdf", "page": 1}
    ]
    chunks = split_chunks(pages)
    custom_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    save_path = str(tmp_path / "vectorstore")

    store = build_vectorstore(chunks, save_path, embeddings=custom_embeddings)

    results = store.similarity_search("machine learning", k=1)
    assert len(results) >= 1


def test_indexer_corrupt_pdf_skipped_good_pdfs_still_indexed(tmp_path, capsys):
    """Corrupt PDF is skipped; valid PDFs in the same directory are still processed."""
    pdf_dir = tmp_path / "mixed_papers"
    pdf_dir.mkdir()

    # Valid PDF
    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Valid content about transformers."))
    with open(pdf_dir / "good.pdf", "wb") as f:
        writer.write(f)

    # Corrupt PDF (garbage bytes)
    (pdf_dir / "corrupt.pdf").write_bytes(b"not a real pdf file")

    pages = extract_texts(str(pdf_dir))

    sources = {p["source"] for p in pages}
    assert "good.pdf" in sources
    assert "corrupt.pdf" not in sources
    captured = capsys.readouterr()
    output = captured.out.lower() + captured.err.lower()
    assert "corrupt.pdf" in output


def test_indexer_directory_with_non_pdf_files_ignores_them(pdf_dir):
    """Non-PDF files in the directory are ignored."""
    (pdf_dir / "notes.txt").write_text("not a pdf")
    (pdf_dir / ".DS_Store").write_bytes(b"\x00\x00")

    pages = extract_texts(str(pdf_dir))

    sources = {p["source"] for p in pages}
    assert "notes.txt" not in sources
    assert ".DS_Store" not in sources
    assert "test_paper.pdf" in sources
