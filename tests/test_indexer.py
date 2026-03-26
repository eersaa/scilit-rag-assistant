"""Unit tests for indexer module.

Tests extract_texts, split_chunks, and build_vectorstore individually.
"""

from unittest.mock import MagicMock

import pypdf
import pytest
from langchain_core.documents import Document

from indexer import build_vectorstore, extract_texts, split_chunks
from tests.helpers import make_pdf_page


@pytest.fixture
def empty_page_pdf(tmp_path):
    """PDF directory with a 3-page PDF where the middle page has no text."""
    pdf_dir = tmp_path / "papers_blank"
    pdf_dir.mkdir()

    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Real content on page one."))
    writer.add_page(pypdf.PageObject.create_blank_page(width=72, height=72))
    writer.add_page(make_pdf_page("Content on page three."))

    with open(pdf_dir / "with_blank.pdf", "wb") as f:
        writer.write(f)

    return pdf_dir


# --- extract_texts ---


def test_extract_texts_reads_pdf_returns_pages_with_metadata(pdf_dir):
    """Each returned dict has text, source, and page keys; page is 1-indexed."""
    pages = extract_texts(str(pdf_dir))

    assert len(pages) == 2
    for p in pages:
        assert "text" in p
        assert "source" in p
        assert "page" in p
        assert isinstance(p["text"], str)
        assert len(p["text"].strip()) > 0

    assert pages[0]["source"] == "test_paper.pdf"
    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 2


def test_extract_texts_skips_empty_pages(empty_page_pdf):
    """Pages with no text content are excluded from results."""
    pages = extract_texts(str(empty_page_pdf))

    page_numbers = [p["page"] for p in pages]
    assert 1 in page_numbers
    assert 2 not in page_numbers  # blank page skipped
    assert 3 in page_numbers
    assert len(pages) == 2


def test_extract_texts_skips_corrupt_pdf_prints_warning(tmp_path, capsys):
    """Corrupt PDF is skipped with a printed warning; valid PDFs still processed."""
    pdf_dir = tmp_path / "papers"
    pdf_dir.mkdir()

    # Valid PDF
    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Valid content."))
    with open(pdf_dir / "good.pdf", "wb") as f:
        writer.write(f)

    # Corrupt file with .pdf extension
    (pdf_dir / "bad.pdf").write_bytes(b"not a pdf")

    pages = extract_texts(str(pdf_dir))

    assert len(pages) == 1
    assert pages[0]["source"] == "good.pdf"
    captured = capsys.readouterr()
    output = captured.out.lower() + captured.err.lower()
    assert "bad.pdf" in output


def test_extract_texts_includes_title_from_pdf_metadata(tmp_path):
    """extract_texts reads PDF document title from metadata."""
    pdf_dir = tmp_path / "papers"
    pdf_dir.mkdir()

    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Content about neural networks."))
    writer.add_metadata({"/Title": "Neural Networks and Gradient Descent"})

    with open(pdf_dir / "test_paper.pdf", "wb") as f:
        writer.write(f)

    pages = extract_texts(str(pdf_dir))

    assert pages[0]["title"] == "Neural Networks and Gradient Descent"


def test_extract_texts_falls_back_to_filename_when_title_missing(pdf_dir):
    """extract_texts uses filename as title when PDF has no title metadata."""
    pages = extract_texts(str(pdf_dir))

    for p in pages:
        assert p["title"] == "test_paper.pdf"


def test_extract_texts_falls_back_to_filename_when_title_empty(tmp_path):
    """extract_texts uses filename when PDF title is whitespace-only."""
    pdf_dir = tmp_path / "papers"
    pdf_dir.mkdir()

    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Some content."))
    writer.add_metadata({"/Title": "   "})

    with open(pdf_dir / "blank_title.pdf", "wb") as f:
        writer.write(f)

    pages = extract_texts(str(pdf_dir))

    assert pages[0]["title"] == "blank_title.pdf"


# --- split_chunks ---


def test_split_chunks_preserves_metadata():
    """Output Documents carry source and page in metadata."""
    pages = [
        {"text": "Content about neural networks.", "source": "paper.pdf", "page": 1},
        {"text": "Content about gradient descent.", "source": "paper.pdf", "page": 2},
    ]
    chunks = split_chunks(pages)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert "page" in chunk.metadata
        assert chunk.metadata["source"] == "paper.pdf"
        assert chunk.metadata["page"] >= 1


def test_split_chunks_preserves_title_metadata():
    """Output Documents carry title in metadata when present in input."""
    pages = [
        {"text": "Content about neural networks.", "source": "paper.pdf", "title": "My Paper", "page": 1},
    ]
    chunks = split_chunks(pages)

    assert chunks[0].metadata["title"] == "My Paper"


def test_split_chunks_falls_back_to_source_when_title_missing():
    """Output Documents use source as title when input has no title key."""
    pages = [
        {"text": "Content about neural networks.", "source": "paper.pdf", "page": 1},
    ]
    chunks = split_chunks(pages)

    assert chunks[0].metadata["title"] == "paper.pdf"


def test_split_chunks_respects_chunk_size():
    """No chunk exceeds the specified chunk_size."""
    pages = [
        {
            "text": "Content about neural networks and deep learning.",
            "source": "paper.pdf",
            "page": 1,
        },
    ]
    chunk_size = 20
    chunks = split_chunks(pages, chunk_size=chunk_size)

    for chunk in chunks:
        assert len(chunk.page_content) <= chunk_size


# --- build_vectorstore ---


def test_build_vectorstore_uses_injected_embeddings(tmp_path):
    """Injected embeddings are used instead of the default model."""
    fake_embeddings = MagicMock()
    fake_embeddings.embed_documents.return_value = [[0.1, 0.2, 0.3]]

    chunks = [
        Document(page_content="test content", metadata={"source": "t.pdf", "page": 1})
    ]
    save_path = str(tmp_path / "vectorstore")

    build_vectorstore(chunks, save_path, embeddings=fake_embeddings)

    fake_embeddings.embed_documents.assert_called_once()
