"""Unit tests for indexer module.

Tests extract_texts, split_chunks, and build_vectorstore individually.
"""

import io

import pypdf
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from indexer import build_vectorstore, extract_texts, split_chunks


@pytest.fixture
def empty_page_pdf(tmp_path):
    """Create a PDF where the second page has no text content."""
    writer = pypdf.PdfWriter()

    # Page 1: has text
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, "Real content on page one.")
    c.showPage()
    c.save()
    buf.seek(0)
    page1 = pypdf.PageObject.create_blank_page(width=72, height=72)
    page1.merge_page(pypdf.PdfReader(buf).pages[0])
    writer.add_page(page1)

    # Page 2: blank (no text)
    blank = pypdf.PageObject.create_blank_page(width=72, height=72)
    writer.add_page(blank)

    # Page 3: has text
    buf2 = io.BytesIO()
    c2 = canvas.Canvas(buf2, pagesize=letter)
    c2.drawString(72, 720, "Content on page three.")
    c2.showPage()
    c2.save()
    buf2.seek(0)
    page3 = pypdf.PageObject.create_blank_page(width=72, height=72)
    page3.merge_page(pypdf.PdfReader(buf2).pages[0])
    writer.add_page(page3)

    pdf_path = tmp_path / "with_blank.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)

    pdf_dir = tmp_path / "papers_blank"
    pdf_dir.mkdir()
    import shutil

    shutil.copy(pdf_path, pdf_dir / "with_blank.pdf")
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


# --- split_chunks ---


def test_split_chunks_preserves_metadata(pdf_dir):
    """Output Documents carry source and page in metadata."""
    pages = extract_texts(str(pdf_dir))
    chunks = split_chunks(pages)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert "page" in chunk.metadata
        assert chunk.metadata["source"] == "test_paper.pdf"
        assert chunk.metadata["page"] >= 1


def test_split_chunks_respects_chunk_size(pdf_dir):
    """No chunk exceeds the specified chunk_size."""
    pages = extract_texts(str(pdf_dir))
    chunk_size = 50
    chunks = split_chunks(pages, chunk_size=chunk_size)

    for chunk in chunks:
        assert len(chunk.page_content) <= chunk_size


# --- build_vectorstore ---


@pytest.mark.slow
def test_build_vectorstore_saves_files(pdf_dir, tmp_path):
    """Vectorstore saves index.faiss and index.pkl to disk."""
    pages = extract_texts(str(pdf_dir))
    chunks = split_chunks(pages)
    save_path = str(tmp_path / "vectorstore")

    build_vectorstore(chunks, save_path)

    assert (tmp_path / "vectorstore" / "index.faiss").exists()
    assert (tmp_path / "vectorstore" / "index.pkl").exists()
