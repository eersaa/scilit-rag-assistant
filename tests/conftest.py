"""Shared pytest fixtures for indexer tests."""

import shutil

import pypdf
import pytest

from tests.helpers import make_pdf_page


@pytest.fixture
def tiny_pdf(tmp_path):
    """Create a minimal 2-page PDF with known text content."""
    writer = pypdf.PdfWriter()
    writer.add_page(make_pdf_page("Page one about neural networks."))
    writer.add_page(make_pdf_page("Page two about gradient descent."))

    path = tmp_path / "test_paper.pdf"
    with open(path, "wb") as f:
        writer.write(f)
    return path


@pytest.fixture
def pdf_dir(tmp_path, tiny_pdf):
    """Directory containing the tiny PDF, ready for indexing."""
    pdf_dir = tmp_path / "papers"
    pdf_dir.mkdir()
    shutil.copy(tiny_pdf, pdf_dir / "test_paper.pdf")
    return pdf_dir
