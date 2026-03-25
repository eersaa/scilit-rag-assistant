import io
import shutil

import pypdf
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def _pdf_bytes_with_text(text: str):
    """Create an in-memory single-page PDF containing text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf


def _make_pdf_page(text: str) -> pypdf.PageObject:
    """Create a pypdf PageObject with the given text."""
    page = pypdf.PageObject.create_blank_page(width=72, height=72)
    page.merge_page(pypdf.PdfReader(_pdf_bytes_with_text(text)).pages[0])
    return page


@pytest.fixture
def tiny_pdf(tmp_path):
    """Create a minimal 2-page PDF with known text content."""
    writer = pypdf.PdfWriter()
    writer.add_page(_make_pdf_page("Page one about neural networks."))
    writer.add_page(_make_pdf_page("Page two about gradient descent."))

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
