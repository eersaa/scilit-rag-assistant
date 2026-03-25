import pypdf
import pytest


@pytest.fixture
def tiny_pdf(tmp_path):
    """Create a minimal 2-page PDF with known text content."""
    writer = pypdf.PdfWriter()

    page1 = pypdf.PageObject.create_blank_page(width=72, height=72)
    page1.merge_page(
        pypdf.PdfReader(
            _pdf_bytes_with_text("Page one about neural networks.")
        ).pages[0]
    )
    writer.add_page(page1)

    page2 = pypdf.PageObject.create_blank_page(width=72, height=72)
    page2.merge_page(
        pypdf.PdfReader(
            _pdf_bytes_with_text("Page two about gradient descent.")
        ).pages[0]
    )
    writer.add_page(page2)

    path = tmp_path / "test_paper.pdf"
    with open(path, "wb") as f:
        writer.write(f)
    return path


@pytest.fixture
def pdf_dir(tmp_path, tiny_pdf):
    """Directory containing the tiny PDF, ready for indexing."""
    import shutil

    pdf_dir = tmp_path / "papers"
    pdf_dir.mkdir()
    shutil.copy(tiny_pdf, pdf_dir / "test_paper.pdf")
    return pdf_dir


def _pdf_bytes_with_text(text: str):
    """Create an in-memory PDF with a single page containing text."""
    import io

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf
