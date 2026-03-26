"""Shared test helpers for PDF creation."""

import io

import pypdf
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def pdf_bytes_with_text(text: str):
    """Create an in-memory single-page PDF containing text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf


def make_pdf_page(text: str) -> pypdf.PageObject:
    """Create a pypdf PageObject with the given text."""
    page = pypdf.PageObject.create_blank_page(width=72, height=72)
    page.merge_page(pypdf.PdfReader(pdf_bytes_with_text(text)).pages[0])
    return page
