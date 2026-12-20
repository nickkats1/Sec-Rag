import pytest
from pypdf import PdfWriter



@pytest.fixture
def pdf_file(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with pdf_path.open("wb") as f:
        writer.write(f)
    return pdf_path

