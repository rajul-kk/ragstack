# shared/tests/conftest.py
import pytest
from fpdf import FPDF


@pytest.fixture
def sample_pdf(tmp_path):
    """Two-page PDF with detectable section headings."""
    pdf = FPDF()

    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Item 7. Management Discussion and Analysis", ln=True)
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 8, "Revenue for fiscal year 2023 was $12,456 million, an increase of 8%.")

    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Item 8. Financial Statements and Supplementary Data", ln=True)
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 8, "Total assets as of December 31, 2023 were $45,678 million.")

    path = tmp_path / "sample.pdf"
    pdf.output(str(path))
    return str(path)
