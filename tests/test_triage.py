from pathlib import Path

import fitz

from src.parsing.pdf_triage import triage_pdf


def test_triage_synthetic_pdf(tmp_path: Path):
    pdf_path = tmp_path / "test_sample.pdf"
    doc = fitz.open()

    # Page 1: Text-heavy page
    page1 = doc.new_page()
    page1.insert_text(
        (50, 50),
        "WHEN TO SUSPECT: Acute Kidney Injury is defined by sudden loss of renal function. Give fluids and monitor output.",
    )

    # Page 2: Flowchart / drawing page
    page2 = doc.new_page()
    for i in range(20):
        page2.draw_rect(fitz.Rect(50 + i * 10, 50, 80 + i * 10, 80))

    doc.save(str(pdf_path))
    doc.close()

    reports = triage_pdf(pdf_path)
    assert len(reports) == 2
    assert reports[0]["page_type"] in ["text", "text_plus_flowchart"]
    assert reports[1]["page_type"] in ["image_only", "text_plus_flowchart"]
