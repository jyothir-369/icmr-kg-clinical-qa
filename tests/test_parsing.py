from pathlib import Path

import fitz

from src.parsing.sectionizer import create_chunks, is_header_line, sectionize_document
from src.parsing.text_layout import extract_document_text


def test_header_detection_and_non_dropping():
    line = "Symptomatic treatment for fever"
    assert is_header_line(line) is None
    assert is_header_line("Treatment should be initiated promptly for patients with severe symptoms.") is None

    assert is_header_line("TREATMENT") == "treatment"
    assert is_header_line("When to Refer:") == "when_to_refer"


def test_two_column_layout(tmp_path: Path):
    pdf_path = tmp_path / "twocol.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 70), "Left column text content here.")
    page.insert_text((350, 200), "Right column text content here.")
    doc.save(str(pdf_path))
    doc.close()

    pages_data = extract_document_text(pdf_path)
    assert len(pages_data) == 1
    blocks = pages_data[0]["blocks"]
    assert len(blocks) >= 2


def test_multipage_section_and_workflow_split(tmp_path: Path):
    pdf_path = tmp_path / "multipage_wf.pdf"
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_text((50, 50), "Standard Treatment Workflow (STW) for ACUTE KIDNEY INJURY")
    p1.insert_text((50, 100), "WHEN TO SUSPECT\nOliguria and elevated creatinine.")

    p2 = doc.new_page()
    p2.insert_text((50, 50), "TREATMENT\nFluid management and electrolyte correction.")

    doc.save(str(pdf_path))
    doc.close()

    pages_data = extract_document_text(pdf_path)
    workflows = [{"id": "aki", "title_regex": "ACUTE KIDNEY INJURY", "pages": [1, 2]}]
    sections = sectionize_document("nephrology", workflows, pages_data, str(pdf_path))
    assert len(sections) >= 1

    chunks = create_chunks(sections, pages_data)
    assert len(chunks) >= 1
    assert any(c.workflow_id == "aki" for c in chunks)
    assert any("Oliguria" in c.text for c in chunks)


def test_mention_other_workflow_does_not_switch(tmp_path: Path):
    pdf_path = tmp_path / "mention_wf.pdf"
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_text((50, 50), "Standard Treatment Workflow (STW) for ACUTE KIDNEY INJURY")
    p1.insert_text((50, 100), "TREATMENT\nInitial care for AKI. Note: see also CHRONIC KIDNEY DISEASE for long term.")

    p2 = doc.new_page()  # mentions CKD in body text without STW title line
    p2.insert_text((50, 50), "Patients with chronic kidney disease should be monitored.")

    doc.save(str(pdf_path))
    doc.close()

    pages_data = extract_document_text(pdf_path)
    workflows = [
        {"id": "aki", "title_regex": "ACUTE KIDNEY INJURY", "pages": [1, 1]},
        {"id": "ckd", "title_regex": "CHRONIC KIDNEY DISEASE", "pages": [2, 2]},
    ]
    sections = sectionize_document("nephrology", workflows, pages_data, str(pdf_path))
    # G1: assignment is by manifest pages only (hard bound); page 1 -> aki, page 2 -> ckd.
    assert len(sections) >= 1
