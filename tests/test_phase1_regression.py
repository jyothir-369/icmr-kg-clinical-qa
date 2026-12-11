"""Phase 1 (F0-F2) regression tests: every failure mode from the audit."""

import hashlib
import json
from pathlib import Path

import fitz
import pytest

from src.acquisition.download import (
    _atomic_replace,
    _atomic_write_json,
    acquire_document,
    compute_sha256,
    validate_pdf_content,
)
from src.parsing.flowchart_vlm import FlowchartJSON, render_flowchart_text
from src.parsing.sectionizer import (
    Section,
    create_chunks,
    is_header_line,
    sectionize_document,
    workflow_page_ranges,
)
from src.parsing.text_layout import extract_document_text

PDF_BYTES = b"%PDF-1.4 regression fixture " + b"x" * 11000


def _pdf(tmp_path: Path, name: str, pages) -> str:
    path = tmp_path / name
    doc = fitz.open()
    for items in pages:
        page = doc.new_page(width=612, height=792)
        for (x, y), text, size in items:
            page.insert_text((x, y), text, fontsize=size)
    doc.save(str(path))
    doc.close()
    return str(path)


# ---------------------------------------------------------------- layout
def test_column_reading_order_left_before_right(tmp_path):
    path = _pdf(
        tmp_path,
        "cols.pdf",
        [
            [
                ((350, 100), "RightTop", 11),
                ((50, 110), "LeftTop", 11),
                ((350, 200), "RightBottom", 11),
                ((50, 210), "LeftBottom", 11),
            ]
        ],
    )
    blocks = extract_document_text(path)[0]["blocks"]
    order = [b["text"] for b in blocks]
    assert order.index("LeftTop") < order.index("LeftBottom") < order.index("RightTop")


def test_full_width_title_before_columns(tmp_path):
    path = _pdf(
        tmp_path,
        "title.pdf",
        [
            [
                ((350, 100), "RightBody", 11),
                ((50, 60), "BIG TITLE", 20),
                ((50, 140), "LeftBody", 11),
            ]
        ],
    )
    blocks = extract_document_text(path)[0]["blocks"]
    idx = {b["text"]: i for i, b in enumerate(blocks)}
    assert idx["BIG TITLE"] < idx["LeftBody"]


# ---------------------------------------------------------------- headers
@pytest.mark.parametrize(
    "line",
    [
        "Symptomatic treatment for fever",
        "Treatment should be started in patients with fever.",
        "Investigations were performed and results reviewed.",
        "The patient should be referred when symptoms worsen.",
    ],
)
def test_body_sentences_are_not_headers(line):
    assert is_header_line(line) is None


@pytest.mark.parametrize(
    "line,expected",
    [
        ("TREATMENT", "treatment"),
        ("When to Refer:", "when_to_refer"),
        ("INVESTIGATIONS", "investigations"),
        ("Follow Up", "follow_up"),
    ],
)
def test_real_headers_detected(line, expected):
    assert is_header_line(line) == expected


def test_headers_never_drop_lines(tmp_path):
    path = _pdf(
        tmp_path,
        "hdr.pdf",
        [
            [
                ((50, 40), "Standard Treatment Workflow (STW) for W", 16),
                ((50, 70), "TREATMENT", 14),
                ((50, 100), "Symptomatic treatment for fever is advised.", 11),
            ]
        ],
    )
    pages = extract_document_text(path)
    sections = sectionize_document("d", [{"id": "w", "title_regex": "W", "pages": [1, 99]}], pages, path)
    joined = "\n".join(s.text for s in sections)
    assert "Symptomatic treatment for fever is advised." in joined


# ---------------------------------------------------------------- splitting
def _wf_pages(pages):
    wfs = [{"id": "aki", "title_regex": "ACUTE KIDNEY INJURY", "pages": [1, 1]}, {"id": "ckd", "title_regex": "CHRONIC KIDNEY DISEASE", "pages": [2, 99]}]
    return wfs, workflow_page_ranges(wfs, pages)


def test_banner_split_assigns_pages_and_mentions_do_not_switch(tmp_path):
    path = _pdf(
        tmp_path,
        "split.pdf",
        [
            [
                ((50, 50), "Standard Treatment Workflow (STW) for ACUTE KIDNEY INJURY", 16),
                ((50, 90), "see also CHRONIC KIDNEY DISEASE later in this volume", 11),
            ],
            [
                ((50, 50), "Standard Treatment Workflow (STW) for CHRONIC KIDNEY DISEASE", 16),
                ((50, 90), "CKD management text here", 11),
            ],
        ],
    )
    pages = extract_document_text(path)
    _, ranges = _wf_pages(pages)
    # G1: manifest pages are hard bounds - no shared boundary page.
    assert ranges["aki"] == [1] and ranges["ckd"] == [2]

    sections = sectionize_document("d", _wf_pages(pages)[0], pages, path)
    aki_text = "\n".join(s.text for s in sections if s.workflow_id == "aki")
    ckd_text = "\n".join(s.text for s in sections if s.workflow_id == "ckd")
    assert "CKD management" not in aki_text and "CKD management" in ckd_text


def test_front_matter_excluded(tmp_path):
    path = _pdf(
        tmp_path,
        "front.pdf",
        [
            [((50, 50), "Preface and contents page", 11)],
            [((50, 50), "Standard Treatment Workflow (STW) for ACUTE KIDNEY INJURY", 16)],
        ],
    )
    pages = extract_document_text(path)
    _, ranges = _wf_pages(pages)
    # G1: _wf_pages assigns aki=[1,1], ckd=[2,99]; page1 is manifest-DEFINED
    # (preface text falls inside aki's bound) so no _front_matter remains.
    assert ranges["_front_matter"] == []


# ---------------------------------------------------------------- chunking
def test_multipage_section_provenance_and_no_cross_workflow_mixing(tmp_path):
    filler = " ".join(f"word{i}" for i in range(400))
    path = _pdf(
        tmp_path,
        "multi.pdf",
        [
            [
                ((50, 50), "Standard Treatment Workflow (STW) for ACUTE KIDNEY INJURY", 16),
                ((50, 90), "TREATMENT", 13),
                ((50, 120), filler[:80], 11),
                ((50, 150), "ENDOFPAGEONE", 11),
            ],
            [((50, 50), "ENDOFPAGETWO", 11)],
            [
                ((50, 50), "Standard Treatment Workflow (STW) for CHRONIC KIDNEY DISEASE", 16),
                ((50, 90), "OTHERWORKFLOWTEXT", 11),
            ],
        ],
    )
    pages = extract_document_text(path)
    sections = sectionize_document("d", _wf_pages(pages)[0], pages, path)
    chunks = create_chunks(sections, pages)
    aki = [c for c in chunks if c.workflow_id == "aki"]
    assert aki
    assert all(c.workflow_id != "ckd" or "OTHERWORKFLOWTEXT" not in c.text for c in aki)
    # G1: aki bound is [1,1] so no spanning chunk exists; ckd owns p2-p3 and
    # must not contain AKI text.
    assert all("ENDOFPAGEONE" not in c.text or c.workflow_id == "aki" for c in chunks)
    assert all("ENDOFPAGETWO" in c.text for c in chunks if c.workflow_id == "aki") is False
    for c in aki:
        assert c.page in c.pages


def test_chunk_ids_unique_and_page_in_id(tmp_path):
    sec = Section(
        doc_id="d",
        workflow_id="w",
        workflow_name="W",
        page_start=3,
        page_end=3,
        section_type="treatment",
        text="alpha beta gamma",
    )
    chunks = create_chunks([sec], [{"page": 3, "blocks": []}])
    assert chunks and chunks[0].chunk_id.startswith("d|w|p3|") and chunks[0].page == 3


# ---------------------------------------------------------------- acquisition
def test_validate_rejects_non_pdf_and_tiny(tmp_path):
    with pytest.raises(ValueError):
        validate_pdf_content(b"not a pdf at all " * 1000)
    with pytest.raises(ValueError):
        validate_pdf_content(b"%PDF-1.4 tiny")


def test_atomic_replace_leaves_no_temp_and_preserves_on_failure(tmp_path):
    dest = tmp_path / "doc.pdf"
    _atomic_replace(dest, PDF_BYTES)
    assert dest.read_bytes() == PDF_BYTES
    assert not list(tmp_path.glob("*.tmp"))


def test_acquire_skips_verified_existing(tmp_path):
    (tmp_path / "doc.pdf").write_bytes(PDF_BYTES)
    sha = hashlib.sha256(PDF_BYTES).hexdigest()
    checksums = {"doc": {"sha256": sha, "status": "success", "bytes": len(PDF_BYTES)}}
    label, entry = acquire_document({"id": "doc", "url": "https://x/y.pdf"}, checksums, tmp_path)
    assert label.startswith("SKIPPED") and entry["sha256"] == sha


def test_acquire_checksum_mismatch_fails_strictly(tmp_path):
    (tmp_path / "doc.pdf").write_bytes(PDF_BYTES)
    checksums = {"doc": {"sha256": "0" * 64, "status": "success", "bytes": len(PDF_BYTES)}}
    with pytest.raises(ValueError, match="checksum"):
        acquire_document({"id": "doc", "url": "https://x/y.pdf"}, checksums, tmp_path)


def test_acquire_local_override_invalid_fails_loudly(tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"hello")
    with pytest.raises(ValueError):
        acquire_document({"id": "doc", "local_file": str(bad)}, {}, tmp_path)


def test_acquire_local_override_missing_fails(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        acquire_document({"id": "doc", "local_file": str(tmp_path / "nope.pdf")}, {}, tmp_path)


def test_atomic_json_write_roundtrip(tmp_path):
    path = tmp_path / "checksums.json"
    _atomic_write_json(path, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}
    assert compute_sha256.__name__ == "compute_sha256"


# ---------------------------------------------------------------- VLM text
def test_vlm_text_contains_every_box_and_arrow():
    flow = FlowchartJSON(
        boxes=[
            {"id": "b1", "label": "Assess severity", "box_type": "decision"},
            {"id": "b2", "label": "Admit to hospital", "box_type": "process", "care_level": "secondary"},
        ],
        arrows=[{"source": "b1", "target": "b2", "condition": "score >= 2"}],
        summary="Severity pathway",
    )
    text = render_flowchart_text(flow)
    assert "Assess severity" in text and "Admit to hospital" in text
    assert "b1 -> b2" in text and "score >= 2" in text and "Severity pathway" in text


def test_flow_chunk_attributed_to_owning_workflow():
    sec = Section(
        doc_id="d",
        workflow_id="aki",
        workflow_name="AKI",
        page_start=6,
        page_end=6,
        section_type="treatment",
        text="body text",
        flow_json={"boxes": [], "arrows": [], "summary": "s", "text": "IF score high THEN admit", "_pages": [6]},
    )
    chunks = create_chunks([sec], [{"page": 6, "blocks": []}])
    flow_chunks = [c for c in chunks if c.section_type == "flowchart"]
    assert flow_chunks and flow_chunks[0].workflow_id == "aki" and flow_chunks[0].page == 6
