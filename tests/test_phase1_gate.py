"""Phase 1 gate + schema + provenance regression tests."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.parsing.flowchart_vlm import FlowchartJSON, render_flowchart_text
from src.parsing.manifest_schema import validate_manifest
from src.parsing.sectionizer import Section, create_chunks, sectionize_document

ROOT = Path(__file__).resolve().parent.parent
_BIG = " ".join(f"w{i}" for i in range(60))
_BIG2 = " ".join(f"v{i}" for i in range(60))
GATE = ROOT / "scripts" / "gate_f2.py"


def _run_gate(tmp: Path) -> subprocess.CompletedProcess:
    # Gate resolves paths from its own location; run a copy in tmp mirror.
    (tmp / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / "parsed").mkdir(parents=True, exist_ok=True)
    src = GATE.read_text(encoding="utf-8")
    (tmp / "scripts" / "gate_f2.py").write_text(src, encoding="utf-8")
    import os

    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run(
        [sys.executable, str(tmp / "scripts" / "gate_f2.py")], capture_output=True, text=True, cwd=str(ROOT), env=env
    )


def _make_raw_pdf(tmp: Path):
    import fitz

    (tmp / "data" / "raw").mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for txt in (_BIG, _BIG2):
        pg = doc.new_page(width=612, height=792)
        words, line, y = txt.split(), "", 60
        for w in words + [""]:
            if len(line) + len(w) > 85:
                pg.insert_text((40, y), line, fontsize=9)
                line, y = "", y + 14
            if w:
                line = (line + " " + w).strip()
        if line:
            pg.insert_text((40, y), line, fontsize=9)
    doc.save(str(tmp / "data" / "raw" / "d1.pdf"))
    doc.close()


def _mirror(tmp: Path, manifest, parsed: dict):
    (tmp / "data" / "parsed").mkdir(parents=True, exist_ok=True)
    import yaml

    (tmp / "data" / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    for doc_id, payload in parsed.items():
        (tmp / "data" / "parsed" / f"{doc_id}.json").write_text(json.dumps(payload), encoding="utf-8")


MANIFEST = {
    "documents": [
        {
            "id": "d1",
            "specialty": "S",
            "url": "https://x/d1.pdf",
            "workflows": [
                {"id": "w1", "title_regex": "W ONE", "icd_codes": ["A1"], "pages": [1, 1]},
                {"id": "w2", "title_regex": "W TWO", "icd_codes": [], "pages": [2, 2]},
            ],
        }
    ]
}


def _good_payload():
    def sec(wid, p, txt):
        return {
            "doc_id": "d1",
            "workflow_id": wid,
            "workflow_name": wid,
            "page_start": p,
            "page_end": p,
            "section_type": "general",
            "title": "",
            "text": txt,
            "pages": [p],
            "lines_with_pages": [[p, txt]],
            "flow_json": None,
        }

    def chk(wid, p, n, txt):
        return {
            "chunk_id": f"d1|{wid}|p{p}|{n}",
            "doc_id": "d1",
            "workflow_id": wid,
            "page": p,
            "pages": [p],
            "section_type": "general",
            "section_title": "",
            "text": txt,
            "flow_json": None,
        }

    return {
        "doc_id": "d1",
        "specialty": "S",
        "manifest": {"id": "d1"},
        "workflows": MANIFEST["documents"][0]["workflows"],
        "workflow_page_ranges": {"w1": [1], "w2": [2]},
        "needs_vlm_pages": [],
        "flowchart_pages": [],
        "missing_workflows": [],
        "sections": [sec("w1", 1, _BIG), sec("w2", 2, _BIG2)],
        "chunks": [chk("w1", 1, 0, _BIG), chk("w2", 2, 0, _BIG2)],
    }


def test_gate_passes_on_consistent_data(tmp_path):
    _mirror(tmp_path, MANIFEST, {"d1": _good_payload()})
    _make_raw_pdf(tmp_path)
    r = _run_gate(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize(
    "mutate,frag",
    [
        (lambda d: d["chunks"].pop(0), "missing sections/chunks"),
        (lambda d: d["sections"][0].update(pages=[9]), "lines_with_pages"),
        (lambda d: d["sections"][0].update(text="alpha beta gamma"), "lines_with_pages text"),
        (lambda d: d["chunks"][0].update(chunk_id="d1|w1|p9|0"), "does not embed page"),
        (lambda d: d["chunks"][0].update(pages=[7]), "page not in pages"),
        (lambda d: d["chunks"].append(dict(d["chunks"][0])), "duplicate chunk id"),
        (lambda d: d["chunks"][0].update(text="", workflow_id="flowchart"), "empty chunk"),
        (lambda d: d["sections"][0].update(text="Standard Treatment Workflow (STW) for W TWO"), "banner of w2"),
        (lambda d: d.update(needs_vlm_pages=[1], flowchart_pages=[1]), "both needs_vlm"),
        (
            lambda d: (
                d["sections"][0].update(
                    page_end=2,
                    pages=[1, 2],
                    lines_with_pages=[[1, "alpha beta"], [2, "alpha beta"]],
                    text="alpha beta\nalpha beta",
                ),
                d["sections"][1].update(
                    page_start=1,
                    page_end=2,
                    pages=[1, 2],
                    lines_with_pages=[[1, "gamma delta"], [2, "gamma delta"]],
                    text="gamma delta\ngamma delta",
                ),
            )[0],
            "parsed pages",
        ),
    ],
)
def test_gate_rejects_corruptions(tmp_path, mutate, frag):
    payload = _good_payload()
    mutate(payload)
    _mirror(tmp_path, MANIFEST, {"d1": payload})
    r = _run_gate(tmp_path)
    assert r.returncode == 1 and frag in (r.stdout + r.stderr), r.stdout


def test_gate_rejects_schema_broken_manifest(tmp_path):
    bad = copy.deepcopy(MANIFEST)
    del bad["documents"][0]["workflows"][0]["title_regex"]
    _mirror(tmp_path, bad, {"d1": _good_payload()})
    r = _run_gate(tmp_path)
    assert r.returncode == 1 and "title_regex" in (r.stdout + r.stderr)


# ---------------- manifest schema ----------------
def test_schema_valid_manifest_passes():
    assert validate_manifest(MANIFEST) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(documents=[]),
        lambda m: m["documents"][0].update(id="Bad ID!"),
        lambda m: m["documents"].append(dict(m["documents"][0])),
        lambda m: m["documents"][0]["workflows"][0].update(pages=[3, 1]),
        lambda m: m["documents"][0]["workflows"][0].update(pages=[0, 1]),
        lambda m: m["documents"][0]["workflows"][0].update(title_regex="[unclosed"),
        lambda m: m["documents"][0]["workflows"][0].pop("title_regex"),
        lambda m: m["documents"][0].pop("url"),
        lambda m: m["documents"][0].update(workflows=[]),
    ],
)
def test_schema_rejects_bad_manifests(mutate):
    m = copy.deepcopy(MANIFEST)
    mutate(m)
    assert validate_manifest(m), "expected schema errors"


def test_real_manifest_is_valid():
    import yaml

    m = yaml.safe_load((ROOT / "data" / "manifest.yaml").read_text(encoding="utf-8"))
    assert validate_manifest(m) == []


# ---------------- exact provenance through the real pipeline ----------------
def test_lines_with_pages_exact_and_chunk_pages_match(tmp_path):
    import fitz

    from src.parsing.text_layout import extract_document_text

    path = tmp_path / "p.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((50, 50), "Standard Treatment Workflow (STW) for W ONE", fontsize=16)
    pg.insert_text((50, 90), "TREATMENT", fontsize=13)
    pg.insert_text((50, 120), "line one body", fontsize=11)
    pg2 = doc.new_page(width=612, height=792)
    pg2.insert_text((50, 50), "line two body", fontsize=11)
    doc.save(str(path))
    doc.close()
    pages = extract_document_text(str(path))
    wfs = [{"id": "w1", "title_regex": "W ONE", "pages": [1, 2]}]
    sections = sectionize_document("d1", wfs, pages, str(path))
    treat = [s for s in sections if s.section_type == "treatment"]
    assert treat and treat[0].pages == [1, 2]
    assert treat[0].lines_with_pages[0][0] == 1 and treat[-1].lines_with_pages[-1][0] == 2
    chunks = create_chunks(sections, pages)
    spanning = [c for c in chunks if c.pages == [1, 2]]
    assert spanning or any(2 in c.pages for c in chunks)


def test_chunk_fallback_without_line_map_is_safe():
    sec = Section(
        doc_id="d",
        workflow_id="w",
        workflow_name="W",
        page_start=4,
        page_end=4,
        section_type="general",
        text="orphan text here",
    )
    chunks = create_chunks([sec], [{"page": 4, "blocks": []}])
    assert chunks and chunks[0].page == 4 and chunks[0].pages == [4]


def test_real_parsed_outputs_pass_invariants():
    for doc_id in ["nephrology", "pulmonology", "endocrinology"]:
        d = json.loads((ROOT / "data" / "parsed" / f"{doc_id}.json").read_text(encoding="utf-8"))
        assert d["workflow_page_ranges"], doc_id
        for s in d["sections"]:
            lp = s["lines_with_pages"]
            assert lp, f"{doc_id} section without line map"
            assert sorted({p for p, _ in lp}) == s["pages"]
        for c in d["chunks"]:
            assert f"|p{c['page']}|" in c["chunk_id"] and c["page"] in c["pages"]


def test_vlm_text_complete_and_attributed():
    flow = FlowchartJSON(
        boxes=[
            {"id": "a", "label": "Check vitals", "box_type": "process"},
            {"id": "b", "label": "Admit", "box_type": "process", "care_level": "secondary"},
        ],
        arrows=[{"source": "a", "target": "b", "condition": "SpO2<90"}],
        summary="Triage flow",
    )
    text = render_flowchart_text(flow)
    for frag in ["Check vitals", "Admit", "a -> b", "SpO2<90", "Triage flow"]:
        assert frag in text
