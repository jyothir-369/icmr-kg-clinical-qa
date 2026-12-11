"""G1 gate_f2 mutation tests: six corruptions must each fail the gate."""
import copy, json, subprocess, sys
from pathlib import Path
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "scripts" / "gate_f2.py"
BIG1 = " ".join(f"a{i}" for i in range(60))
BIG2 = " ".join(f"b{i}" for i in range(60))

MANIFEST = {"documents": [{"id": "d1", "specialty": "S", "url": "https://x/d1.pdf",
    "stop_markers": ["ADVISORY COMMITTEE"],
    "workflows": [
        {"id": "w1", "title_regex": "W ONE", "icd_codes": [], "pages": [1, 1]},
        {"id": "w2", "title_regex": "W TWO", "icd_codes": [], "pages": [2, 2]}]}]}


def _payload():
    def sec(wid, p, txt):
        return {"doc_id": "d1", "workflow_id": wid, "workflow_name": wid,
                "page_start": p, "page_end": p, "section_type": "general", "title": "",
                "text": txt, "pages": [p], "lines_with_pages": [[p, txt]], "flow_json": None}
    def chk(wid, p, txt):
        return {"chunk_id": f"d1|{wid}|p{p}|0", "doc_id": "d1", "workflow_id": wid,
                "page": p, "pages": [p], "section_type": "general", "section_title": "",
                "text": txt, "flow_json": None}
    return {"doc_id": "d1", "workflows": copy.deepcopy(MANIFEST["documents"][0]["workflows"]),
            "workflow_page_ranges": {"w1": [1], "w2": [2]},
            "needs_vlm_pages": [], "flowchart_pages": [], "stop_page": 3,
            "sections": [sec("w1", 1, BIG1), sec("w2", 2, BIG2)],
            "chunks": [chk("w1", 1, BIG1), chk("w2", 2, BIG2)]}


def _mirror(tmp, payload):
    (tmp / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / "parsed").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (tmp / "scripts" / "gate_f2.py").write_text(GATE.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp / "data" / "manifest.yaml").write_text(yaml.safe_dump(MANIFEST), encoding="utf-8")
    (tmp / "data" / "parsed" / "d1.json").write_text(json.dumps(payload), encoding="utf-8")
    import fitz
    doc = fitz.open()
    for txt in (BIG1, BIG2):
        pg = doc.new_page(width=612, height=792)
        words, line, y = txt.split(), "", 60
        for w in words + [""]:
            if len(line) + len(w) > 85:
                pg.insert_text((40, y), line, fontsize=9); line, y = "", y + 14
            if w:
                line = (line + " " + w).strip()
        if line:
            pg.insert_text((40, y), line, fontsize=9)
    doc.save(str(tmp / "data" / "raw" / "d1.pdf")); doc.close()


def _run(tmp):
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, str(tmp / "scripts" / "gate_f2.py")],
                          capture_output=True, text=True, cwd=str(ROOT), env=env)


def test_clean_fixture_passes(tmp_path):
    _mirror(tmp_path, _payload())
    r = _run(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("mutate,frag", [
    # 1. page bleed: w1 claims page 2 as well (exact-range check)
    (lambda d: d["sections"][0].update(pages=[1, 2], page_end=2,
                                       lines_with_pages=[[1, BIG1], [2, BIG1]],
                                       text=BIG1 + "\n" + BIG1),
     "parsed pages"),
    # 2. non-substring chunk text (fabricated chunk)
    (lambda d: d["chunks"][0].update(text="fabricated words never on the page " * 5),
     "not a substring"),
    # 3. stop-marker leakage into a chunk
    (lambda d: d["chunks"][0].update(text=BIG1 + " ADVISORY COMMITTEE names"),
     "stop marker"),
    # 4. duplicate chunk id
    (lambda d: d["chunks"].append(dict(d["chunks"][0])),
     "duplicate chunk id"),
    # 5. tiny chunks (median / 95% floor)
    (lambda d: [c.update(text="only three words") for c in d["chunks"]],
     "median chunk words"),
    # 6. workflow with zero chunks
    (lambda d: d.update(chunks=[c for c in d["chunks"] if c["workflow_id"] != "w2"]),
     "missing sections/chunks"),
])
def test_gate_fails_each_mutation(tmp_path, mutate, frag):
    payload = _payload()
    mutate(payload)
    _mirror(tmp_path, payload)
    r = _run(tmp_path)
    assert r.returncode == 1, r.stdout
    assert frag in (r.stdout + r.stderr), r.stdout
