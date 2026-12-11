"""Workflow splitting, strict section headers, page-exact chunking.

G1 (V3/V16): the manifest ``pages: [start, end]`` range of each workflow is a
HARD bound. A line is assigned to a workflow only when its page lies inside
that workflow's manifest range; banner detection is then used purely to
verify (and log) that the banners found agree with the manifest ranges -
banners never extend a workflow beyond its manifest pages. Per-document
``stop_markers`` (back-matter headings such as "ADVISORY COMMITTEE") end
clinical content: every line on or after the first stop-marker page is
dropped from all workflows. There is no shared-boundary-page allowance.

Chunking merges adjacent sections of the same workflow into chunks of
~150-350 words (never across workflows or a stop marker), preserving a
per-line page map so every chunk word traces to its exact page.
"""

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel

from src.config import logger

SECTION_HEADERS = [
    "WHEN TO SUSPECT",
    "CLINICAL EXAMINATION",
    "INVESTIGATIONS",
    "TREATMENT",
    "REFERRAL",
    "WHEN TO REFER",
    "FOLLOW UP",
    "REFERENCES",
    "ICD CODES",
    "ABBREVIATIONS",
    "DEFINITION",
    "COMPLICATIONS",
]
HEADING_ALIASES = {
    "EXAMINATION": "clinical_examination",
    "FOLLOW-UP": "follow_up",
    "FOLLOW UP VISIT": "follow_up",
    "HOW TO TREAT": "treatment",
    "WHAT IS": "definition",
    "DIAGNOSIS": "diagnosis_criteria",
}
_STOP_MARKERS: List[str] = []
_BANNER_RE = re.compile(r"standard treatment workflow", re.IGNORECASE)
_BODY_WORDS = {"SHOULD", "FOR", "WITH", "AND", "THE", "PATIENT", "TO", "THAT", "OR", "FROM"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("ﬂ", "fl").replace("ﬁ", "fi").replace("ﬀ", "ff").replace("�", "")
    return re.sub(r"\s+", " ", s).strip()


class Section(BaseModel):
    doc_id: str
    workflow_id: str
    workflow_name: str
    page_start: int
    page_end: int
    section_type: str
    title: str = ""
    text: str
    pages: List[int] = []  # every page contributing >=1 line
    lines_with_pages: List[List[Any]] = []  # [[page, line], ...] exact map
    flow_json: Optional[Dict[str, Any]] = None


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    workflow_id: str
    page: int
    pages: List[int] = []
    section_type: str
    section_title: str = ""
    text: str
    flow_json: Optional[Dict[str, Any]] = None


def is_header_line(
    line: str, font_size: float = 10.0, is_bold: bool = False, is_all_caps: bool = False
) -> Optional[str]:
    """Strict whole-line header detection. Heading keywords inside sentences
    ("Symptomatic treatment for fever") are body text, never headers."""
    cleaned = _norm(line).rstrip(":?").strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in SECTION_HEADERS:
        return upper.lower().replace(" ", "_")
    if upper in HEADING_ALIASES:
        return HEADING_ALIASES[upper]
    if is_all_caps and 3 <= len(cleaned) <= 55 and not any(c in cleaned for c in ".:;,"):
        if not any(w in upper.split() for w in _BODY_WORDS):
            if (is_bold or font_size > 11.0) and cleaned == cleaned.upper():
                return "general"
    return None


def _line_is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.85


def _iter_lines(pages_data: List[Dict[str, Any]]):
    for page_info in pages_data:
        for block in page_info["blocks"]:
            if block.get("lines"):
                yield from ((page_info["page"], ln) for ln in block["lines"])
            else:
                for text in block["text"].split("\n"):
                    if text.strip():
                        yield (
                            page_info["page"],
                            {
                                "text": text,
                                "font_size": block.get("font_size", 10.0),
                                "is_bold": block.get("is_bold", False),
                                "x0": block.get("x0", 0),
                                "y0": block.get("y0", 0),
                                "x1": block.get("x1", 0),
                                "y1": block.get("y1", 0),
                            },
                        )


def _banner_workflow_id(text: str, workflows: List[Dict[str, Any]]) -> Optional[str]:
    """Banner line(s): 'Standard Treatment Workflow (STW) ... <TITLE>' on one
    line, or a title line of a two-line banner block ("... (STW)" then the
    condition title). Title lines are accepted only when large/bold so body
    mentions ("see CHRONIC KIDNEY DISEASE STW") never switch workflows."""
    norm = _norm(text).upper()
    if _BANNER_RE.search(norm):
        for wf in workflows:
            pat = wf.get("title_regex", "")
            if pat and re.search(pat, norm, re.IGNORECASE):
                return wf["id"]
        return None
    return None


def _is_banner_prefix(text: str) -> bool:
    return bool(_BANNER_RE.search(_norm(text)))


def _bare_title_workflow_id(line: Dict[str, Any], workflows: List[Dict[str, Any]]) -> Optional[str]:
    if line.get("font_size", 0) < 16 or not line.get("is_bold"):
        return None
    norm = _norm(line["text"]).upper()
    for wf in workflows:
        pat = wf.get("title_regex", "")
        if pat and re.fullmatch(re.escape(pat.upper()), norm):
            return wf["id"]
    return None


def _banner_events(workflows, pages_data) -> List[Tuple[int, int, str]]:
    events, order = [], 0
    pending_banner = False
    for pg, line in _iter_lines(pages_data):
        wid = _banner_workflow_id(line["text"], workflows)
        if wid:
            events.append((pg, order, wid))
            pending_banner = wid is None
        elif pending_banner and line.get("font_size", 0) >= 16 and line.get("is_bold"):
            norm = _norm(line["text"]).upper()
            for wf in workflows:
                pat = wf.get("title_regex", "")
                if pat and re.search(pat, norm, re.IGNORECASE):
                    events.append((pg, order, wf["id"]))
                    break
            pending_banner = False
        elif _is_banner_prefix(line["text"]):
            pending_banner = True
        else:
            wid2 = _bare_title_workflow_id(line, workflows)
            if wid2:
                events.append((pg, order, wid2))
            pending_banner = False
        order += 1
    return events


def workflow_page_ranges(workflows, pages_data) -> Dict[str, List[int]]:
    """Page -> workflow assignment from banner events. A page containing a
    banner is listed for both the outgoing and incoming workflow (shared
    boundary page, allowed by gate_f2). G1: manifest pages are hard bounds."""
    # G1: manifest pages are the ONLY assignment source (hard bound).
    pages = [p["page"] for p in pages_data]
    for wf in workflows:
        _log_banner_mismatch(workflows, pages_data, wf["id"])
    ranges: Dict[str, List[int]] = {}
    seen = set()
    for wf in workflows:
        r = wf.get("pages")
        if r and len(r) == 2:
            ranges[wf["id"]] = [p for p in range(r[0], r[1] + 1) if p in pages]
            seen.add(wf["id"])
        else:
            logger.error(f"workflow {wf.get('id')} has no manifest pages; cannot assign (G1 hard bound)")
    first = min((pages_ for pages_ in ranges.values() if pages_), default=None, key=lambda v: v[0])
    ranges["_front_matter"] = [p for p in pages if first and p < first[0]]
    return ranges


def _log_banner_mismatch(workflows, pages_data, wid):
    ev = [pg for pg, _, w in _banner_events(workflows, pages_data) if w == wid]
    wf = next((w for w in workflows if w["id"] == wid), {})
    r = wf.get("pages") or []
    if ev and r and not r[0] <= ev[0] <= r[1]:
        logger.warning(f"banner for {wid} at p{ev[0]} outside manifest pages {r} (manifest wins, G1)")


def _stop_marker_page(pages_data, stop_markers, after_page=None):
    """First page on/after `after_page` (last clinical page) containing a stop
    marker. Front-matter/TOC mentions of the same words are ignored: clinical
    content ends only after the last manifest workflow page."""
    ms = [_norm(m).upper() for m in (stop_markers or []) if str(m).strip()]
    if not ms:
        return None
    for pg, line in _iter_lines(pages_data):
        if after_page is not None and pg <= after_page:
            continue
        t = _norm(line["text"]).upper()
        if any(m in t for m in ms):
            return pg
    return None


def manifest_owner(pages_map, page):
    for wid, r in (pages_map or {}).items():
        if r and len(r) == 2 and r[0] <= page <= r[1]:
            return wid
    return None


def detect_section_type(line_text, font_size, is_bold) -> Optional[str]:
    return is_header_line(line_text, font_size, is_bold, _line_is_all_caps(line_text))


def sectionize_document(doc_id, workflows, pages_data, pdf_path: str = "", stop_markers=None) -> List[Section]:
    """Banner-driven sectionizing: a section never crosses a workflow
    boundary; banner lines are kept as the new workflow's opening lines."""
    wf_name = {wf["id"]: wf.get("title_regex", wf["id"]) for wf in workflows}
    bounds = {wf["id"]: wf["pages"] for wf in workflows}
    _last_clin = max((r[1] for r in bounds.values() if r and len(r) == 2), default=None)
    stop_page = _stop_marker_page(pages_data, stop_markers or _STOP_MARKERS, after_page=_last_clin)
    sections: List[Section] = []
    cur: Optional[Dict[str, Any]] = None

    def open_wf(wid, pg):
        return {
            "wf": wid,
            "name": wf_name.get(wid, wid),
            "start": pg,
            "last": pg,
            "type": "general",
            "title": "",
            "lines": [],
            "lp": [],
        }

    def close():
        nonlocal cur
        if cur and cur["lines"]:
            lp = cur.get("lp", [])
            sections.append(
                Section(
                    doc_id=doc_id,
                    workflow_id=cur["wf"],
                    workflow_name=cur["name"],
                    page_start=cur["start"],
                    page_end=max(cur["last"], cur["start"]),
                    section_type=cur["type"],
                    title=cur["title"],
                    text="\n".join(cur["lines"]),
                    pages=sorted({p for p, _ in lp}),
                    lines_with_pages=[[p, tx] for p, tx in lp],
                )
            )
        cur = None

    for pg, line in _iter_lines(pages_data):
        if stop_page is not None and pg >= stop_page:
            break
        owner = manifest_owner(bounds, pg)
        if owner is None:
            if cur is not None:
                close()
            continue
        if cur is None or cur["wf"] != owner:
            close()
            cur = open_wf(owner, pg)
        elif cur is None:
            continue
        detected = detect_section_type(line["text"], line.get("font_size", 10.0), line.get("is_bold", False))
        if detected:
            wf_id, wf_nm = cur["wf"], cur["name"]
            close()
            cur = {
                "wf": wf_id,
                "name": wf_nm,
                "start": pg,
                "last": pg,
                "type": detected,
                "title": _norm(line["text"]).rstrip(":?"),
                "lines": [line["text"]],
                "lp": [[pg, line["text"]]],
            }
        else:
            cur["lines"].append(line["text"])
            cur["lp"].append([pg, line["text"]])
            cur["last"] = pg
    close()
    return sections


def merge_sections_into_chunks(sections, min_words=150, max_words=350):
    """G1/V16: merge adjacent small sections of one workflow into 150-350 word
    chunks (never across workflows). Each chunk keeps pages[] and a per-line
    page map. Trailing remainders below min_words attach to the prior chunk."""
    out = []
    by_wf: Dict[str, List[Section]] = {}
    for s in sections:
        if s.workflow_id != "_front_matter":
            by_wf.setdefault(s.workflow_id, []).append(s)
    for wid, secs in by_wf.items():
        groups, cur = [], []
        cur_words = 0
        for s in secs:
            w = len(s.text.split())
            if cur and cur_words + w > max_words:
                groups.append(cur)
                cur, cur_words = [], 0
            cur.append(s)
            cur_words += w
            if cur_words >= min_words:
                groups.append(cur)
                cur, cur_words = [], 0
        if cur:
            if groups and sum(len(s.text.split()) for s in cur) < min_words:
                groups[-1].extend(cur)
            else:
                groups.append(cur)
        for g in groups:
            lp = [row for s in g for row in (s.lines_with_pages or [])]
            txt = "\n".join(s.text for s in g)
            pages = sorted({int(p) for p, _ in lp}) or sorted({p for s in g for p in s.pages})
            first = g[0]
            out.append(
                Section(
                    doc_id=first.doc_id,
                    workflow_id=wid,
                    workflow_name=first.workflow_name,
                    page_start=pages[0] if pages else first.page_start,
                    page_end=pages[-1] if pages else first.page_end,
                    section_type=first.section_type,
                    title=first.title,
                    text=txt,
                    pages=pages,
                    lines_with_pages=lp,
                    flow_json=next((s.flow_json for s in g if s.flow_json), None),
                )
            )
    return out


def create_chunks(sections, pages_data, chunk_size: int = 350, overlap: int = 50) -> List[Chunk]:
    """Boundary-aware chunking from each section's own text, with per-word
    page membership; chunks spanning a page break record ``pages=[...]``.
    A section's flow_json page(s) yield an extra flowchart chunk attributed
    to that section's workflow."""
    page_lines: Dict[int, List[str]] = {}
    for pg, line in _iter_lines(pages_data):
        page_lines.setdefault(pg, []).append(line["text"])
    chunks: List[Chunk] = []
    seen: set = set()

    def emit(sec, text, pages_seq, start_page, stype, title, flow=None):
        n = sum(1 for c in chunks if c.page == start_page and c.workflow_id == sec.workflow_id)
        cid = f"{sec.doc_id}|{sec.workflow_id}|p{start_page}|{n}"
        while cid in seen:
            n += 1
            cid = f"{sec.doc_id}|{sec.workflow_id}|p{start_page}|{n}"
        seen.add(cid)
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=sec.doc_id,
                workflow_id=sec.workflow_id,
                page=start_page,
                pages=sorted(set(pages_seq)) or [start_page],
                section_type=stype,
                section_title=title,
                text=text,
                flow_json=flow,
            )
        )

    for sec in sections:
        if sec.workflow_id == "_front_matter":
            continue
        word_pages: List[Tuple[str, int]] = []
        if sec.lines_with_pages:
            # Exact per-line provenance recorded at sectionize time.
            for pg, ln in sec.lines_with_pages:
                word_pages += [(w, int(pg)) for w in str(ln).split()]
        else:
            # Safe fallback for hand-built/legacy sections: replay lines
            # against page texts; unmatched lines fall back to start page.
            sec_lines = sec.text.split("\n")
            idx = 0
            for pg in range(sec.page_start, sec.page_end + 1):
                for pline in page_lines.get(pg, []):
                    if idx < len(sec_lines) and _norm(pline) == _norm(sec_lines[idx]):
                        word_pages += [(w, pg) for w in sec_lines[idx].split()]
                        idx += 1
            if idx < len(sec_lines):
                for ln in sec_lines[idx:]:
                    word_pages += [(w, sec.page_start) for w in ln.split()]
            if not word_pages:
                word_pages = [(w, sec.page_start) for w in sec.text.split()]
        step = max(1, chunk_size - overlap)
        for i in range(0, len(word_pages), step):
            window = word_pages[i : i + chunk_size]
            if not window:
                break
            emit(sec, " ".join(w for w, _ in window), [p for _, p in window], window[0][1], sec.section_type, sec.title)
            if i + chunk_size >= len(word_pages):
                break
        # -- G1 merge pass is applied by merge_sections_into_chunks below --
        _ = chunk_size, overlap
        if sec.flow_json:
            # G2/V17: exactly ONE flowchart chunk per page, attributed to its
            # workflow (sec.workflow_id), text rendered IF..THEN from that
            # page's own boxes/arrows when available.
            from src.parsing.flowchart_vlm import render_flowchart_text as _render_flow

            _per_page = sec.flow_json.get("per_page") or {}
            flow_pages = sec.flow_json.get("_pages") or (sorted(_per_page.keys()) if _per_page else [sec.page_start])
            flow_text_all = sec.flow_json.get("text") or ""
            seen_fp = set()
            for fp in flow_pages:
                fp_i = int(fp)
                if fp_i in seen_fp:
                    continue
                seen_fp.add(fp_i)
                page_flow = _per_page.get(str(fp_i)) or _per_page.get(fp_i)
                if page_flow is not None:
                    ft = _render_flow(page_flow)
                    flow_payload = page_flow if isinstance(page_flow, dict) else {}
                else:
                    ft = flow_text_all
                    flow_payload = {k: v for k, v in sec.flow_json.items() if not k.startswith("_")}
                if ft:
                    emit(sec, ft, [fp_i], fp_i, "flowchart", sec.title, flow=flow_payload)
    return chunks
