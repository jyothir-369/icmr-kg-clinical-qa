"""Strict manifest validation (Phase 1 / F1).

Shared by acquisition, parsing, and gate_f2 so a malformed manifest fails
loudly at the earliest stage instead of producing silently wrong parses.
"""

import re

_DOC_ID = re.compile(r"^[a-z0-9_]+$")
_WF_ID = re.compile(r"^[a-z0-9_]+$")


def validate_manifest(manifest) -> list:
    """Return a list of human-readable schema errors ([] means valid)."""
    if not isinstance(manifest, dict):
        return ["manifest root is not a mapping"]
    errors = []
    docs = manifest.get("documents")
    if not isinstance(docs, list) or not docs:
        return ["manifest.documents must be a non-empty list"]
    seen_doc = set()
    for d in docs:
        if not isinstance(d, dict):
            errors.append(f"document entry not a mapping: {d!r}")
            continue
        did = d.get("id", "")
        if not _DOC_ID.match(str(did)):
            errors.append(f"document id {did!r} must match {_DOC_ID.pattern}")
        if did in seen_doc:
            errors.append(f"duplicate document id {did!r}")
        seen_doc.add(did)
        if not str(d.get("specialty", "")).strip():
            errors.append(f"{did}: specialty is required")
        if not (str(d.get("url", "")).strip() or str(d.get("local_file", "")).strip()):
            errors.append(f"{did}: url or local_file is required")
        wfs = d.get("workflows")
        if not isinstance(wfs, list) or not wfs:
            errors.append(f"{did}: workflows must be a non-empty list")
            continue
        seen_wf = set()
        for wf in wfs:
            if not isinstance(wf, dict):
                errors.append(f"{did}: workflow entry not a mapping: {wf!r}")
                continue
            wid = wf.get("id", "")
            if not _WF_ID.match(str(wid)):
                errors.append(f"{did}: workflow id {wid!r} must match {_WF_ID.pattern}")
            if wid in seen_wf:
                errors.append(f"{did}: duplicate workflow id {wid!r}")
            seen_wf.add(wid)
            pat = wf.get("title_regex", "")
            if not str(pat).strip():
                errors.append(f"{did}/{wid}: title_regex is required")
            else:
                try:
                    re.compile(pat)
                except re.error as e:
                    errors.append(f"{did}/{wid}: title_regex does not compile: {e}")
            pages = wf.get("pages")
            if pages is None:
                errors.append(f"{did}/{wid}: pages is REQUIRED ([start,end] hard bound, G1/V3)")
            elif not (
                isinstance(pages, list)
                and len(pages) == 2
                and all(isinstance(p, int) and p >= 1 for p in pages)
                and pages[0] <= pages[1]
            ):
                errors.append(f"{did}/{wid}: pages must be [start,end] ints with 1<=start<=end, got {pages!r}")
            icd = wf.get("icd_codes", [])
            if not isinstance(icd, list) or not all(isinstance(c, str) and c for c in icd):
                errors.append(f"{did}/{wid}: icd_codes must be a list of non-empty strings")
        # G1/V3: optional per-document stop_markers (back-matter headings that
        # end clinical content; pages at/after the first one are dropped).
        sm = d.get("stop_markers", [])
        if not isinstance(sm, list) or not all(isinstance(s, str) and s.strip() for s in sm):
            errors.append(f"{did}: stop_markers must be a list of non-empty strings, got {sm!r}")
        # G1/V3: workflow page ranges must not overlap (no shared boundary page).
        ranges = [
            (w.get("id", "?"), w["pages"])
            for w in wfs
            if isinstance(w, dict) and isinstance(w.get("pages"), list) and len(w.get("pages") or []) == 2
        ]
        for i in range(len(ranges)):
            for j in range(i + 1, len(ranges)):
                (a, ra), (b, rb) = ranges[i], ranges[j]
                if ra[0] <= rb[1] and rb[0] <= ra[1]:
                    errors.append(f"{did}: workflow page ranges overlap: {a} {ra} vs {b} {rb}")
    return errors
