"""Column-aware PDF text extraction.

Reading order is computed with a recursive XY-cut over *line* boxes (not
whole pymupdf blocks): a vertical gutter that no line crosses splits the page
into columns which are read left-to-right; inside a column lines are read
top-to-bottom; lines that span the full width (titles, banners, references)
break the page into horizontal bands so they are not swallowed by a column.

Every returned block keeps its per-line geometry and typography (font size,
boldness, font names) so the sectionizer can make strict header decisions.
A block is a former pymupdf block, or a maximal run of consecutive lines in
the same column/band belonging to the same source block.
"""

from typing import Any, Dict, List

_MIN_GUTTER = 12.0  # pt; vertical white gap that separates columns
_MIN_BAND_GAP = 8.0  # pt; horizontal white gap that separates bands


def _line_records(page) -> List[Dict[str, Any]]:
    """Flatten a page into line records with geometry and typography."""
    doc = page.get_text("dict")
    lines: List[Dict[str, Any]] = []
    for b_idx, block in enumerate(doc.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            parts, max_size, bold, fonts = [], 0.0, False, set()
            for span in line.get("spans", []):
                parts.append(span.get("text", ""))
                max_size = max(max_size, float(span.get("size", 0.0) or 0.0))
                fonts.add(span.get("font", ""))
                if (
                    (span.get("flags", 0) & 2)
                    or "bold" in span.get("font", "").lower()
                    or "extrabol" in span.get("font", "").lower()
                    or "black" in span.get("font", "").lower()
                ):
                    bold = True
            text = "".join(parts).strip()
            x0, y0, x1, y1 = line.get("bbox", (0, 0, 0, 0))
            if text:
                lines.append(
                    {
                        "text": text,
                        "x0": float(x0),
                        "y0": float(y0),
                        "x1": float(x1),
                        "y1": float(y1),
                        "font_size": max_size,
                        "is_bold": bold,
                        "fonts": sorted(fonts),
                        "src_block": b_idx,
                    }
                )
    return lines


def _widest_vertical_gutter(lines: List[Dict[str, Any]]):
    """Return (left, right) x-interval of the widest empty vertical strip."""
    events = sorted({round(l["x0"], 1) for l in lines} | {round(l["x1"], 1) for l in lines})
    best, best_w = None, _MIN_GUTTER
    for a, b in zip(events, events[1:]):
        if b - a <= best_w:
            continue
        mid = (a + b) / 2.0
        if not any(l["x0"] < mid < l["x1"] for l in lines):
            best, best_w = (a, b), b - a
    return best


def _xy_cut_order(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recursive XY-cut: widest vertical gutter first, then horizontal bands."""
    if len(lines) <= 1:
        return list(lines)
    gutter = _widest_vertical_gutter(lines)
    if gutter is not None:
        mid = sum(gutter) / 2.0
        left = [l for l in lines if l["x1"] <= mid]
        right = [l for l in lines if l["x0"] >= mid]
        if left and right and len(left) + len(right) == len(lines):
            return _xy_cut_order(left) + _xy_cut_order(right)
    # Horizontal bands separated by the largest empty horizontal strip.
    ys = sorted({(round(l["y0"], 1), round(l["y1"], 1)) for l in lines})
    best, best_h = None, _MIN_BAND_GAP
    occupied = [(l["y0"], l["y1"]) for l in lines]
    for (_, y1a), (y0b, _) in zip(ys, ys[1:]):
        gap_top, gap_bot = y1a, y0b
        if gap_bot - gap_top <= best_h:
            continue
        if not any(y0 < gap_bot and y1 > gap_top for y0, y1 in occupied):
            best, best_h = (gap_top, gap_bot), gap_bot - gap_top
    if best is not None:
        mid = sum(best) / 2.0
        top = [l for l in lines if l["y1"] <= mid]
        bottom = [l for l in lines if l["y0"] >= mid]
        if top and bottom and len(top) + len(bottom) == len(lines):
            return _xy_cut_order(top) + _xy_cut_order(bottom)
    return sorted(lines, key=lambda l: (round(l["y0"] / 4.0), l["x0"], l["y0"]))


def extract_page_layout(page) -> List[Dict[str, Any]]:
    """Return blocks in genuine column-aware reading order."""
    ordered = _xy_cut_order(_line_records(page))
    blocks: List[Dict[str, Any]] = []
    for line in ordered:
        if blocks and blocks[-1]["src_block"] == line["src_block"] and abs(blocks[-1]["_last_y1"] - line["y0"]) < 24.0:
            b = blocks[-1]
            b["text"] += "\n" + line["text"]
            b["x0"], b["y0"] = min(b["x0"], line["x0"]), min(b["y0"], line["y0"])
            b["x1"], b["y1"] = max(b["x1"], line["x1"]), max(b["y1"], line["y1"])
            b["font_size"] = max(b["font_size"], line["font_size"])
            b["lines"].append(line)
            b["_last_y1"] = line["y1"]
        else:
            blocks.append(
                {
                    "x0": line["x0"],
                    "y0": line["y0"],
                    "x1": line["x1"],
                    "y1": line["y1"],
                    "text": line["text"],
                    "font_size": line["font_size"],
                    "is_bold": line["is_bold"],
                    "fonts": list(line["fonts"]),
                    "src_block": line["src_block"],
                    "lines": [line],
                    "_last_y1": line["y1"],
                }
            )
    for b in blocks:
        del b["_last_y1"]
    return blocks


def extract_document_text(pdf_path) -> List[Dict[str, Any]]:
    import fitz

    doc = fitz.open(pdf_path)
    try:
        return [{"page": n + 1, "blocks": extract_page_layout(doc[n])} for n in range(len(doc))]
    finally:
        doc.close()
