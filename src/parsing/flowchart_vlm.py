"""VLM flowchart extraction with complete, page-preserving text output.

The rendered text is the *only* chunk text allowed to represent a flowchart
page downstream: it contains every box label, every arrow (source -> target
with its condition where present), and the page summary, in reading order.
It is attached to the chunk/section of the workflow that owns the page, so
provenance (doc, workflow, page) stays correct.
"""

import base64
import hashlib
import json
from typing import Any, List, Optional

import fitz
from pydantic import BaseModel, Field

from src.config import logger, settings
from src.llm import complete_json


class FlowchartBox(BaseModel):
    id: str
    label: str
    box_type: str = "process"
    care_level: Optional[str] = None


class FlowchartArrow(BaseModel):
    source: str
    target: str
    condition: Optional[str] = None
    label: Optional[str] = None


class FlowchartJSON(BaseModel):
    boxes: List[FlowchartBox] = Field(default_factory=list)
    arrows: List[FlowchartArrow] = Field(default_factory=list)
    summary: Optional[str] = None
    needs_vlm: bool = False


def _box_label(boxes, bid):
    for b in boxes:
        if b.id == bid:
            return b
    return None


def render_flowchart_text(flow: Any) -> str:
    """Render as IF <condition> THEN <action> [care level] lines (G2/V17),
    plus summary. Each arrow yields one grounded line; care level from the
    target box (else source box)."""
    if flow is None:
        return ""
    if isinstance(flow, dict):
        try:
            flow = FlowchartJSON(**flow)
        except Exception:
            return str(flow.get("summary") or "")
    lines: List[str] = []
    if flow.summary:
        lines.append(f"Flowchart summary: {flow.summary}")
    for arrow in flow.arrows:
        cond = (arrow.condition or arrow.label or "").strip()
        tgt = _box_label(flow.boxes, arrow.target)
        src = _box_label(flow.boxes, arrow.source)
        action = tgt.label if tgt else arrow.target
        lvl = (tgt.care_level if tgt and tgt.care_level else (src.care_level if src else None)) or ""
        lvl_txt = f" [{lvl}]" if lvl else ""
        if cond:
            lines.append(f"IF {cond} THEN {action}{lvl_txt}")
        else:
            lines.append(f"THEN {action}{lvl_txt}")
    if not flow.arrows:
        for box in flow.boxes:
            lvl = f" [{box.care_level}]" if box.care_level else ""
            lines.append(f"THEN {box.label}{lvl}")
    return "\n".join(lines).strip()


def rasterize_page(page: fitz.Page, dpi: int = 170) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


def extract_flowchart_vlm(page: fitz.Page, doc_id: str, page_num: int) -> FlowchartJSON:
    cache_dir = settings.data_dir / "cache" / "llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pix_bytes = rasterize_page(page)
    page_hash = hashlib.sha256(pix_bytes).hexdigest()
    cache_file = cache_dir / f"{doc_id}_p{page_num}_{page_hash[:10]}.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return FlowchartJSON(**json.load(f))
        except Exception as e:
            logger.warning(f"Unreadable VLM cache {cache_file}: {e}")
    if not settings.llm_model or not settings.llm_api_key:
        logger.warning(f"VLM skipped for {doc_id} p.{page_num}: LLM model/key missing; needs_vlm=True")
        return FlowchartJSON(needs_vlm=True, summary="VLM required but LLM model/key not configured.")
    try:
        image_block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(pix_bytes).decode("utf-8"),
            },
        }
        prompt = (
            "Extract this clinical flowchart. Return JSON: boxes[{id,label,box_type,"
            "care_level}], arrows[{source,target,condition,label}], summary. "
            "Include EVERY box label verbatim and every arrow with its condition text."
        )
        system = "You are a clinical flowchart parser extracting structured JSON."
        result_data = complete_json(system, prompt, FlowchartJSON, images=[image_block])
        result_data["needs_vlm"] = False
        result = FlowchartJSON(**result_data)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2)
        return result
    except Exception as e:
        logger.warning(f"VLM call failed for {doc_id} p.{page_num}: {e}; needs_vlm=True")
        return FlowchartJSON(needs_vlm=True, summary=f"VLM failed: {e}")
