import json
import sys

import yaml

from src.config import logger, settings
from src.parsing.flowchart_vlm import extract_flowchart_vlm, render_flowchart_text
from src.parsing.manifest_schema import validate_manifest
from src.parsing.pdf_triage import triage_pdf
from src.parsing.sectionizer import _stop_marker_page, create_chunks, merge_sections_into_chunks, sectionize_document, workflow_page_ranges
from src.parsing.text_layout import extract_document_text


def main():
    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.data_dir / "manifest.yaml"

    if not manifest_path.exists():
        logger.error(f"manifest.yaml not found at {manifest_path}")
        sys.exit(1)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    schema_errors = validate_manifest(manifest)
    if schema_errors:
        for err in schema_errors:
            logger.error(f"manifest schema error: {err}")
        sys.exit(1)

    documents = manifest.get("documents", [])
    if not documents:
        logger.warning("No documents found in manifest.yaml")
        sys.exit(1)

    triage_report = {}
    pdf_files = list(settings.raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No raw PDFs found in data/raw/")
        sys.exit(1)

    import fitz

    any_missing_workflow = False

    for doc_meta in documents:
        doc_id = doc_meta["id"]
        workflows = doc_meta.get("workflows", [])
        pdf_path = settings.raw_dir / f"{doc_id}.pdf"

        if not pdf_path.exists():
            logger.warning(f"PDF not found for {doc_id} at {pdf_path}")
            any_missing_workflow = True
            continue

        logger.info(f"Triaging and processing document: {doc_id}")
        triage_pages = triage_pdf(pdf_path)
        triage_report[doc_id] = triage_pages

        pages_data = extract_document_text(pdf_path)

        # VLM processing on flowchart_or_image / scanned pages
        doc = fitz.open(pdf_path)
        vlm_pages = []
        page_flow_map = {}
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            page_triage = triage_pages[p_idx] if p_idx < len(triage_pages) else {}
            p_num = p_idx + 1
            if page_triage.get("page_type") in ["text_plus_flowchart", "image_only"]:
                v_obj = extract_flowchart_vlm(page, doc_id, p_num)
                if v_obj.needs_vlm:
                    vlm_pages.append(p_num)
                else:
                    page_flow_map[p_num] = v_obj.model_dump()
        doc.close()

        stop_markers = doc_meta.get("stop_markers", [])
        sections = sectionize_document(doc_id, workflows, pages_data, str(pdf_path), stop_markers=stop_markers)
        sections = merge_sections_into_chunks(sections)  # G1/V16: 150-350 word chunks, one workflow only
        _last_clin = max((w["pages"][1] for w in workflows if w.get("pages")), default=None)
        stop_page = _stop_marker_page(pages_data, stop_markers, after_page=_last_clin)

        # Attach each page's VLM result to the section (and hence workflow)
        # that owns the page; never to a synthetic "flowchart" workflow.
        for p_num, f_json in page_flow_map.items():
            if stop_page is not None and p_num >= stop_page:
                logger.warning(f"dropping VLM result for back-matter page {doc_id} p{p_num} (stop_page={stop_page})")
                continue
            owner = next(
                (s for s in sections if s.workflow_id != "_front_matter" and s.page_start <= p_num <= s.page_end), None
            )
            if owner is None:
                logger.warning(f"VLM result for {doc_id} p{p_num} has no owning section; dropping")
                continue
            full_text = render_flowchart_text(f_json)
            if owner.flow_json is None:
                owner.flow_json = {"boxes": [], "arrows": [], "summary": "", "text": "", "_pages": [], "per_page": {}}
            owner.flow_json["boxes"].extend(f_json.get("boxes", []))
            owner.flow_json["arrows"].extend(f_json.get("arrows", []))
            owner.flow_json["_pages"].append(p_num)
            owner.flow_json.setdefault("per_page", {})[str(p_num)] = f_json
            owner.flow_json["text"] = (owner.flow_json["text"] + "\n" + full_text).strip()
            if f_json.get("summary"):
                owner.flow_json["summary"] = (owner.flow_json.get("summary", "") + " " + f_json["summary"]).strip()

        chunks = create_chunks(sections, pages_data)

        # Check which workflows have at least one section
        found_workflow_ids = {s.workflow_id for s in sections}
        missing_workflows = [wf["id"] for wf in workflows if wf["id"] not in found_workflow_ids]
        if missing_workflows:
            logger.error(f"Document {doc_id} missing workflows with 0 sections: {missing_workflows}")
            any_missing_workflow = True

        output_data = {
            "doc_id": doc_id,
            "specialty": doc_meta.get("specialty"),
            "manifest": {
                k: doc_meta.get(k) for k in ("id", "specialty", "volume", "edition_year", "retrieved_on", "url")
            },
            "workflows": workflows,
            "workflow_page_ranges": {k: v for k, v in workflow_page_ranges(workflows, pages_data).items()},
            "stop_markers": stop_markers,
            "stop_page": stop_page,
            "needs_vlm_pages": [p for p in vlm_pages if stop_page is None or p < stop_page],
            "flowchart_pages": sorted(page_flow_map.keys()),
            "missing_workflows": missing_workflows,
            "sections": [s.model_dump() for s in sections],
            "chunks": [c.model_dump() for c in chunks],
        }

        out_json = settings.parsed_dir / f"{doc_id}.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)

        report_path = settings.parsed_dir / f"{doc_id}_parse_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# Parse Report: {doc_meta.get('specialty')} (`{doc_id}`)\n\n")
            f.write(f"- **Total Pages:** {len(pages_data)}\n")
            f.write(f"- **Workflows Manifest Count:** {len(workflows)}\n")
            f.write(f"- **Workflows Found (>=1 section):** {len(found_workflow_ids - {'_front_matter'})}\n")
            f.write(f"- **Missing Workflows:** {missing_workflows if missing_workflows else 'None'}\n")
            f.write(f"- **Total Sections:** {len(sections)}\n")
            f.write(f"- **Total Chunks:** {len(chunks)}\n")
            f.write(f"- **Pages Needing VLM:** {vlm_pages if vlm_pages else 'None'}\n\n")
            f.write("## Workflows\n")
            for wf in workflows:
                wf_id = wf.get("id")
                wf_regex = wf.get("title_regex")
                wf_secs = [s for s in sections if s.workflow_id == wf_id]
                page_start = wf_secs[0].page_start if wf_secs else "N/A"
                page_end = wf_secs[-1].page_end if wf_secs else "N/A"
                status = "FOUND" if wf_secs else "MISSING"
                f.write(
                    f"- [{status}] **Workflow ID:** `{wf_id}` (Regex: `{wf_regex}`) | Pages: {page_start}-{page_end} | Sections: {len(wf_secs)}\n"
                )

        logger.info(f"Saved parsed JSON and parse report for {doc_id}")

    # Save triage report
    triage_path = settings.parsed_dir / "triage_report.json"
    with open(triage_path, "w", encoding="utf-8") as f:
        json.dump(triage_report, f, indent=2)

    if any_missing_workflow:
        logger.error("Parsing failed: some manifest workflows have 0 sections.")
        sys.exit(1)


if __name__ == "__main__":
    main()
