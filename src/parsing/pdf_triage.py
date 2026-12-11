import json
from pathlib import Path

import fitz

from src.config import logger, settings


def triage_pdf(pdf_path: Path) -> list:
    doc = fitz.open(pdf_path)
    page_reports = []

    page_rect = doc[0].rect if len(doc) > 0 else fitz.Rect(0, 0, 612, 792)
    total_page_area = page_rect.width * page_rect.height if page_rect.width and page_rect.height else 1.0

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        text_len = len(text.strip())

        image_list = page.get_images(full=True)
        image_area = 0.0
        for img in image_list:
            xref = img[0]
            try:
                rects = page.get_image_rects(xref)
                for r in rects:
                    image_area += r.width * r.height
            except Exception:
                pass
        image_area_ratio = min(1.0, image_area / total_page_area)

        drawings = page.get_drawings()
        drawing_count = len(drawings)

        # Drawing counts are meaningless on these PDFs (every page has
        # hundreds of decorative vector paths), so order by text/image first:
        # image-dominant or text-poor pages go to the VLM; text-rich pages
        # with images are mixed, never flowchart_or_image by drawings alone.
        # G1/V21 taxonomy: text | text_plus_flowchart | image_only.
        # Drawings alone never make a text-rich page image_only.
        if text_len >= 800:
            page_type = "text_plus_flowchart" if image_area_ratio > 0.1 else "text"
        elif text_len >= 200:
            page_type = "text_plus_flowchart" if image_area_ratio > 0.1 else "text"
        elif text_len < 50 and image_area_ratio > 0.5:
            page_type = "image_only"
        elif image_area_ratio > 0.2 or drawing_count > 10:
            page_type = "image_only"
        else:
            page_type = "text"

        page_reports.append(
            {
                "page": page_num + 1,
                "text_chars": text_len,
                "text_length": text_len,
                "image_area_ratio": round(image_area_ratio, 3),
                "drawing_count": drawing_count,
                "page_type": page_type,
            }
        )

    doc.close()
    return page_reports


def main():
    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    triage_report = {}

    pdf_files = list(settings.raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {settings.raw_dir}.")
        return

    for pdf_path in pdf_files:
        doc_id = pdf_path.stem
        logger.info(f"Triaging {pdf_path.name}...")
        try:
            reports = triage_pdf(pdf_path)
            triage_report[doc_id] = reports
        except Exception as e:
            logger.error(f"Error triaging {pdf_path.name}: {e}")
            triage_report[doc_id] = {"error": str(e)}

    report_path = settings.parsed_dir / "triage_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(triage_report, f, indent=2)
    logger.info(f"Triage report saved to {report_path}")


if __name__ == "__main__":
    main()
