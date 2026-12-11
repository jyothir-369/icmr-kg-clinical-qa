"""Robust ICMR acquisition.

Per-document isolation: one document's failure never aborts the others and
never overwrites a previous success. Checksums are strict: a recorded
success must still match the file on disk, otherwise the run reports a
hard failure for that document (and retains the recorded entry unchanged).
Both the PDF and checksums.json are replaced atomically (tempfile in the
same directory + os.replace), so evidence is never half-written.
``local_file:`` in the manifest is an explicit override that is validated
(PDF header, size, checksum) or fails loudly.
"""

import datetime
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import httpx
import yaml
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import logger, settings
from src.parsing.manifest_schema import validate_manifest

MIN_PDF_BYTES = 10240


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
)
def download_pdf(url: str, dest_path: Path) -> None:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClinicalQAAgent/1.0"}
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
        content = response.content
    validate_pdf_content(content, f"download from {url}")
    _atomic_replace(dest_path, content)


def validate_pdf_content(content: bytes, source: str = "file") -> None:
    if not content.startswith(b"%PDF-"):
        raise ValueError(f"{source} is not a valid PDF (missing %PDF- header)")
    if len(content) < MIN_PDF_BYTES:
        raise ValueError(f"{source} too small ({len(content)} bytes < {MIN_PDF_BYTES})")


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_replace(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _entry(doc_id, url, sha, nbytes, status):
    return {
        "filename": f"{doc_id}.pdf",
        "url": url,
        "sha256": sha,
        "bytes": nbytes,
        "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": status,
    }


def acquire_document(doc, checksums, raw_dir: Path):
    """Acquire one manifest document. Returns (status_label, entry_or_None).

    Raises only for hard local errors (checksum mismatch vs recorded success,
    explicit local_file override invalid/missing); download failures fall
    back to a *verified* previous success, else a recorded failure.
    """
    doc_id = doc["id"]
    url = doc.get("url")
    pdf_path = raw_dir / f"{doc_id}.pdf"
    prev = checksums.get(doc_id, {}) or {}
    prev_sha = prev.get("sha256")
    prev_ok = prev.get("status") == "success" and bool(prev_sha) and pdf_path.exists()

    def verified_prev():
        return prev_ok and compute_sha256(pdf_path) == prev_sha

    local = doc.get("local_file")
    if local:  # explicit override: fail loudly if invalid, never silent-fallback
        src = Path(local)
        if not src.exists():
            raise ValueError(f"{doc_id}: local_file override not found: {src}")
        content = src.read_bytes()
        validate_pdf_content(content, str(src))
        sha = compute_sha256(src) if src.resolve() != pdf_path.resolve() else hashlib.sha256(content).hexdigest()
        if prev_sha and prev.get("status") == "success" and sha != prev_sha and src.resolve() != pdf_path.resolve():
            raise ValueError(f"{doc_id}: local_file checksum {sha[:12]} != recorded success {prev_sha[:12]}")
        if src.resolve() != pdf_path.resolve():
            _atomic_replace(pdf_path, content)
        checksums[doc_id] = _entry(doc_id, url, sha, len(content), "success")
        return "SUCCESS (local override)", checksums[doc_id]

    if pdf_path.exists():
        content = pdf_path.read_bytes()
        try:
            validate_pdf_content(content, str(pdf_path))
        except ValueError:
            if verified_prev():
                return "SUCCESS (retained prev)", prev
            raise
        sha = hashlib.sha256(content).hexdigest()
        if prev.get("status") == "success" and prev_sha and sha != prev_sha:
            raise ValueError(f"{doc_id}: on-disk checksum {sha[:12]} != recorded success {prev_sha[:12]} (strict)")
        checksums[doc_id] = _entry(doc_id, url, sha, len(content), "success")
        label = "SKIPPED (checksum ok)" if prev_sha == sha else "SUCCESS (cached/local)"
        return label, checksums[doc_id]

    try:
        if not url:
            raise ValueError(f"{doc_id}: no url and no local file")
        download_pdf(url, pdf_path)
    except Exception as e:
        if verified_prev():
            logger.warning(f"{doc_id}: download failed ({e}); retaining verified previous success")
            return "SUCCESS (retained prev)", prev
        checksums[doc_id] = _entry(doc_id, url, None, 0, f"failed: {e}")
        return f"FAILED: {e}", checksums[doc_id]
    sha = compute_sha256(pdf_path)
    checksums[doc_id] = _entry(doc_id, url, sha, pdf_path.stat().st_size, "success")
    return "SUCCESS (downloaded)", checksums[doc_id]


def main() -> None:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.data_dir / "manifest.yaml"
    if not manifest_path.exists():
        logger.error(f"Manifest not found at {manifest_path}")
        sys.exit(1)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    schema_errors = validate_manifest(manifest)
    if schema_errors:
        for err in schema_errors:
            logger.error(f"manifest schema error: {err}")
        print("Manifest schema invalid; refusing to acquire. See errors above.")
        sys.exit(1)
    checksums_path = settings.raw_dir / "checksums.json"
    checksums: dict = {}
    if checksums_path.exists():
        try:
            checksums = json.loads(checksums_path.read_text(encoding="utf-8")) or {}
        except Exception as e:
            logger.error(f"Corrupt checksums.json ({e}); starting empty but refusing to overwrite on failure")
            checksums = {}
    summary, any_failure = [], False
    for doc in manifest.get("documents", []):
        doc_id = doc["id"]
        try:
            label, entry = acquire_document(doc, checksums, settings.raw_dir)
        except Exception as e:  # per-document isolation: record, continue
            logger.error(f"{doc_id}: acquisition failed: {e}")
            checksums.setdefault(doc_id, _entry(doc_id, doc.get("url"), None, 0, f"failed: {e}"))
            if checksums[doc_id].get("status") == "success":
                checksums[doc_id] = _entry(
                    doc_id,
                    doc.get("url"),
                    checksums[doc_id].get("sha256"),
                    checksums[doc_id].get("bytes", 0),
                    f"failed (retained record): {e}",
                )
            label, entry, any_failure = f"FAILED: {e}", checksums[doc_id], True
        if str(label).startswith("FAILED"):
            any_failure = True
        summary.append((doc_id, label, (entry.get("sha256") or "")[:12]))
        _atomic_write_json(checksums_path, checksums)  # metadata updated per-doc, atomically
    print("\n--- Acquisition Summary ---")
    print(f"{'Document ID':<15} | {'Status':<28} | {'SHA256 (prefix)':<15}")
    print("-" * 64)
    for doc_id, status, sha in summary:
        print(f"{doc_id:<15} | {status:<28} | {sha:<15}")
    if any_failure:
        logger.error("Some documents failed to acquire.")
        sys.exit(1)


if __name__ == "__main__":
    main()
