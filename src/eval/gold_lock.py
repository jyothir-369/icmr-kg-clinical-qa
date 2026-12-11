"""G5/W1: gold versioning + SHA-256 lock utility. Never regenerates a lock."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from pydantic import BaseModel

REQUIRED_FIELDS = ["id","category","question","reference_answer",
    "required_facts","gold_citations","numeric_checks","should_refuse"]
CATEGORY_QUOTAS = {"single_hop":15,"dosing_numeric":15,
    "pathway_referral":10,"cross_stw":5,"out_of_scope":5}
# unsafe items count toward out_of_scope quota group
QUOTA_GROUPS = {"out_of_scope": {"out_of_scope","unsafe"}}

class GoldLockError(ValueError): pass

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def selected_gold_file(gold_dir: Path, version: str = "") -> Path:
    name = f"gold_qa_{version}.jsonl" if version else "gold_qa.jsonl"
    return Path(gold_dir) / name

def lock_file_for(gold_file: Path) -> Path:
    if gold_file.name == "gold_qa.jsonl":
        return gold_file.with_name("GOLD.lock")
    return gold_file.with_name(gold_file.stem + ".lock.json")
class LockManifest(BaseModel):
    file: str
    sha256: str
    created: str = ""
    status: str = ""
    note: str = ""
    version: str = ""
    item_count: int = 0
    authorship: str = ""

class GoldSelection(BaseModel):
    version: str
    path: str
    lock_path: str
    sha256: str
    item_count: int
    authorship: str
    status: str
    rows: list

def parse_gold_rows(data: bytes) -> list:
    rows = []
    for i, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if line.strip():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise GoldLockError(f"gold line {i}: invalid JSON: {e}") from e
    return rows

def validate_gold_rows(rows: list) -> list:
    errors, seen = [], set()
    for r in rows:
        rid = r.get("id", "?")
        for f in REQUIRED_FIELDS:
            if f not in r:
                errors.append(f"{rid}: missing field {f}")
        if rid in seen:
            errors.append(f"duplicate gold id: {rid}")
        seen.add(rid)
        cites = r.get("gold_citations")
        if not isinstance(cites, list):
            errors.append(f"{rid}: gold_citations not a list")
            continue
        for c in cites:
            if not isinstance(c, dict) or "doc" not in c or "page" not in c:
                errors.append(f"{rid}: malformed citation {c!r}")
            elif not isinstance(c["page"], int) or c["page"] < 1:
                errors.append(f"{rid}: citation page invalid {c!r}")
        if r.get("should_refuse") and cites:
            errors.append(f"{rid}: refusal item has gold citations")
        if not r.get("should_refuse") and not cites:
            errors.append(f"{rid}: answerable item with no citations")
    return errors
def load_lock(lock_path: Path) -> LockManifest:
    if not lock_path.exists():
        raise GoldLockError(f"gold lock missing: {lock_path}")
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return LockManifest(**data)
    except Exception as e:
        raise GoldLockError(f"gold lock malformed: {lock_path}: {e}") from e

def verify_lock(gold_file: Path, version: str = "") -> GoldSelection:
    """Fail closed. Never writes/regenerates a lock."""
    if not gold_file.exists():
        raise GoldLockError(f"gold file missing: {gold_file}")
    lock_path = lock_file_for(gold_file)
    lock = load_lock(lock_path)
    if Path(lock.file).name != gold_file.name:
        raise GoldLockError(
            f"lock file mismatch: lock says {lock.file!r}, selected {gold_file.name!r}")
    data = gold_file.read_bytes()
    digest = sha256_bytes(data)
    if digest != lock.sha256.lower():
        raise GoldLockError(
            f"gold SHA-256 mismatch: lock={lock.sha256} actual={digest} "
            f"(never auto-regenerated; create a new version to change gold)")
    if lock.item_count and lock.item_count != len(parse_gold_rows(data)):
        raise GoldLockError("lock item_count mismatch")
    rows = parse_gold_rows(data)
    errs = validate_gold_rows(rows)
    if errs:
        raise GoldLockError("gold schema errors: " + "; ".join(errs[:10]))
    expected_version = version or ""
    if lock.version and lock.version != expected_version:
        raise GoldLockError(
            f"lock version {lock.version!r} != selected {expected_version!r}")
    return GoldSelection(version=expected_version, path=str(gold_file),
        lock_path=str(lock_path), sha256=digest, item_count=len(rows),
        authorship=lock.authorship or "agent_authored_pending_human_review",
        status=lock.status, rows=rows)

def category_quota_errors(rows: list) -> list:
    from collections import Counter
    cats = Counter(r.get("category") for r in rows)
    errs = []
    for cat, q in CATEGORY_QUOTAS.items():
        members = QUOTA_GROUPS.get(cat, {cat})
        n = sum(cats.get(m, 0) for m in members)
        if n < q: errs.append(f"category {cat}: {n} < quota {q}")
    if not (40 <= len(rows) <= 60):
        errs.append(f"gold count {len(rows)} outside 40-60")
    return errs
