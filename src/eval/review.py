"""G5/W2: strict human-review validator (>=90% human_verified)."""
from __future__ import annotations
from pydantic import BaseModel

class ReviewResult(BaseModel):
    total: int
    valid_count: int
    threshold: int
    passed: bool
    per_item: list
    invalid_reasons: list

def _valid_review(r: dict, gold_version: str, gold_sha256: str) -> tuple:
    v = r.get("review_verdict") or r.get("human_verdict") or ""
    if r.get("review_status") != "human_verified":
        return False, "not human_verified"
    if not str(r.get("reviewer") or "").strip():
        return False, "missing reviewer"
    if not str(r.get("reviewed_at") or r.get("review_timestamp") or "").strip():
        return False, "missing reviewed_at timestamp"
    if not str(v).strip():
        return False, "missing human verdict"
    rv = r.get("reviewed_gold_version")
    if rv is not None and str(rv) != gold_version:
        return False, f"review version {rv!r} != gold {gold_version!r}"
    rh = r.get("reviewed_gold_sha256")
    if rh is not None and str(rh).lower() != gold_sha256.lower():
        return False, "review sha256 mismatch"
    prov = r.get("provenance") or {}
    if prov.get("method") and "agent" in str(prov["method"]).lower() \
            and r.get("reviewer_source") == "agent":
        return False, "agent self-review"
    return True, ""
def validate_reviews(rows: list, gold_version: str = "",
                     gold_sha256: str = "", threshold_pct: float = 0.90) -> ReviewResult:
    per_item, reasons = [], []
    seen = set()
    for r in rows:
        rid = r.get("id")
        ok, why = _valid_review(r, gold_version, gold_sha256)
        if rid in seen:
            ok, why = False, "duplicate id"
        seen.add(rid)
        per_item.append({"id": rid, "valid": ok, "reason": why})
        if not ok: reasons.append(f"{rid}: {why}")
    valid = sum(1 for p in per_item if p["valid"])
    total = len(rows)
    import math
    need = math.ceil(threshold_pct * total) if total else 0
    # spec: for 53 items minimum is 48 (=ceil(0.9*53)=48)
    return ReviewResult(total=total, valid_count=valid, threshold=need,
        passed=total > 0 and valid >= need, per_item=per_item,
        invalid_reasons=reasons)

def authorship_satisfied(rows: list, lock_authorship: str = "") -> tuple:
    """Authorship is SEPARATE from verification. Reviewing an agent set
    does not establish user authorship."""
    if lock_authorship in ("user_authored", "human_authored"):
        return True, f"lock authorship={lock_authorship}"
    flagged = sum(1 for r in rows
        if str((r.get("provenance") or {}).get("authored_by") or
               r.get("authored_by") or "").lower() in
               ("user", "human", "reviewer"))
    if rows and flagged == len(rows):
        return True, "all items authored_by=user/human"
    return False, ("gold is agent-authored (lock/provenance); human "
        "verification does not establish user authorship")
