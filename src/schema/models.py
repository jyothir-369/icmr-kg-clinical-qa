"""Pydantic ontology + fact schemas (Phase F3/F4).

Strict: every fact requires a non-empty source_quote and full Provenance.
Enums constrain controlled vocabularies. Extra fields are forbidden.
"""

import re
import unicodedata
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _non_blank(v: Any) -> Any:
    if isinstance(v, str) and not v.strip():
        raise ValueError("must be a non-empty string")
    return v.strip() if isinstance(v, str) else v


# ---- G2/V2 strict name/quote validators ---------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "with", "on", "at",
    "by", "is", "are", "be", "give", "given", "administer", "start", "continue",
    "patient", "patients", "should", "may", "can", "if", "when", "than", "more",
}
_TRAILING_PUNCT = ".;:,)"
_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?(?:\s*[-–/]\s*\d+(?:\.\d+)?)?$")


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("ﬂ", "fl").replace("ﬁ", "fi").replace("ﬀ", "ff")
    return re.sub(r"\s+", " ", s.lower()).strip()


def _valid_name(v: Any) -> Any:
    """Names: >=3 chars, no trailing punctuation, >=3 chars after strip."""
    if not isinstance(v, str):
        return v
    v = v.strip()
    if len(v) < 3:
        raise ValueError(f"name must be >=3 chars: {v!r}")
    if v[-1] in _TRAILING_PUNCT:
        raise ValueError(f"name must not end with punctuation: {v!r}")
    if any(c in v for c in (chr(0xFB02), chr(0xFB01), chr(0xFB00))):
        raise ValueError(f"name contains ligature OCR junk: {v!r}")
    _nw = _norm_text(v).split()
    if _nw and _nw[0] in STOPWORDS:
        raise ValueError(f"name must not start with a stopword: {v!r}")
    return v


def _valid_drug_name(v: Any) -> Any:
    v = _valid_name(v)
    if not isinstance(v, str):
        return v
    words = _norm_text(v).split()
    if not words or words[0] in STOPWORDS:
        raise ValueError(f"drug_name must not start with a stopword: {v!r}")
    if len(words) > 4:
        raise ValueError(f"drug_name must be <=4 words: {v!r}")
    return v


def _check_quote_tokens(quote: str, allow_single_word: bool = False) -> None:
    toks = [t for t in re.split(r"\s+", (quote or "").strip()) if t]
    if allow_single_word and len(toks) == 1:
        return
    if len(toks) < 3:
        raise ValueError(f"source_quote must have >=3 tokens (got {len(toks)}): {quote!r}")


class CareLevel(str, Enum):
    primary = "primary"
    secondary = "secondary"
    tertiary = "tertiary"


class InvestigationType(str, Enum):
    lab = "lab"
    imaging = "imaging"
    bedside = "bedside"
    other = "other"


class TreatmentType(str, Enum):
    drug = "drug"
    procedure = "procedure"
    non_pharm = "non-pharm"
    supportive = "supportive"


class ReferralUrgency(str, Enum):
    routine = "routine"
    urgent = "urgent"
    emergency = "emergency"


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    workflow_id: str
    page: int = Field(ge=1)
    chunk_id: str

    _nb = field_validator("doc_id", "workflow_id", "chunk_id", mode="after")(_non_blank)


class _Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_quote: str
    provenance: Provenance

    _nb = field_validator("source_quote", mode="after")(_non_blank)


class BaseFact(_Fact):
    pass


# ---- Structural / ontology nodes -------------------------------------------------
class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    specialty: str
    volume: str = ""
    edition_year: str = ""
    url: str = ""
    sha256: Optional[str] = None


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    population: str = "adult"
    icd_codes: List[str] = Field(default_factory=list)


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    aliases: List[str] = Field(default_factory=list)
    icd10: Optional[str] = None
    icd11: Optional[str] = None


class CareLevelNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: CareLevel


# ---- Extracted facts (all require quote + provenance) -----------------------------
class Symptom(_Fact):
    name: str
    severity: Optional[str] = None
    _nb2 = field_validator("name", mode="after")(_valid_name)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote, allow_single_word=True); return self


class Sign(_Fact):
    name: str
    _nb2 = field_validator("name", mode="after")(_valid_name)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote, allow_single_word=True); return self


class Investigation(_Fact):
    name: str
    type: InvestigationType = InvestigationType.lab
    when: Optional[str] = None
    _nb2 = field_validator("name", mode="after")(_valid_name)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Treatment(_Fact):
    name: str
    type: TreatmentType = TreatmentType.drug
    _nb2 = field_validator("name", mode="after")(_valid_name)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Dosing(_Fact):
    drug_name: str
    dose_value: Optional[str] = None
    dose_unit: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    population: Optional[str] = None
    condition_ctx: Optional[str] = None
    raw_text: str
    _nb2 = field_validator("raw_text", mode="after")(_non_blank)
    _drugv = field_validator("drug_name", mode="after")(_valid_drug_name)
    @field_validator("dose_value", mode="after")
    @classmethod
    def _dose_num(cls, v):
        if v in (None, ""): return v
        if not _NUMERIC_RE.match(str(v).strip()):
            raise ValueError(f"dose_value must be numeric: {v!r}")
        return str(v).strip()
    @model_validator(mode="after")
    def _dq(self):
        _check_quote_tokens(self.source_quote, allow_single_word=False)
        if _norm_text(self.drug_name) not in _norm_text(self.source_quote):
            raise ValueError(f"drug_name {self.drug_name!r} not in source_quote")
        return self


class Referral(_Fact):
    trigger: str
    destination: str  # free text kept verbatim (e.g. "tertiary care nephrology"); normalised at load
    urgency: ReferralUrgency = ReferralUrgency.routine
    _nb2 = field_validator("trigger", "destination", mode="after")(_non_blank)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Complication(_Fact):
    name: str
    _nb2 = field_validator("name", mode="after")(_valid_name)


    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class RiskFactor(_Fact):
    name: str
    _nb2 = field_validator("name", mode="after")(_valid_name)


    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Criterion(_Fact):
    name: str
    threshold: Optional[str] = None
    components: List[str] = Field(default_factory=list)
    @field_validator('components', mode='before')
    @classmethod
    def _comp_none(cls, v):
        return [] if v is None else v
    _nb2 = field_validator("name", mode="after")(_valid_name)


    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Step(_Fact):
    order: int = Field(ge=0)
    title: str
    care_level: Optional[CareLevel] = None
    text: str
    _nb2 = field_validator("title", "text", mode="after")(_non_blank)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Decision(_Fact):
    question: str
    criteria_text: str
    _nb2 = field_validator("question", "criteria_text", mode="after")(_non_blank)
    @model_validator(mode="after")
    def _q(self):
        _check_quote_tokens(self.source_quote); return self


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    source: str = ""
    year: Optional[str] = None


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    doc_id: str
    workflow_id: str
    page: int = Field(ge=1)
    section_type: str
    text: str
    embedding: Optional[List[float]] = None


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    source_id: str
    target_id: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    provenance: Optional[Provenance] = None


# ---- Extraction output bundle (LLM-facing; provenance attached by code) ------------
class _QuoteItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    source_quote: str


class SymptomItem(_QuoteItem):
    name: str
    severity: Optional[str] = None


class SignItem(_QuoteItem):
    name: str


class InvestigationItem(_QuoteItem):
    name: str
    type: Optional[str] = "lab"
    @field_validator('type', mode='before')
    @classmethod
    def _t_none(cls, v):
        return "lab" if v is None else v
    when: Optional[str] = None


class TreatmentItem(_QuoteItem):
    name: str
    type: Optional[str] = "drug"
    @field_validator('type', mode='before')
    @classmethod
    def _t_none(cls, v):
        return "drug" if v is None else v


class DosingItem(_QuoteItem):
    drug_name: str
    dose_value: Optional[str] = None
    dose_unit: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    population: Optional[str] = None
    condition_ctx: Optional[str] = None
    raw_text: str


class ReferralItem(_QuoteItem):
    trigger: str
    destination: str
    urgency: Optional[str] = "routine"
    @field_validator('urgency', mode='before')
    @classmethod
    def _u_none(cls, v):
        return 'routine' if v is None else v


class ComplicationItem(_QuoteItem):
    name: str


class RiskFactorItem(_QuoteItem):
    name: str


class CriterionItem(_QuoteItem):
    name: str
    threshold: Optional[str] = None
    components: List[str] = Field(default_factory=list)

    @field_validator('components', mode='before')
    @classmethod
    def _comp_none(cls, v):
        return [] if v is None else v


class StepItem(_QuoteItem):
    order: int
    title: str
    care_level: Optional[str] = None
    text: str


class DecisionItem(_QuoteItem):
    question: str
    criteria_text: str


class ExtractionBundle(BaseModel):
    model_config = ConfigDict(extra="ignore")
    symptoms: List[SymptomItem] = Field(default_factory=list)
    signs: List[SignItem] = Field(default_factory=list)
    investigations: List[InvestigationItem] = Field(default_factory=list)
    treatments: List[TreatmentItem] = Field(default_factory=list)
    dosings: List[DosingItem] = Field(default_factory=list)
    referrals: List[ReferralItem] = Field(default_factory=list)
    complications: List[ComplicationItem] = Field(default_factory=list)
    risk_factors: List[RiskFactorItem] = Field(default_factory=list)
    criteria: List[CriterionItem] = Field(default_factory=list)
    steps: List[StepItem] = Field(default_factory=list)
    decisions: List[DecisionItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _drop_bad_items(cls, data):
        if not isinstance(data, dict):
            return data
        req = {
            "symptoms": ("name",), "signs": ("name",), "investigations": ("name",),
            "treatments": ("name",), "dosings": ("drug_name", "raw_text"),
            "referrals": ("trigger", "destination"), "complications": ("name",),
            "risk_factors": ("name",), "criteria": ("name",),
            "steps": ("title", "text"), "decisions": ("question", "criteria_text"),
        }
        out = dict(data)
        for cat, fields in req.items():
            lst = data.get(cat)
            if isinstance(lst, list):
                kept = []
                for it in lst:
                    if not isinstance(it, dict):
                        continue
                    if not (it.get("source_quote") or "").strip() if isinstance(it.get("source_quote"), str) else True:
                        pass
                    it = dict(it)
                    for f in fields:
                        if it.get(f) is None:
                            it[f] = ""
                    if it.get("source_quote") is None:
                        it["source_quote"] = it.get("raw_text") or it.get("text") or ""
                    # dose_value may come as number
                    if it.get("dose_value") is not None and not isinstance(it.get("dose_value"), str):
                        it["dose_value"] = str(it["dose_value"])
                    if cat == "steps":
                        try:
                            it["order"] = int(it.get("order")) if it.get("order") is not None else kept.__len__()
                        except Exception:
                            it["order"] = kept.__len__()
                    if cat == "criteria" and isinstance(it.get("components"), str):
                        it["components"] = [it["components"]] if it["components"].strip() else []
                    if any(not str(it.get(f) or "").strip() for f in fields):
                        continue
                    if not str(it.get("source_quote") or "").strip():
                        continue
                    kept.append(it)
                out[cat] = kept
        return out


FACT_MODELS = {
    "symptoms": Symptom,
    "signs": Sign,
    "investigations": Investigation,
    "treatments": Treatment,
    "dosings": Dosing,
    "referrals": Referral,
    "complications": Complication,
    "risk_factors": RiskFactor,
    "criteria": Criterion,
    "steps": Step,
    "decisions": Decision,
}
FACT_CATEGORIES = list(FACT_MODELS.keys())
