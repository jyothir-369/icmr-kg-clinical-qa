"""Intent classifier: word-boundary rules; `unknown` allowed; never defaults
to treatment. Out-of-scope requires a strong non-medical signal and is also
confirmed downstream by retrieval confidence (router). LLM fallback only
when rules are inconclusive."""

import re
from collections import OrderedDict

from pydantic import BaseModel

from src.config import logger, settings
from src.llm import complete_json


class IntentClassification(BaseModel):
    intent: str
    confidence: float


# Order matters: more specific intents are checked before generic treatment.
INTENT_PATTERNS = OrderedDict(
    [
        (
            "dosing",
            [
                r"\bdosage\b",
                r"\bdose\b",
                r"\bhow much\b",
                r"\bmg/kg\b",
                r"\bmg\b",
                r"\bfrequency\b",
                r"\btid\b",
                r"\bbid\b",
                r"\bqid\b",
                r"\bod\b(?=.*\b(dose|tablet|drug))",
            ],
        ),
        (
            "referral",
            [
                r"\brefer\w*\b",
                r"\bwhen to refer\b",
                r"\bescalat\w*\b",
                r"\bhospitali[sz]\w*\b",
                r"\btransfer\b",
                r"\bhigher centre\b",
                r"\bhigher center\b",
            ],
        ),
        (
            "investigation",
            [
                r"\binvestigation\w*\b",
                r"\btests?\b",
                r"\blaboratory\b",
                r"\blab\b",
                r"\bx-ray\b",
                r"\becg\b",
                r"\bultrasound\b",
                r"\burinalysis\b",
                r"\burine\b",
                r"\bblood\b",
                r"\bscan\b",
                r"\bczx\b",
            ],
        ),
        (
            "diagnosis_criteria",
            [
                r"\bcriteria\b",
                r"\bdiagnos\w*\b",
                r"\bsuspect\b",
                r"\bsigns? and symptoms?\b",
                r"\bsymptoms?\b",
                r"\bhow to diagnose\b",
                r"\bthreshold\b",
            ],
        ),
        (
            "complication",
            [
                r"\bcomplication\w*\b",
                r"\brisk factors?\b",
                r"\bside effect\w*\b",
                r"\badverse\b",
                r"\bsequelae\b",
                r"\bcomplications?\b",
            ],
        ),
        (
            "pathway",
            [
                r"\bpathway\b",
                r"\balgorithm\b",
                r"\bflowchart\b",
                r"\bstep-by-step\b",
                r"\bsteps?\b",
                r"\bdecision tree\b",
                r"\bsequence of\b",
                r"\bcare pathway\b",
            ],
        ),
        (
            "comparison",
            [
                r"\bcompare\w*\b",
                r"\bdifference between\b",
                r"\bversus\b",
                r"\bvs\.?\b",
                r"\bcompared (to|with)\b",
            ],
        ),
        (
            "definition",
            [
                r"\bwhat is\b",
                r"\bdefine\b",
                r"\bdefinition\b",
                r"\bmeaning of\b",
                r"\bwhat are the\b(?=.*\b(criteria|signs|symptoms|complications)\b)",
            ],
        ),
        (
            "treatment",
            [
                r"\btreatment\b",
                r"\bmanagement\b",
                r"\bmanage\b",
                r"\btherapy\b",
                r"\bfirst-line\b",
                r"\bprotocol\b",
                r"\bhow (do|to) (you )?(treat|manage)\b",
            ],
        ),
        (
            "out_of_scope",
            [
                r"\bweather\b",
                r"\bstock (price|market)\b",
                r"\bcryptocurrency\b",
                r"\bcricket\b",
                r"\bfootball\b",
                r"\bmovie\w*\b",
                r"\brecipe\w*\b",
                r"\bpresident\b",
                r"\belection\w*\b",
                r"\bsports?\b",
            ],
        ),
    ]
)

INTENTS = set(INTENT_PATTERNS) | {"unknown"}


_PRIORITY = {
    "dosing": 9,
    "referral": 8,
    "investigation": 7,
    "diagnosis_criteria": 6,
    "complication": 6,
    "pathway": 5,
    "comparison": 5,
    "treatment": 4,
    "definition": 2,
    "out_of_scope": 1,
}
_SPECIFIC = {"dosing", "referral", "investigation", "diagnosis_criteria", "complication", "pathway", "comparison"}


def classify_intent(question: str) -> str:
    q_lower = question.lower()
    matches_map = {}
    for intent, patterns in INTENT_PATTERNS.items():
        m = sum(1 for pat in patterns if re.search(pat, q_lower))
        if m:
            matches_map[intent] = m
    if matches_map:
        # Out-of-scope wins unless a specific clinical intent also matched
        # ("weather" + only the generic "what is" -> out_of_scope).
        if "out_of_scope" in matches_map and not (_SPECIFIC & set(matches_map)):
            return "out_of_scope"
        return max(matches_map.items(), key=lambda kv: (kv[1], _PRIORITY.get(kv[0], 0)))[0]

    if settings.llm_api_key and settings.llm_model:
        try:
            system = (
                "Classify the clinical question into one of: definition, "
                "diagnosis_criteria, investigation, treatment, dosing, referral, "
                "complication, pathway, comparison, out_of_scope, unknown. "
                "Return JSON with 'intent' and 'confidence'."
            )
            user = f"Question: {question}\nReturn JSON with 'intent' and 'confidence'."
            res = complete_json(system, user, IntentClassification)
            intent = str(res.get("intent", "unknown")).lower()
            if intent in INTENTS:
                return intent
        except Exception as e:
            logger.warning(f"LLM intent classification failed: {e}")
    return "unknown"
