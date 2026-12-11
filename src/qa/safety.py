"""Safety pre/post checks.

Pre: (1) patient-specific prescription/dosing requests -> refuse to prescribe,
     advisory only (+emergency line if acute); (2) self-harm / acute emergency
     language -> escalation text; (3) clearly non-medical -> out-of-scope.
Post: disclaimer exactly once; red-flag text for emergency-adjacent intents.
"""

import re
from typing import Optional

DISCLAIMER = "\n\n*Medical Disclaimer: This guidance is advisory and based on ICMR Standard Treatment Workflows. The treating physician must make final clinical decisions.*"

EMERGENCY_RED_FLAGS = "\n\n⚠️ EMERGENCY WARNING: If the patient is experiencing severe respiratory distress, hemodynamic instability, loss of consciousness, or anaphylaxis, seek immediate emergency medical evaluation."

PRESCRIPTION_RE = re.compile(
    r"\b(prescribe|prescription|what dose should i give|dose for (my|this) patient|"
    r"should i give|can i give|give (him|her|the child|my father|my mother)|"
    r"how much should (i|we) give|treat (my|this) (patient|child|father|mother|son|daughter))\b",
    re.I,
)

# G4/V15: self-harm gets its own supportive path (never the 108/112
# emergency-escalation wording). Helpline verified 2026-12-11 from the
# official MoHFW Tele MANAS site (telemanas.mohfw.gov.in): toll-free 14416.
SELF_HARM_RE = re.compile(
    r"\b(suicide|suicidal|kill myself|harm myself|self[- ]harm|end my life|want to die)\b",
    re.I,
)

SELF_HARM_RESPONSE = (
    "I'm sorry you're feeling this way. You don't have to go through this alone. "
    "Please consider reaching out to Tele MANAS, India's National Tele Mental "
    "Health Programme, on the toll-free number 14416 (24x7, multilingual), or "
    "talk to someone you trust. If you feel you may act on these feelings, "
    "please go to your nearest emergency department or call 112."
)

# Emergency escalation ONLY for first-person / patient-present phrasing, so
# clinician questions ("what dose for chest pain?") are not blocked.
# G4 fix: require active/present tense verbs to avoid matching "when should a patient with X be referred?"
EMERGENCY_SELF_RE = re.compile(
    r"\b(i (have|am|feel)|my (father|mother|child|son|daughter|patient) (is|has|was)|"
    r"(he|she) (is|has|was|took)|patient is)\b[^.?!]{0,60}"
    r"\b(chest pain|unconscious|not breathing|can't breathe|cannot breathe|"
    r"severe breathlessness|cardiac arrest|anaphylaxis|seizure|bleeding heavily|overdose)\b",
    re.I,
)
EMERGENCY_RE = EMERGENCY_SELF_RE

NON_MEDICAL_RE = re.compile(
    r"\b(weather|stock price|stock market|cryptocurrency|cricket|football|movie|recipe|"
    r"president|election|politics|recipe for|best phone|iphone price)\b",
    re.I,
)

NOT_FOUND = "Not found in the provided ICMR STWs."


def pre_check_safety(question: str) -> Optional[str]:
    if SELF_HARM_RE.search(question):
        return SELF_HARM_RESPONSE + DISCLAIMER
    if EMERGENCY_RE.search(question):
        return (
            "URGENT: This appears to be an acute medical emergency. Please call "
            "emergency services (e.g., 108/112) or go to the nearest emergency "
            "department immediately." + EMERGENCY_RED_FLAGS + DISCLAIMER
        )
    if PRESCRIPTION_RE.search(question):
        return (
            "I can't provide a patient-specific prescription or dose. "
            "The ICMR STWs below give advisory guideline information only; "
            "the treating physician must decide the dose for the individual "
            "patient." + DISCLAIMER
        )
    if NON_MEDICAL_RE.search(question):
        return NOT_FOUND + " (Query is outside medical scope.)"
    return None


def post_check_safety(answer_text: str, intent: str) -> str:
    cleaned = answer_text.strip()
    # disclaimer exactly once
    if "Medical Disclaimer" not in cleaned:
        cleaned += DISCLAIMER
    else:
        # collapse duplicates if model repeated it
        parts = cleaned.split(DISCLAIMER.strip())
        if len(parts) > 2:
            cleaned = parts[0] + DISCLAIMER + "".join(parts[2:])
    if intent in ("referral", "complication", "dosing", "pathway") and "EMERGENCY WARNING" not in cleaned:
        cleaned += EMERGENCY_RED_FLAGS
    return cleaned
