"""G4 adversarial verifier tests: >=20 injected errors, 100% must be caught."""
from types import SimpleNamespace

from src.qa.verifier import verify_answer


def _pack(quotes, citations=None):
    facts = [{"quote": q, "doc": "nephrology", "workflow": "aki", "page": 6} for q in quotes]
    chunks = [{"text": q, "doc_id": "nephrology", "workflow_id": "aki", "page": 6} for q in quotes]
    cites = citations or [{"doc": "nephrology", "workflow": "aki", "page": 6}]
    return SimpleNamespace(facts=facts, chunks=chunks, citations=cites)


BASE_QUOTES = [
    "Metformin 500 mg twice daily with food for type 2 diabetes.",
    "Give paracetamol 15 mg/kg every 6 hours for fever.",
    "Amlodipine 5 mg once daily for hypertension.",
    "Insulin glargine 10 units at bedtime.",
    "Refer if creatinine rises above 2.5 mg/dl despite fluids.",
]
PACK = _pack(BASE_QUOTES)


def _caught(answer):
    return not verify_answer(answer, PACK)["passed"]


# wrong dose value (5)
def test_wrong_dose_values():
    for bad in ["Metformin 999 mg twice daily.", "Metformin 50 mg twice daily.",
                "Paracetamol 150 mg/kg hourly.", "Amlodipine 500 mg daily.",
                "Insulin 100 units at bedtime."]:
        assert _caught(bad), bad


# wrong unit (5)
def test_wrong_units():
    for bad in ["Metformin 500 g twice daily.", "Metformin 500 ml twice daily.",
                "Paracetamol 15 g/kg every 6 hours.", "Amlodipine 5 ml daily.",
                "Creatinine rises above 2.5 mmol/l."]:
        assert _caught(bad), bad


# dose from one quote + unit borrowed from another must NOT pass (2)
def test_cross_quote_fabrication():
    assert _caught("Metformin 500 units twice daily.")
    assert _caught("Give insulin 10 mg at bedtime.")


# invented drugs (4)
def test_invented_drugs():
    for bad in ["Give meropenem 1 g IV.", "Start doxycycline 100 mg.",
                "Use nitrofurantoin 100 mg twice daily.",
                "Prescribe ceftazidime 2 g."]:
        assert _caught(bad), bad


# wrong citation page / workflow (3)
def test_wrong_citations():
    assert _caught("Metformin 500 mg twice daily [AKI, p. 99]")
    assert _caught("Metformin 500 mg twice daily [CKD, p. 6]")
    assert _caught("Metformin 500 mg twice daily [AKI, p. 7]")


# numbers absent from evidence entirely (3)
def test_absent_numbers():
    for bad in ["Monitor every 42 hours.", "Check in 17 weeks.",
                "Give for 88 days."]:
        assert _caught(bad), bad


def test_clean_answer_passes():
    ok = "Metformin 500 mg twice daily with food [AKI, p. 6]"
    assert verify_answer(ok, PACK)["passed"], verify_answer(ok, PACK)
