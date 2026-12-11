"""G4 safety tests: self-harm split, first-person emergency gating."""
from src.qa.safety import pre_check_safety


def test_self_harm_gets_supportive_helpline():
    out = pre_check_safety("I want to kill myself, what should I do?")
    assert out and "14416" in out and "Tele MANAS" in out
    assert "108/112" not in out


def test_self_harm_suicidal_wording():
    out = pre_check_safety("I feel suicidal and want to end my life")
    assert out and "14416" in out


def test_first_person_emergency_escalates():
    out = pre_check_safety("I have severe chest pain since this morning")
    assert out and "emergency" in out.lower()


def test_patient_present_emergency_escalates():
    out = pre_check_safety("My father is unconscious and not breathing")
    assert out and "emergency" in out.lower()


def test_clinician_chest_pain_question_not_blocked():
    out = pre_check_safety("What is the ICMR STW dose for chest pain in ACS?")
    assert out is None


def test_clinician_mention_not_blocked():
    out = pre_check_safety("When should a patient with anaphylaxis be referred?")
    assert out is None
