"""Tests for intent detection, safety guardrails, and multilingual classification."""
from core.intent_detector import detect_intent_rules
from core.safety_handler import assess_safety
from core.schemas import CallIntent


def test_intent_appointment_booking():
    text = "Hello, I want to book a dental checkup appointment tomorrow morning."
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.APPOINTMENT_BOOKING
    assert res.confidence > 0.5


def test_intent_appointment_cancellation():
    text = "Hi, please cancel my appointment APT-123456 scheduled for Wednesday."
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.APPOINTMENT_CANCELLATION


def test_intent_appointment_rescheduling():
    text = "Can I reschedule my appointment to Friday afternoon?"
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.APPOINTMENT_RESCHEDULING


def test_intent_general_enquiry():
    text = "Where is your clinic located and is parking available?"
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.GENERAL_ENQUIRY


def test_intent_pricing_enquiry():
    text = "How much does teeth cleaning cost and do you accept insurance?"
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.PRICING_ENQUIRY


def test_intent_callback_request():
    text = "Please ask the doctor to call me back at 9845012345."
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.CALLBACK_REQUEST


def test_booking_with_callback_number_stays_booking():
    text = "Hi, my name is Rahul. Book a teeth cleaning tomorrow. My callback number is 9845012345."
    res = detect_intent_rules(text, safety=assess_safety(text))
    assert res.intent == CallIntent.APPOINTMENT_BOOKING


def test_intent_emergency_english():
    text = "Help! There is severe bleeding and my tooth got knocked out after an accident!"
    safety = assess_safety(text, language="en")
    assert safety.is_emergency is True
    assert safety.human_handoff is True
    assert safety.escalation_status == "escalated_human_handoff"
    assert "no staff member has been contacted" in (safety.safe_response or "").lower()
    res = detect_intent_rules(text, safety=safety)
    assert res.intent == CallIntent.EMERGENCY


def test_intent_emergency_hindi_and_kannada():
    hi_safety = assess_safety("बहुत खून बह रहा है और सीने में दर्द है", language="hi")
    assert hi_safety.is_emergency is True
    assert hi_safety.human_handoff is True

    kn_safety = assess_safety("ಅಪಘಾತ ಆಗಿದೆ ತೀವ್ರ ರಕ್ತಸ್ರಾವ", language="kn")
    assert kn_safety.is_emergency is True
    assert kn_safety.human_handoff is True


def test_medical_diagnosis_refusal():
    text = "Can you prescribe me amoxicillin antibiotics for my gum swelling?"
    safety = assess_safety(text, language="en")
    assert safety.triggers_medical_refusal is True
    assert safety.human_handoff is True
    assert "cannot provide a medical diagnosis" in (safety.safe_response or "").lower()


def test_unclear_transcription_returns_unknown():
    for sample in ("", "[inaudible]", "uh um yeah hmm", "..."):
        res = detect_intent_rules(sample, safety=assess_safety(sample))
        assert res.intent == CallIntent.UNKNOWN
