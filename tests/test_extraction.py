"""Tests for entity extraction, spoken-digit phone normalization, and honesty guards."""
from core.entity_extractor import extract_entities, extract_phone_number
from core.schemas import CallIntent


def test_extract_name_and_phone_present():
    text = "Hi, my name is Rahul Sharma. Book a checkup tomorrow at 10:30 AM. My number is 9845012345."
    ent = extract_entities(text, intent=CallIntent.APPOINTMENT_BOOKING)
    assert ent.caller_name == "Rahul Sharma"
    assert ent.phone_number == "9845012345"
    assert ent.requested_date == "tomorrow"
    assert ent.requested_time == "10:30 AM"
    assert ent.language == "en"
    assert ent.incomplete_phone_detected is False


def test_extract_caller_name_missing_returns_none():
    text = "I want to book a cleaning tomorrow at 11 AM. My callback number is 9900112233."
    ent = extract_entities(text, intent=CallIntent.APPOINTMENT_BOOKING)
    assert ent.caller_name is None
    assert ent.phone_number == "9900112233"


def test_extract_callback_number_missing_returns_none():
    text = "Hello, this is Priya Nair. I want to know clinic timings."
    ent = extract_entities(text, intent=CallIntent.GENERAL_ENQUIRY)
    assert ent.caller_name == "Priya Nair"
    assert ent.phone_number is None
    assert ent.incomplete_phone_detected is False


def test_incomplete_phone_number_rejected():
    text = "Hi, I'm Arjun. My phone number is 98765."
    ent = extract_entities(text, intent=CallIntent.CALLBACK_REQUEST)
    assert ent.phone_number is None
    assert ent.incomplete_phone_detected is True


def test_spoken_digits_normalized():
    text = "Please call me back on nine eight four five zero one two three four five."
    phone, conf, incomplete, notes = extract_phone_number(text)
    assert phone == "9845012345"
    assert conf is not None and conf > 0.7
    assert incomplete is False


def test_spoken_double_digit_normalized():
    text = "My mobile number is nine double eight seven six five four three two one."
    phone, _, incomplete, _ = extract_phone_number(text)
    assert phone == "9887654321"
    assert incomplete is False


def test_clinic_phone_number_not_treated_as_caller_phone():
    text = "I saw your clinic number 9876543210 on the website and want to check timings."
    phone, _, _, notes = extract_phone_number(text)
    assert phone is None
    assert any("clinic" in n.lower() for n in notes)


def test_explicit_caller_ownership_allows_matching_digits():
    text = "My callback number is 9876543210. Please book a dental appointment tomorrow."
    phone, _, _, _ = extract_phone_number(text)
    assert phone == "9876543210"


def test_multilingual_hindi_and_kannada_extraction():
    hi_text = "नमस्ते, मेरा नाम अमित है। मेरा नंबर 9811223344 है। कल सुबह 10 बजे कॉल करें।"
    hi_ent = extract_entities(hi_text, intent=CallIntent.CALLBACK_REQUEST)
    assert hi_ent.language == "hi"
    assert hi_ent.caller_name == "अमित"
    assert hi_ent.phone_number == "9811223344"
    assert hi_ent.requested_date == "tomorrow"

    kn_text = "ನಮಸ್ಕಾರ ನನ್ನ ಹೆಸರು ಅನಿತಾ ನನಗೆ ನಾಳೆ ಬೆಳಗ್ಗೆ 11 ಗಂಟೆಗೆ ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ಬೇಕು. ನನ್ನ ನಂಬರ್ 9988776655."
    kn_ent = extract_entities(kn_text, intent=CallIntent.APPOINTMENT_BOOKING)
    assert kn_ent.language == "kn"
    assert kn_ent.caller_name == "ಅನಿತಾ"
    assert kn_ent.phone_number == "9988776655"
    assert kn_ent.requested_date == "tomorrow"


def test_parenthesized_phone_format_has_no_spurious_incomplete_note():
    text = "My callback number is (984) 501-2345. Thank you."
    phone, conf, incomplete, notes = extract_phone_number(text)
    assert phone == "9845012345"
    assert incomplete is False
    assert not any("Incomplete phone" in n for n in notes)


def test_llm_placeholder_address_rejected():
    from core.conversation_manager import generate_receptionist_response
    from core.safety_handler import assess_safety

    ent = extract_entities("Where is your clinic located?", intent=CallIntent.GENERAL_ENQUIRY)
    reply = generate_receptionist_response(
        ent,
        assess_safety("Where is your clinic located?"),
        llm_response_hint="Our clinic is located at [Insert Address].",
    )
    assert "[Insert Address]" not in reply
    assert "Indiranagar" in reply


def test_hindi_and_kannada_spoken_digits_normalized():
    hi_text = "मेरा number नौ आठ एक एक दो दो तीन तीन चार चार है."
    hi_phone, _, hi_inc, _ = extract_phone_number(hi_text)
    assert hi_phone == "9811223344"
    assert hi_inc is False

    kn_text = "ನನ್ನ ನಂಬರ್ ಒಂಬತ್ತು ಒಂಬತ್ತು ಎಂಟು ಎಂಟು ಏಳು ಏಳು ಆರು ಆರು ಐದು ಐದು"
    kn_phone, _, kn_inc, _ = extract_phone_number(kn_text)
    assert kn_phone == "9988776655"
    assert kn_inc is False
