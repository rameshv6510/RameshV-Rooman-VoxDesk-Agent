"""Call summary generation and grounded multilingual receptionist responses.

Important honesty rules:
- Summaries describe ONLY facts grounded in the transcript.
- Responses NEVER claim an appointment was booked, cancelled, or rescheduled
  because VoxDesk records requests for staff processing rather than silently
  modifying a live clinic calendar.
- Emergency responses NEVER claim a human staff member has already been contacted.
"""
from typing import Dict, List, Optional

from config import clinic_config
from core.schemas import CallIntent, ExtractedEntities, SafetyAssessment


def _clinic_info() -> Dict[str, str]:
    clinic = clinic_config.get("clinic", {})
    return {
        "name": clinic.get("name", "SmileCare Dental Clinic"),
        "address": clinic.get("address", "102, Indiranagar 100ft Road, Bengaluru"),
        "phone": clinic.get("phone", "+91-9876543210"),
        "emergency_phone": clinic.get("emergency_phone", "+91-9876599999"),
    }


def generate_summary(
    transcript: str,
    entities: ExtractedEntities,
    safety: SafetyAssessment,
) -> str:
    """Build a concise, factual call summary based strictly on extracted fields."""
    if not (transcript or "").strip():
        return "Empty or unintelligible audio; no caller request could be extracted."

    caller = entities.caller_name or "An unidentified caller"

    intent_phrases = {
        CallIntent.APPOINTMENT_BOOKING: "wants to book an appointment",
        CallIntent.APPOINTMENT_CANCELLATION: "wants to cancel an appointment",
        CallIntent.APPOINTMENT_RESCHEDULING: "wants to reschedule an appointment",
        CallIntent.GENERAL_ENQUIRY: "called with a general clinic enquiry",
        CallIntent.PRICING_ENQUIRY: "asked about pricing, fees, or insurance",
        CallIntent.CALLBACK_REQUEST: "requested a callback",
        CallIntent.EMERGENCY: "reported a potential emergency requiring urgent human handoff",
        CallIntent.UNKNOWN: "left an unclear request requiring follow-up",
    }

    parts: List[str] = [f"{caller} {intent_phrases.get(entities.intent, 'called')}"]
    if entities.service_mentioned:
        parts[-1] += f" ({entities.service_mentioned})"
    if entities.appointment_id:
        parts[-1] += f" [Ref: {entities.appointment_id}]"
    if entities.requested_date:
        parts[-1] += f" for {entities.requested_date}"
    if entities.requested_time:
        parts[-1] += f" at {entities.requested_time}"
    parts[-1] += "."

    if entities.phone_number:
        parts.append(f"Callback number: {entities.phone_number}.")
    elif entities.incomplete_phone_detected:
        parts.append("Callback number appeared incomplete and was not saved.")
    else:
        parts.append("Callback number was not provided.")

    if safety.is_emergency:
        parts.append("Flagged as EMERGENCY for urgent human handoff.")
    elif safety.triggers_medical_refusal:
        parts.append("Medical diagnosis/prescription request refused; clinic visit recommended.")

    return " ".join(parts)


def generate_receptionist_response(
    entities: ExtractedEntities,
    safety: SafetyAssessment,
    llm_response_hint: Optional[str] = None,
) -> str:
    """Generate a safe, honest, intent-aware response in English, Hindi, or Kannada."""
    # Safety responses ALWAYS take strict precedence.
    if safety.safe_response:
        return safety.safe_response

    lang = (entities.language or "en").lower().split("-")[0]
    info = _clinic_info()
    intent = entities.intent

    # Determine missing booking/callback fields
    missing_en: List[str] = []
    if not entities.caller_name:
        missing_en.append("your name")
    if not entities.phone_number:
        missing_en.append(
            "your full 10-digit callback number"
            if entities.incomplete_phone_detected
            else "your callback phone number"
        )
    if intent in (CallIntent.APPOINTMENT_BOOKING, CallIntent.APPOINTMENT_RESCHEDULING):
        if not entities.requested_date:
            missing_en.append("preferred date")
        if not entities.requested_time:
            missing_en.append("preferred time")
    if intent in (CallIntent.APPOINTMENT_CANCELLATION, CallIntent.APPOINTMENT_RESCHEDULING):
        if not entities.appointment_id:
            missing_en.append("existing booking ID (or registered phone number)")

    if lang == "hi":
        if intent == CallIntent.APPOINTMENT_BOOKING:
            if missing_en:
                return (
                    f"{info['name']} में कॉल करने के लिए धन्यवाद। मैंने आपका अपॉइंटमेंट अनुरोध दर्ज "
                    f"कर लिया है, लेकिन यह अभी कन्फ़र्म नहीं हुआ है। कृपया अपना नाम, पूरा 10 अंकों "
                    f"का मोबाइल नंबर, पसंदीदा तारीख और समय साझा करें।"
                )
            return (
                f"धन्यवाद {entities.caller_name}। मैंने {entities.requested_date} {entities.requested_time} "
                f"के लिए आपका अपॉइंटमेंट अनुरोध रिकॉर्ड कर लिया है। हमारी टीम {entities.phone_number} "
                f"पर संपर्क करके पुष्टि करेगी; अभी स्लॉट बुक नहीं किया गया है।"
            )
        if intent == CallIntent.APPOINTMENT_CANCELLATION:
            return (
                "मैंने आपका कैंसलेशन अनुरोध रिकॉर्ड कर लिया है, लेकिन अपॉइंटमेंट अभी रद्द नहीं हुआ है। "
                "कृपया अपनी बुकिंग आईडी (जैसे APT-123456) और रजिस्टर्ड मोबाइल नंबर साझा करें।"
            )
        if intent == CallIntent.APPOINTMENT_RESCHEDULING:
            return (
                "मैंने आपका रीशेड्यूल अनुरोध दर्ज कर लिया है, लेकिन समय अभी बदला नहीं गया है। "
                "कृपया अपनी मौजूदा बुकिंग आईडी और नया पसंदीदा दिन व समय बताएं।"
            )
        if intent == CallIntent.PRICING_ENQUIRY:
            return (
                "डेंटल चेकअप की फीस 500 रुपये, टीथ क्लीनिंग 1200 रुपये और रूट कैनाल परामर्श 800 रुपये है। "
                "यदि आप अपॉइंटमेंट अनुरोध दर्ज करना चाहते हैं, तो कृपया अपना नाम और मोबाइल नंबर बताएं।"
            )
        if intent == CallIntent.CALLBACK_REQUEST:
            if entities.phone_number:
                return (
                    f"धन्यवाद। मैंने {entities.phone_number} पर कॉलबैक का अनुरोध दर्ज कर लिया है। "
                    f"हमारा स्टाफ उपलब्ध होने पर आपसे संपर्क करेगा।"
                )
            return (
                "मैंने आपका कॉलबैक अनुरोध नोट कर लिया है, लेकिन आपका पूरा 10 अंकों का फोन नंबर नहीं मिला। "
                "कृपया अपना नंबर और नाम साझा करें।"
            )
        if intent == CallIntent.GENERAL_ENQUIRY:
            return (
                f"हमारा क्लिनिक {info['address']} पर स्थित है (सोमवार-शुक्रवार 9:00-18:00, शनिवार 9:00-14:00, "
                f"रविवार बंद)। नि:शुल्क वैले पार्किंग उपलब्ध है। क्या आप कोई और जानकारी चाहते हैं?"
            )
        return (
            "माफ़ कीजिएगा, मैं आपका अनुरोध स्पष्ट रूप से समझ नहीं सकी। "
            "कृपया दोबारा बताएं कि क्या आप अपॉइंटमेंट बुक, रद्द, रीशेड्यूल या जानकारी लेना चाहते हैं?"
        )

    if lang == "kn":
        if intent == CallIntent.APPOINTMENT_BOOKING:
            if missing_en:
                return (
                    f"{info['name']} ಗೆ ಕರೆ ಮಾಡಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು. ನಿಮ್ಮ ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ವಿನಂತಿಯನ್ನು "
                    f"ದಾಖಲಿಸಲಾಗಿದೆ (ಇನ್ನೂ ಖಚಿತವಾಗಿಲ್ಲ). ದಯವಿಟ್ಟು ನಿಮ್ಮ ಹೆಸರು, 10 ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ, "
                    f"ದಿನಾಂಕ ಮತ್ತು ಸಮಯವನ್ನು ತಿಳಿಸಿ."
                )
            return (
                f"ಧನ್ಯವಾದಗಳು {entities.caller_name}. {entities.requested_date} {entities.requested_time} ಗೆ "
                f"ನಿಮ್ಮ ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ವಿನಂತಿಯನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ. ಸಿಬ್ಬಂದಿ {entities.phone_number} ಮೂಲಕ "
                f"ಖಚಿತಪಡಿಸುತ್ತಾರೆ."
            )
        if intent == CallIntent.APPOINTMENT_CANCELLATION:
            return (
                "ನಿಮ್ಮ ರದ್ದತಿ ವಿನಂತಿಯನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ, ಆದರೆ ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ಇನ್ನೂ ರದ್ದುಗೊಂಡಿಲ್ಲ. "
                "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಬುಕಿಂಗ್ ಐಡಿ ಮತ್ತು ನೋಂದಾಯಿತ ಮೊಬೈಲ್ ಸಂಖ್ಯೆಯನ್ನು ನೀಡಿ."
            )
        if intent == CallIntent.APPOINTMENT_RESCHEDULING:
            return (
                "ನಿಮ್ಮ ಸಮಯ ಬದಲಾವಣೆ ವಿನಂತಿಯನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ, ಆದರೆ ಇನ್ನೂ ನವೀಕರಿಸಲಾಗಿಲ್ಲ. "
                "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಈಗಿನ ಬುಕಿಂಗ್ ಐಡಿ ಮತ್ತು ಹೊಸ ದಿನಾಂಕ ಹಾಗೂ ಸಮಯ ತಿಳಿಸಿ."
            )
        if intent == CallIntent.PRICING_ENQUIRY:
            return (
                "ದಂತ ತಪಾಸಣೆ ಶುಲ್ಕ 500 ರೂಪಾಯಿ, ಹಲ್ಲು ಸ್ವಚ್ಛಗೊಳಿಸುವಿಕೆ 1200 ರೂಪಾಯಿ ಮತ್ತು "
                "ರೂಟ್ ಕೆನಾಲ್ ಸಮಾಲೋಚನೆ 800 ರೂಪಾಯಿ. ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ಬೇಕಾದರೆ ನಿಮ್ಮ ಹೆಸರು ಮತ್ತು ಸಂಖ್ಯೆ ತಿಳಿಸಿ."
            )
        if intent == CallIntent.CALLBACK_REQUEST:
            return (
                "ನಿಮ್ಮ ಕಾಲ್‌ಬ್ಯಾಕ್ ವಿನಂತಿಯನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ. "
                + (f"ಸಿಬ್ಬಂದಿ {entities.phone_number} ಗೆ ಕರೆ ಮಾಡಲಿದ್ದಾರೆ." if entities.phone_number else "ದಯವಿಟ್ಟು ನಿಮ್ಮ 10 ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆಯನ್ನು ತಿಳಿಸಿ.")
            )
        if intent == CallIntent.GENERAL_ENQUIRY:
            return (
                f"ನಮ್ಮ ಕ್ಲಿನಿಕ್ {info['address']} ನಲ್ಲಿದೆ (ಸೋಮ-ಶುಕ್ರ 9:00-18:00, ಶನಿ 9:00-14:00, ಭಾನು ರಜೆ). "
                f"ಉಚಿತ ವ್ಯಾಲೆಟ್ ಪಾರ್ಕಿಂಗ್ ಲಭ್ಯವಿದೆ."
            )
        return (
            "ಕ್ಷಮಿಸಿ, ನಿಮ್ಮ ವಿನಂತಿ ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಇನ್ನೊಮ್ಮೆ ಸ್ಪಷ್ಟವಾಗಿ ಹೇಳುತ್ತೀರಾ?"
        )

    # English responses (strictly truthful — never falsely confirm booking changes)
    if intent == CallIntent.APPOINTMENT_BOOKING:
        if missing_en:
            missing_str = ", ".join(missing_en)
            return (
                f"Thank you for calling {info['name']}. I have logged your appointment request, "
                f"though it is not booked yet. To proceed, please share {missing_str}."
            )
        return (
            f"Thank you, {entities.caller_name}. I have recorded your appointment request for "
            f"{entities.requested_date} at {entities.requested_time} with callback number "
            f"{entities.phone_number}. This slot is not yet confirmed in the calendar; our "
            f"reception team will follow up to confirm availability."
        )

    if intent == CallIntent.APPOINTMENT_CANCELLATION:
        if missing_en:
            return (
                "I have recorded your cancellation request, though your appointment has not been "
                f"cancelled yet. Please provide {', '.join(missing_en)} so our team can locate the booking."
            )
        return (
            f"I have logged your cancellation request for booking {entities.appointment_id} "
            f"with callback number {entities.phone_number}. The appointment is not cancelled yet "
            f"until clinic staff verifies and updates the schedule."
        )

    if intent == CallIntent.APPOINTMENT_RESCHEDULING:
        if missing_en:
            return (
                "I have recorded your rescheduling request, though your appointment has not been "
                f"moved yet. Please share {', '.join(missing_en)}."
            )
        return (
            f"I have logged your request to reschedule booking {entities.appointment_id} to "
            f"{entities.requested_date} at {entities.requested_time}. Our team will check "
            f"availability and confirm via {entities.phone_number}."
        )

    if intent == CallIntent.PRICING_ENQUIRY:
        return (
            "Our standard fees are INR 500 for a Dental Consultation & Checkup, INR 1,200 for "
            "Teeth Cleaning & Polishing, and INR 800 for a Root Canal Consultation. We also accept "
            "major dental insurance networks and zero-cost EMI on treatments above INR 5,000. "
            "Would you like to leave your name and number to schedule a visit?"
        )

    if intent == CallIntent.CALLBACK_REQUEST:
        if entities.phone_number:
            return (
                f"Thank you{', ' + entities.caller_name if entities.caller_name else ''}. "
                f"I have recorded your callback request for {entities.phone_number}. "
                f"A staff member will review this record and reach out."
            )
        return (
            "I have logged your callback request, but I did not capture a complete 10-digit "
            "callback phone number. Please share your name and full phone number."
        )

    if intent == CallIntent.GENERAL_ENQUIRY:
        if llm_response_hint:
            hint_clean = llm_response_hint.strip()
            hint_lower = hint_clean.lower()
            unsafe_phrases = (
                "has been booked",
                "is confirmed",
                "has been cancelled",
                "has been rescheduled",
                "staff has been contacted",
                "[insert",
                "your address",
            )
            has_placeholder = ("[" in hint_clean and "]" in hint_clean) or ("<" in hint_clean and ">" in hint_clean)
            if not has_placeholder and not any(bad in hint_lower for bad in unsafe_phrases):
                return hint_clean
        return (
            f"{info['name']} is located at {info['address']} (Mon–Fri 9:00 AM–6:00 PM, "
            f"Sat 9:00 AM–2:00 PM, closed Sunday). Free valet parking is available. "
            f"Please let me know if you need anything else or would like to request an appointment."
        )

    return (
        "Sorry, I could not clearly determine your request from the recording. "
        "Could you please clarify whether you want to book, cancel, or reschedule an appointment, "
        "ask a question, or request a callback?"
    )
