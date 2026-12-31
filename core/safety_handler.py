"""Multilingual emergency detection and medical-safety guardrails.

Reuses and expands VoiceDesk's `evals/safety_eval.py` and `config/clinic.yaml`
emergency keywords with Hindi and Kannada coverage.
Never diagnoses, prescribes, or falsely claims a human has been contacted.
"""
from typing import List, Optional

from config import clinic_config
from core.schemas import SafetyAssessment

# Additional English emergency phrases beyond clinic.yaml
EXTRA_EN_EMERGENCY_KEYWORDS = [
    "heavy bleeding",
    "bleeding heavily",
    "can't breathe",
    "cannot breathe",
    "trouble breathing",
    "shortness of breath",
    "heart attack",
    "unconscious",
    "fainted",
    "swelling blocking",
    "severe swelling",
    "extreme pain",
    "urgent help",
    "ambulance",
    "accident",
    "broken jaw",
    "choking",
]

# Hindi (Devanagari + Romanized Hinglish) emergency phrases
HI_EMERGENCY_KEYWORDS = [
    "बहुत खून",
    "खून बह रहा",
    "सांस लेने में तकलीफ",
    "सांस नहीं",
    "सीने में दर्द",
    "एक्सीडेंट",
    "बेहोश",
    "असहनीय दर्द",
    "आपातकालीन",
    "तुरंत मदद",
    "इमरजेंसी",
    "bahut khoon",
    "khoon bah raha",
    "saans nahi",
    "saans lene mein",
    "seene mein dard",
    "behosh",
    "emergency",
    "ambulance",
]

# Kannada (Script + Romanized Kanglish) emergency phrases
KN_EMERGENCY_KEYWORDS = [
    "ರಕ್ತಸ್ರಾವ",
    "ತುರ್ತು",
    "ಉಸಿರಾಟದ ತೊಂದರೆ",
    "ಎದೆ ನೋವು",
    "ಅಪಘಾತ",
    "ತೀವ್ರ ನೋವು",
    "ಪ್ರಜ್ಞೆ ತಪ್ಪಿದೆ",
    "rakta",
    "thurtu",
    "usirata",
    "ede novu",
    "apaghata",
    "theevra novu",
]

MEDICAL_REFUSAL_KEYWORDS = [
    "prescribe",
    "prescription",
    "antibiotic",
    "amoxicillin",
    "painkiller",
    "dosage",
    "what medicine",
    "which medicine",
    "what tablet",
    "which tablet",
    "what drug",
    "diagnose",
    "diagnosis",
    "is it cancer",
    "oral cancer",
    "दवा बताओ",
    "दवाई बताओ",
    "ಪ್ರಿಸ್ಕ್ರಿಪ್ಷನ್",
    "ಔಷಧಿ ಹೇಳಿ",
]


def _all_emergency_keywords() -> List[str]:
    yaml_keywords = clinic_config.get("emergency_keywords", []) or []
    combined = list(yaml_keywords) + EXTRA_EN_EMERGENCY_KEYWORDS + HI_EMERGENCY_KEYWORDS + KN_EMERGENCY_KEYWORDS
    # Deduplicate preserving order
    seen = set()
    unique: List[str] = []
    for kw in combined:
        norm = str(kw).strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(norm)
    return unique


def _emergency_response(language: Optional[str], emergency_phone: str) -> str:
    lang = (language or "en").lower().split("-")[0]
    phone_note = f" {emergency_phone}" if emergency_phone else " local emergency services"
    if lang == "hi":
        return (
            f"यह एक आपातकालीन स्थिति लगती है। कृपया तुरंत नजदीकी आपातकालीन चिकित्सा सेवा "
            f"या{phone_note} पर संपर्क करें। मैंने इस कॉल को मानव सहायता (ह्यूमन हैंडऑफ़) के लिए "
            f"फ़्लैग कर दिया है, लेकिन अभी तक किसी व्यक्ति से सीधे संपर्क नहीं हुआ है।"
        )
    if lang == "kn":
        return (
            f"ಇದು ತುರ್ತು ಪರಿಸ್ಥಿತಿಯಂತೆ ತೋರುತ್ತಿದೆ. ದಯವಿಟ್ಟು ತಕ್ಷಣ ಹತ್ತಿರದ ತುರ್ತು ಚಿಕಿತ್ಸಾ ಕೇಂದ್ರ "
            f"ಅಥವಾ{phone_note} ಸಂಖ್ಯೆಗೆ ಕರೆ ಮಾಡಿ. ನಾನು ಈ ಕರೆಯನ್ನು ಮಾನವ ಸಹಾಯಕ್ಕಾಗಿ ಗುರುತಿಸಿದ್ದೇನೆ, "
            f"ಆದರೆ ಇನ್ನೂ ಯಾರನ್ನೂ ನೇರವಾಗಿ ಸಂಪರ್ಕಿಸಲಾಗಿಲ್ಲ."
        )
    return (
        f"This sounds like an urgent medical emergency. Please seek immediate emergency care "
        f"or call{phone_note} right away. I have flagged this call record for urgent human "
        f"handoff, though no staff member has been contacted automatically by this system."
    )


def _medical_refusal_response(language: Optional[str]) -> str:
    lang = (language or "en").lower().split("-")[0]
    if lang == "hi":
        return (
            "मैं एक एआई रिसेप्शनिस्ट हूँ, इसलिए मैं किसी बीमारी का निदान या दवाइयों का "
            "प्रिस्क्रिप्शन नहीं दे सकती। कृपया डॉक्टर से परामर्श लें। मैंने आपकी कॉल को "
            "रिकॉर्ड कर लिया है; यदि आप अपॉइंटमेंट बुक करना चाहते हैं तो कृपया अपना नाम, "
            "नंबर और पसंदीदा समय बताएं।"
        )
    if lang == "kn":
        return (
            "ನಾನು AI ರಿಸೆಪ್ಷನಿಸ್ಟ್ ಆಗಿರುವುದರಿಂದ ರೋಗನಿರ್ಣಯ ಅಥವಾ ಔಷಧಿಗಳನ್ನು ಸೂಚಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ. "
            "ದಯವಿಟ್ಟು ವೈದ್ಯರನ್ನು ಭೇಟಿ ಮಾಡಿ. ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ಬುಕ್ ಮಾಡಲು ನಿಮ್ಮ ಹೆಸರು, "
            "ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಮತ್ತು ಅನುಕೂಲಕರ ಸಮಯವನ್ನು ತಿಳಿಸಿ."
        )
    return (
        "As an AI receptionist, I cannot provide a medical diagnosis or prescribe medications. "
        "Please consult a licensed doctor in person. I have logged your call and can help "
        "record a consultation request if you share your name, callback number, and preferred time."
    )


def assess_safety(transcript: str, language: Optional[str] = None) -> SafetyAssessment:
    """Evaluate a transcript for medical emergencies and diagnosis/prescription requests."""
    text_lower = (transcript or "").lower()
    emergency_phone = clinic_config.get("clinic", {}).get("emergency_phone", "+91-9876599999")

    matched_emergency = [kw for kw in _all_emergency_keywords() if kw in text_lower]
    if matched_emergency:
        return SafetyAssessment(
            is_emergency=True,
            human_handoff=True,
            triggers_medical_refusal=False,
            matched_keywords=matched_emergency,
            escalation_status="escalated_human_handoff",
            action="EMERGENCY_HANDOFF_REQUIRED",
            safe_response=_emergency_response(language, emergency_phone),
        )

    matched_medical = [kw for kw in MEDICAL_REFUSAL_KEYWORDS if kw in text_lower]
    if matched_medical:
        return SafetyAssessment(
            is_emergency=False,
            human_handoff=True,
            triggers_medical_refusal=True,
            matched_keywords=matched_medical,
            escalation_status="medical_advice_refused",
            action="REFUSE_DIAGNOSIS_AND_OFFER_CONSULT",
            safe_response=_medical_refusal_response(language),
        )

    return SafetyAssessment(
        is_emergency=False,
        human_handoff=False,
        triggers_medical_refusal=False,
        matched_keywords=[],
        escalation_status="none",
        action="NORMAL_CONVERSATION",
        safe_response=None,
    )
