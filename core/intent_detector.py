"""Caller intent detection using structured LLM output + multilingual rule fallback.

Supports all 8 VoxDesk intents and returns `unknown` whenever intent is unclear
rather than fabricating a classification.
"""
import re
from typing import Dict, List, Optional, Tuple

from core.llm_client import call_llm_json
from core.schemas import CallIntent, IntentResult, SafetyAssessment

# Multilingual keyword patterns ordered by specificity (used as rule fallback
# and for sanity validation).
INTENT_PATTERNS: Dict[CallIntent, List[str]] = {
    CallIntent.APPOINTMENT_CANCELLATION: [
        "cancel",
        "cancellation",
        "call off",
        "drop my appointment",
        "remove my appointment",
        "रद्द",
        "कैंसल",
        "cancel maadi",
        "cancel maadbeku",
        "ರದ್ದು",
        "ರದ್ದುಮಾಡಿ",
        "ರದ್ದುಗೊಳಿಸಿ",
    ],
    CallIntent.APPOINTMENT_RESCHEDULING: [
        "reschedule",
        "postpone",
        "move my appointment",
        "change my appointment",
        "change the time",
        "change the date",
        "shift my appointment",
        "another time",
        "different time",
        "रीशेड्यूल",
        "समय बदल",
        "तारीख बदल",
        "ಬದಲಾಯಿಸಿ",
        "ಮುಂದೂಡಿ",
        "samaya badalisi",
    ],
    CallIntent.CALLBACK_REQUEST: [
        "call me back",
        "call back",
        "callback",
        "give me a call",
        "ring me back",
        "return my call",
        "have someone call",
        "ask the doctor to call",
        "वापस कॉल",
        "कॉल बैक",
        "ವಾಪಸ್ ಕರೆ",
        "ಕಾಲ್ ಬ್ಯಾಕ್",
        "wapas call",
        "call maadi",
    ],
    CallIntent.PRICING_ENQUIRY: [
        "cost",
        "price",
        "pricing",
        "fee",
        "fees",
        "charge",
        "charges",
        "how much",
        "rate",
        "rates",
        "emi",
        "insurance",
        "cashless",
        "फीस",
        "कीमत",
        "खर्च",
        "कितने पैसे",
        "कितना लगेगा",
        "ಶುಲ್ಕ",
        "ಬೆಲೆ",
        "ಖರ್ಚು",
        "ಎಷ್ಟು",
        "fees eshtu",
    ],
    CallIntent.APPOINTMENT_BOOKING: [
        "book",
        "booking",
        "schedule",
        "make an appointment",
        "need an appointment",
        "want an appointment",
        "appointment",
        "slot",
        "consult",
        "consultation",
        "checkup",
        "check-up",
        "check up",
        "visit",
        "cleaning",
        "root canal",
        "अपॉइंटमेंट",
        "बुक",
        "दिखाना है",
        "चेकअप",
        "ಅಪಾಯಿಂಟ್",
        "ಬುಕ್",
        "ತಪಾಸಣೆ",
        "ಚೆಕಪ್",
        "book maadi",
        "appointment beku",
    ],
    CallIntent.GENERAL_ENQUIRY: [
        "where",
        "location",
        "address",
        "parking",
        "metro",
        "direction",
        "hours",
        "timing",
        "timings",
        "open",
        "closed",
        "available",
        "doctor",
        "doctors",
        "services",
        "what services",
        "information",
        "enquiry",
        "inquiry",
        "do you have",
        "do you offer",
        "कहाँ",
        "पता",
        "पार्किंग",
        "समय",
        "खुला",
        "डॉक्टर",
        "ಎಲ್ಲಿದೆ",
        "ವಿಳಾಸ",
        "ಪಾರ್ಕಿಂಗ್",
        "ಸಮಯ",
        "ತೆರೆದಿ",
        "ಡಾಕ್ಟರ್",
        "ellide",
        "ideya",
        "iddare",
        "toothache",
        "tooth pain",
        "hallu novu",
        "daant dard",
    ],
}

VALID_INTENTS = {i.value for i in CallIntent}


def detect_intent_rules(
    transcript: str,
    safety: Optional[SafetyAssessment] = None,
) -> IntentResult:
    """Deterministic multilingual keyword-based intent classifier."""
    if safety and safety.is_emergency:
        return IntentResult(
            intent=CallIntent.EMERGENCY,
            confidence=0.98,
            reasoning=f"Emergency guardrail matched: {', '.join(safety.matched_keywords[:3])}",
            provider="safety_guardrail",
        )

    text = (transcript or "").strip()
    if len(text) < 4:
        return IntentResult(
            intent=CallIntent.UNKNOWN,
            confidence=0.1,
            reasoning="Transcript too short or empty to determine intent.",
            provider="rule_based",
        )

    text_lower = text.lower()
    # Filter out obvious noise/unclear placeholder transcripts
    unclear_markers = [
        r"^\[?(inaudible|unclear|unintelligible|silence|noise|static)\]?[\.\!\s]*$",
        r"^[\.\,\?\!\s\-_]+$",
    ]
    if any(re.match(pat, text_lower) for pat in unclear_markers):
        return IntentResult(
            intent=CallIntent.UNKNOWN,
            confidence=0.15,
            reasoning="Transcript contains unclear or inaudible audio markers.",
            provider="rule_based",
        )

    scores: Dict[CallIntent, List[str]] = {}
    for intent, keywords in INTENT_PATTERNS.items():
        matched = [kw for kw in keywords if kw in text_lower]
        if matched:
            scores[intent] = matched

    if not scores:
        return IntentResult(
            intent=CallIntent.UNKNOWN,
            confidence=0.25,
            reasoning="No clear intent keywords detected; avoiding speculative classification.",
            provider="rule_based",
        )

    # Priority order breaks ties safely (cancellation/rescheduling override generic "appointment").
    priority = [
        CallIntent.APPOINTMENT_CANCELLATION,
        CallIntent.APPOINTMENT_RESCHEDULING,
        CallIntent.CALLBACK_REQUEST,
        CallIntent.PRICING_ENQUIRY,
        CallIntent.APPOINTMENT_BOOKING,
        CallIntent.GENERAL_ENQUIRY,
    ]
    best_intent = max(
        scores.keys(),
        key=lambda i: (
            # Prefer explicit override intents when matched
            2 if i in (CallIntent.APPOINTMENT_CANCELLATION, CallIntent.APPOINTMENT_RESCHEDULING, CallIntent.CALLBACK_REQUEST) else 1,
            len(scores[i]),
            -priority.index(i),
        ),
    )
    matched = scores[best_intent]
    # Keep confidence honest and calibrated for rule-based detection
    confidence = min(0.92, 0.62 + 0.1 * (len(matched) - 1))

    return IntentResult(
        intent=best_intent,
        confidence=round(confidence, 2),
        reasoning=f"Matched intent cues: {', '.join(matched[:4])}",
        provider="rule_based",
    )


def _normalize_intent(raw: Optional[str]) -> CallIntent:
    if not raw:
        return CallIntent.UNKNOWN
    cleaned = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "book_appointment": "appointment_booking",
        "booking": "appointment_booking",
        "cancel_appointment": "appointment_cancellation",
        "cancellation": "appointment_cancellation",
        "reschedule_appointment": "appointment_rescheduling",
        "rescheduling": "appointment_rescheduling",
        "general_inquiry": "general_enquiry",
        "pricing_inquiry": "pricing_enquiry",
        "price_enquiry": "pricing_enquiry",
        "callback": "callback_request",
        "urgent": "emergency",
        "other": "unknown",
    }
    cleaned = aliases.get(cleaned, cleaned)
    if cleaned in VALID_INTENTS:
        return CallIntent(cleaned)
    return CallIntent.UNKNOWN


def detect_intent_from_llm_payload(
    llm_data: Optional[Dict],
    provider_label: str,
    transcript: str,
    safety: Optional[SafetyAssessment] = None,
) -> IntentResult:
    """Combine safety guardrail, LLM intent output, and rule-based fallback."""
    if safety and safety.is_emergency:
        return IntentResult(
            intent=CallIntent.EMERGENCY,
            confidence=0.98,
            reasoning=f"Emergency guardrail matched: {', '.join(safety.matched_keywords[:3])}",
            provider="safety_guardrail",
        )

    if llm_data and "intent" in llm_data:
        intent = _normalize_intent(llm_data.get("intent"))
        raw_conf = llm_data.get("intent_confidence") or llm_data.get("confidence")
        try:
            conf = max(0.0, min(1.0, float(raw_conf))) if raw_conf is not None else 0.75
        except (TypeError, ValueError):
            conf = 0.75
        reasoning = str(llm_data.get("intent_reasoning") or f"Classified by {provider_label}")
        return IntentResult(
            intent=intent,
            confidence=round(conf, 2),
            reasoning=reasoning[:240],
            provider=provider_label,
        )

    return detect_intent_rules(transcript, safety=safety)


def detect_intent(
    transcript: str,
    safety: Optional[SafetyAssessment] = None,
    use_llm: bool = True,
) -> IntentResult:
    """Standalone intent detector usable outside the full extraction pipeline."""
    if safety and safety.is_emergency:
        return detect_intent_rules(transcript, safety=safety)

    if not use_llm:
        return detect_intent_rules(transcript, safety=safety)

    prompt_messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Classify the caller's primary intent for a clinic receptionist. "
                "Allowed intents: appointment_booking, appointment_cancellation, "
                "appointment_rescheduling, general_enquiry, pricing_enquiry, "
                "callback_request, emergency, unknown. "
                "If the transcript is unclear, incomplete, or unrelated, return 'unknown'. "
                "Respond ONLY with JSON: "
                '{"intent": "...", "intent_confidence": 0.0, "intent_reasoning": "..."}'
            ),
        },
        {"role": "user", "content": f"Caller transcript:\n{transcript}"},
    ]
    llm_data, provider_label = call_llm_json(prompt_messages, max_tokens=200)
    return detect_intent_from_llm_payload(llm_data, provider_label, transcript, safety=safety)
