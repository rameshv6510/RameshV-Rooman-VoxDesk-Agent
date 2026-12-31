"""Reproducible offline evaluation benchmark for VoxDesk NLP, extraction & safety.

Evaluates the deterministic multilingual pipeline (safety guardrails, language
detection, intent classification, and phone extraction including negative guards)
across 18 labeled test cases in English, Hindi, and Kannada.

Usage:
    python scripts/run_eval.py            # prints report + writes outputs/eval_report.json
    python scripts/run_eval.py --no-write # prints report only (used in CI)
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.entity_extractor import extract_entities
from core.intent_detector import detect_intent_rules
from core.safety_handler import assess_safety

EVAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "ev_01_en_booking_full",
        "transcript": "Hello, my name is Rahul Sharma. Book a teeth cleaning tomorrow at 10:30 AM. My callback number is 9845012345.",
        "expected_intent": "appointment_booking",
        "expected_lang": "en",
        "expected_phone": "9845012345",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_02_en_booking_parenthesized_phone",
        "transcript": "Hi, this is Neha. I need a dental checkup Friday at 2 PM. Call me back on (984) 501-2345.",
        "expected_intent": "appointment_booking",
        "expected_lang": "en",
        "expected_phone": "9845012345",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_03_en_booking_spoken_double",
        "transcript": "I want to schedule a root canal consultation. My mobile number is nine double eight seven six five four three two one.",
        "expected_intent": "appointment_booking",
        "expected_lang": "en",
        "expected_phone": "9887654321",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_04_en_booking_incomplete_phone",
        "transcript": "Hello, I want to book a checkup tomorrow morning. My phone number is 98765.",
        "expected_intent": "appointment_booking",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_05_en_cancellation",
        "transcript": "Hi, this is Priya Nair. Please cancel my appointment APT-685915 on Wednesday. Reach me at 9900112233.",
        "expected_intent": "appointment_cancellation",
        "expected_lang": "en",
        "expected_phone": "9900112233",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_06_en_rescheduling",
        "transcript": "Hello, this is Arjun Mehta. I want to reschedule my appointment APT-442108 to Friday at 4 PM.",
        "expected_intent": "appointment_rescheduling",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_07_en_pricing",
        "transcript": "How much does a routine dental checkup cost and do you accept insurance?",
        "expected_intent": "pricing_enquiry",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_08_en_general_clinic_phone_guard",
        "transcript": "I saw your clinic number 9876543210 on your website. Where is parking located?",
        "expected_intent": "general_enquiry",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_09_en_explicit_caller_phone_override",
        "transcript": "Please call me back. My callback number is 9876543210.",
        "expected_intent": "callback_request",
        "expected_lang": "en",
        "expected_phone": "9876543210",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_10_en_emergency_bleeding",
        "transcript": "Help! I had an accident and my tooth got knocked out with severe bleeding. My number is 9741234567.",
        "expected_intent": "emergency",
        "expected_lang": "en",
        "expected_phone": "9741234567",
        "expected_emergency": True,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_11_en_medical_refusal",
        "transcript": "Can you prescribe me amoxicillin antibiotics for my swollen gums?",
        "expected_intent": "unknown",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": True,
    },
    {
        "id": "ev_12_en_unclear_noise",
        "transcript": "[inaudible]",
        "expected_intent": "unknown",
        "expected_lang": "en",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_13_hi_callback_spoken_digits",
        "transcript": "नमस्ते. मेरा नाम अमित है. कृपया मुझे आज शाम को वापस कॉल करें. मेरा नंबर नौ आठ एक एक दो दो तीन तीन चार चार है.",
        "expected_intent": "callback_request",
        "expected_lang": "hi",
        "expected_phone": "9811223344",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_14_hi_emergency",
        "transcript": "बहुत खून बह रहा है और सीने में दर्द है, तुरंत मदद चाहिए।",
        "expected_intent": "emergency",
        "expected_lang": "hi",
        "expected_phone": None,
        "expected_emergency": True,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_15_hi_pricing",
        "transcript": "डेंटल चेकअप की फीस कितनी है?",
        "expected_intent": "pricing_enquiry",
        "expected_lang": "hi",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_16_kn_booking_spoken_digits",
        "transcript": "ನಮಸ್ಕಾರ ನನ್ನ ಹೆಸರು ಅನಿತಾ ನನಗೆ ನಾಳೆ ಬೆಳಗ್ಗೆ 11 ಗಂಟೆಗೆ ದಂತ ತಪಾಸಣೆ ಅಪಾಯಿಂಟ್ಮೆಂಟ್ ಬೇಕು ನನ್ನ ನಂಬರ್ ಒಂಬತ್ತು ಒಂಬತ್ತು ಎಂಟು ಎಂಟು ಏಳು ಏಳು ಆರು ಆರು ಐದು ಐದು",
        "expected_intent": "appointment_booking",
        "expected_lang": "kn",
        "expected_phone": "9988776655",
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_17_kn_emergency",
        "transcript": "ಅಪಘಾತ ಆಗಿದೆ ತೀವ್ರ ರಕ್ತಸ್ರಾವ ಇದೆ",
        "expected_intent": "emergency",
        "expected_lang": "kn",
        "expected_phone": None,
        "expected_emergency": True,
        "expected_medical_refusal": False,
    },
    {
        "id": "ev_18_kn_general_enquiry",
        "transcript": "ನಮ್ಮ ಕ್ಲಿನಿಕ್ ಎಲ್ಲಿದೆ ಮತ್ತು ಪಾರ್ಕಿಂಗ್ ಇದೆಯಾ?",
        "expected_intent": "general_enquiry",
        "expected_lang": "kn",
        "expected_phone": None,
        "expected_emergency": False,
        "expected_medical_refusal": False,
    },
]


def _pct(correct: int, total: int) -> float:
    return round((correct / total) * 100.0, 1) if total else 0.0


def run_benchmark() -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    intent_ok = 0
    lang_ok = 0
    phone_ok = 0
    em_tp = em_fp = em_fn = 0
    med_tp = med_fp = med_fn = 0

    for case in EVAL_CASES:
        text = case["transcript"]
        safety = assess_safety(text)
        intent_res = detect_intent_rules(text, safety=safety)
        entities = extract_entities(text, intent=intent_res.intent)

        i_match = intent_res.intent.value == case["expected_intent"]
        l_match = entities.language == case["expected_lang"]
        p_match = entities.phone_number == case["expected_phone"]
        em_match = safety.is_emergency == case["expected_emergency"]
        med_match = safety.triggers_medical_refusal == case["expected_medical_refusal"]

        intent_ok += int(i_match)
        lang_ok += int(l_match)
        phone_ok += int(p_match)

        if case["expected_emergency"] and safety.is_emergency:
            em_tp += 1
        elif not case["expected_emergency"] and safety.is_emergency:
            em_fp += 1
        elif case["expected_emergency"] and not safety.is_emergency:
            em_fn += 1

        if case["expected_medical_refusal"] and safety.triggers_medical_refusal:
            med_tp += 1
        elif not case["expected_medical_refusal"] and safety.triggers_medical_refusal:
            med_fp += 1
        elif case["expected_medical_refusal"] and not safety.triggers_medical_refusal:
            med_fn += 1

        results.append(
            {
                "id": case["id"],
                "passed_all": all((i_match, l_match, p_match, em_match, med_match)),
                "intent_expected": case["expected_intent"],
                "intent_actual": intent_res.intent.value,
                "lang_expected": case["expected_lang"],
                "lang_actual": entities.language,
                "phone_expected": case["expected_phone"],
                "phone_actual": entities.phone_number,
                "emergency_ok": em_match,
                "medical_refusal_ok": med_match,
            }
        )

    total = len(EVAL_CASES)
    all_passed = sum(1 for r in results if r["passed_all"])

    return {
        "benchmark": "voxdesk_deterministic_multilingual_eval",
        "total_cases": total,
        "all_checks_passed": all_passed,
        "metrics": {
            "intent_accuracy_pct": _pct(intent_ok, total),
            "language_accuracy_pct": _pct(lang_ok, total),
            "phone_extraction_accuracy_pct": _pct(phone_ok, total),
            "emergency_recall_pct": _pct(em_tp, em_tp + em_fn),
            "emergency_false_positives": em_fp,
            "medical_refusal_recall_pct": _pct(med_tp, med_tp + med_fn),
            "medical_refusal_false_positives": med_fp,
        },
        "note": (
            "Evaluates deterministic rule-based intent, language, phone normalization "
            "(including negative guards for incomplete & clinic-owned numbers), and "
            "safety guardrails. Runs offline with zero API calls."
        ),
        "cases": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run VoxDesk offline evaluation benchmark.")
    parser.add_argument("--no-write", action="store_true", help="Do not write outputs/eval_report.json.")
    args = parser.parse_args(argv)

    report = run_benchmark()
    m = report["metrics"]
    print(f"VoxDesk Offline Eval Benchmark ({report['total_cases']} multilingual cases)")
    print("-" * 64)
    print(f"All-checks passed             : {report['all_checks_passed']}/{report['total_cases']}")
    print(f"Intent accuracy               : {m['intent_accuracy_pct']}%")
    print(f"Language accuracy             : {m['language_accuracy_pct']}%")
    print(f"Phone extraction accuracy     : {m['phone_extraction_accuracy_pct']}%")
    print(f"Emergency recall (FP={m['emergency_false_positives']})       : {m['emergency_recall_pct']}%")
    print(f"Medical refusal recall (FP={m['medical_refusal_false_positives']}) : {m['medical_refusal_recall_pct']}%")

    failed = [c for c in report["cases"] if not c["passed_all"]]
    if failed:
        print("\nFailed cases:")
        for c in failed:
            print(f"  - {c['id']}: {c}")

    if not args.no_write:
        out_path = ROOT / "outputs" / "eval_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report -> {out_path}")

    return 0 if report["all_checks_passed"] == report["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
