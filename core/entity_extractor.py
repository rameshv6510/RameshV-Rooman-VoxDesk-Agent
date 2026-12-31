"""Structured entity extraction with spoken-digit phone normalization and safety checks.

Rules enforced strictly:
- Never fabricate missing caller names, dates, times, or phone numbers.
- Never guess incomplete phone numbers (<10 digits -> null + incomplete_phone_detected=True).
- Do not treat the clinic's own phone number as the caller's callback number unless
  the context explicitly identifies it as the caller's number.
- Supports English, Hindi, and Kannada scripts and Romanized phrases.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from config import clinic_config, get_clinic_phone_digits
from core.schemas import CallIntent, ExtractedEntities

# Spoken digit words -> digit character (English + common Hindi/Kannada transliterations)
SPOKEN_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "shunya": "0", "sonne": "0",
    "one": "1", "ek": "1", "ondu": "1",
    "two": "2", "do": "2", "eradu": "2",
    "three": "3", "teen": "3", "mooru": "3",
    "four": "4", "char": "4", "naalku": "4",
    "five": "5", "paanch": "5", "panch": "5", "aidu": "5",
    "six": "6", "chhe": "6", "che": "6", "aaru": "6",
    "seven": "7", "saat": "7", "elu": "7",
    "eight": "8", "aath": "8", "entu": "8",
    "nine": "9", "nau": "9", "ombattu": "9",
    # Hindi (Devanagari) spoken digits
    "शून्य": "0", "जीरो": "0", "ज़िरो": "0",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पांच": "5", "पाँच": "5",
    "छह": "6", "छे": "6", "छः": "6",
    "सात": "7",
    "आठ": "8",
    "नौ": "9",
    # Kannada spoken digits
    "ಸೊನ್ನೆ": "0", "ಶೂನ್ಯ": "0", "ಜೀರೋ": "0",
    "ಒಂದು": "1",
    "ಎರಡು": "2",
    "ಮೂರು": "3",
    "ನಾಲ್ಕು": "4",
    "ಐದು": "5",
    "ಆರು": "6",
    "ಏಳು": "7",
    "ಎಂಟು": "8",
    "ಒಂಬತ್ತು": "9",
}

MULTIPLIERS = {"double": 2, "triple": 3}

# Cues indicating a number belongs to the caller
CALLER_PHONE_CUES = (
    "my number",
    "my phone",
    "my mobile",
    "my contact",
    "callback number",
    "call back number",
    "callback is",
    "call me back",
    "call me at",
    "call me on",
    "reach me at",
    "reach me on",
    "contact me at",
    "contact me on",
    "number is",
    "phone is",
    "mobile is",
    "phone number is",
    "मेरा नंबर",
    "मेरा मोबाइल",
    "मेरा फोन",
    "कॉल करें",
    "ನನ್ನ ನಂಬರ್",
    "ನನ್ನ ಸಂಖ್ಯೆ",
    "ಮೊಬೈಲ್ ಸಂಖ್ಯೆ",
    "ನಂಬರ್",
)

# Cues indicating a number belongs to the clinic (NOT the caller)
CLINIC_PHONE_CUES = (
    "clinic number",
    "clinic's number",
    "your number",
    "your phone",
    "your website",
    "you listed",
    "found on",
    "listed on",
    "called on",
    "dialed",
    "dialled",
    "helpline",
    "emergency number",
    "hospital number",
    "office number",
    "reception number",
)


def detect_language(transcript: str, stt_language: Optional[str] = None) -> str:
    """Detect language from Unicode script first, then STT tag / Romanized cues."""
    text = transcript or ""
    # Script-based detection is high confidence and zero cost
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"

    # Romanized Kannada / Hindi cues (only when strong markers appear)
    lower = text.lower()
    kn_roman = ("namaskara", "ellide", "maadabeku", "novagittide", "hallu", "iddare", "ideya", "thilisi", "maadi", "beku")
    hi_roman = ("namaste", "mujhe", "mera naam", "chahiye", "daant dard", "kya hai", "kitna", "karna hai", "baje", "kal subah")
    if sum(1 for w in kn_roman if w in lower) >= 2:
        return "kn"
    if sum(1 for w in hi_roman if w in lower) >= 2:
        return "hi"

    if stt_language:
        norm = stt_language.strip().lower().split("-")[0]
        if norm and norm not in ("multi", "auto"):
            return norm

    return "en"


def _words_to_digit_runs(text: str) -> List[Tuple[str, int, int]]:
    """Find contiguous runs of spoken digits across English, Hindi, and Kannada."""
    # Split on whitespace and strip edge punctuation so Indic matras stay intact.
    tokens: List[Tuple[str, int, int]] = []
    for m in re.finditer(r"\S+", text):
        raw = m.group(0)
        stripped = raw.strip(".,!?;:।|()[]{}\"'")
        if not stripped:
            continue
        lead = len(raw) - len(raw.lstrip(".,!?;:।|()[]{}\"'"))
        start = m.start() + lead
        end = start + len(stripped)
        tokens.append((stripped, start, end))
    runs: List[Tuple[str, int, int]] = []

    i = 0
    while i < len(tokens):
        word, start, end = tokens[i]
        wl = word.lower()
        if wl in SPOKEN_DIGITS or wl in MULTIPLIERS or word.isdigit():
            digits: List[str] = []
            run_start = start
            run_end = end
            j = i
            while j < len(tokens):
                tok, ts, te = tokens[j]
                tl = tok.lower()
                if tl in MULTIPLIERS and j + 1 < len(tokens):
                    nxt = tokens[j + 1][0].lower()
                    if nxt in SPOKEN_DIGITS:
                        digits.append(SPOKEN_DIGITS[nxt] * MULTIPLIERS[tl])
                        run_end = tokens[j + 1][2]
                        j += 2
                        continue
                    if nxt.isdigit() and len(nxt) == 1:
                        digits.append(nxt * MULTIPLIERS[tl])
                        run_end = tokens[j + 1][2]
                        j += 2
                        continue
                    break
                if tl in SPOKEN_DIGITS:
                    digits.append(SPOKEN_DIGITS[tl])
                    run_end = te
                    j += 1
                    continue
                if tok.isdigit():
                    # Stop if separated by non-phone punctuation or clearly a time/year marker
                    if j > i and len(tok) > 10:
                        break
                    prev_gap = text[run_end:ts]
                    if j > i and any(ch in prev_gap for ch in ".!?;:"):
                        break
                    digits.append(tok)
                    run_end = te
                    j += 1
                    continue
                # Skip tiny filler words like "and" / "-" inside spoken number? Keep strict.
                break

            joined = "".join(digits)
            if len(joined) >= 4:
                runs.append((joined, run_start, run_end))
            i = max(j, i + 1)
        else:
            i += 1
    return runs


def _classify_phone_context(text: str, start: int, end: int) -> str:
    """Return 'clinic', 'caller', or 'neutral' based on surrounding words."""
    prefix = text[max(0, start - 60) : start].lower()
    suffix = text[end : min(len(text), end + 30)].lower()
    window = prefix + " " + suffix

    clinic_pos = max((prefix.rfind(cue) for cue in CLINIC_PHONE_CUES), default=-1)
    caller_pos = max((prefix.rfind(cue) for cue in CALLER_PHONE_CUES), default=-1)

    if clinic_pos > caller_pos:
        return "clinic"
    if caller_pos >= 0:
        return "caller"
    if any(cue in suffix for cue in ("is my number", "is my mobile", "is my phone")):
        return "caller"
    if any(cue in window for cue in CLINIC_PHONE_CUES):
        return "clinic"
    return "neutral"


def extract_phone_number(transcript: str) -> Tuple[Optional[str], Optional[float], bool, List[str]]:
    """Extract and normalize a caller callback phone number safely.

    Returns: (normalized_phone, confidence, incomplete_detected, notes)
    """
    notes: List[str] = []
    if not transcript:
        return None, None, False, notes

    clinic_numbers = set(get_clinic_phone_digits(clinic_config))
    candidates: List[Tuple[str, int, int, str, str]] = []

    # 1. Formatted numeric phone sequences (e.g., +91 98765-43210, (984) 501-2345, 98765 43210)
    for m in re.finditer(r"(?:\+?91[\s\-]?)?\(?\d{2,4}\)?[\s\-]?(?:\d[\s\-]?){2,12}\d", transcript):
        raw = m.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        # Skip obvious ISO dates like 2026-10-15 or times like 10:30
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", raw):
            continue
        if ":" in raw:
            continue
        if len(digits) >= 4:
            ctx = _classify_phone_context(transcript, m.start(), m.end())
            candidates.append((digits, m.start(), m.end(), ctx, "numeric"))

    # 2. Spoken digit runs (e.g., "nine eight seven six five four three two one zero")
    for digits, start, end in _words_to_digit_runs(transcript):
        # Avoid exact duplicates already captured numerically
        if any(s <= start and end <= e and d == digits for d, s, e, _, _ in candidates):
            continue
        ctx = _classify_phone_context(transcript, start, end)
        candidates.append((digits, start, end, ctx, "spoken"))

    # Prioritize caller-context candidates, then neutral; skip clinic-context numbers
    incomplete_found = False
    best_valid: Optional[Tuple[str, float, str]] = None

    for digits, start, end, ctx, mode in candidates:
        if ctx == "clinic":
            notes.append(f"Ignored number ({digits[-4:].rjust(len(digits), '*')}) attributed to clinic context.")
            continue

        # Normalize Indian country code +91 / leading 0
        normalized = digits
        if len(normalized) == 12 and normalized.startswith("91"):
            normalized = normalized[2:]
        elif len(normalized) == 11 and normalized.startswith("0"):
            normalized = normalized[1:]

        if len(normalized) == 10:
            # Guard against treating clinic phone number as caller phone without explicit caller ownership
            if normalized in clinic_numbers and ctx != "caller":
                notes.append("Ignored ambiguous number matching clinic phone number (no caller ownership cue).")
                continue
            if normalized in clinic_numbers and ctx == "caller":
                notes.append("Number matches clinic listing but explicitly identified by caller as callback number.")

            conf = 0.95 if mode == "numeric" and ctx == "caller" else 0.88 if mode == "numeric" else 0.82
            # Prefer caller-context valid number over neutral
            if best_valid is None or ctx == "caller":
                best_valid = (normalized, conf, mode)
                if ctx == "caller":
                    break
        elif 4 <= len(normalized) < 10:
            # Check if it's an appointment ID like APT-685915 (preceded by APT-)
            prefix = transcript[max(0, start - 6) : start].upper()
            if "APT" in prefix:
                continue
            # Ignore standalone 4-digit years like 2026
            if len(normalized) == 4 and normalized.startswith(("19", "20")):
                continue
            # Treat as incomplete phone only if in caller/phone context or >= 5 digits
            if ctx == "caller" or len(normalized) >= 5:
                incomplete_found = True
                notes.append(f"Incomplete phone number detected ({len(normalized)} digits); left as null.")
        elif len(normalized) > 10:
            # Ambiguous over-long digit sequence (could be misheard or non-phone ID)
            incomplete_found = True
            notes.append(f"Ambiguous phone digit sequence ({len(normalized)} digits); left as null.")

    if best_valid:
        phone, conf, mode = best_valid
        # Drop any noisy partial-match notes when a valid 10-digit number was resolved.
        cleaned_notes = [n for n in notes if not n.startswith("Incomplete phone number detected")]
        if mode == "spoken":
            cleaned_notes.append("Normalized callback phone number from spoken digits.")
        return phone, conf, False, cleaned_notes

    return None, None, incomplete_found, notes


def extract_caller_name(transcript: str) -> Optional[str]:
    """Rule-based caller name extraction covering English, Hindi, and Kannada."""
    if not transcript:
        return None

    stop_words = {
        "calling", "here", "booking", "looking", "asking", "trying", "having",
        "very", "not", "fine", "good", "interested", "available", "facing",
        "suffering", "experiencing", "from", "the", "a", "an", "and", "or",
        "today", "tomorrow", "yesterday", "morning", "evening", "afternoon",
        "want", "wanted", "need", "needed", "would", "please", "sorry",
        "dental", "smilecare", "doctor", "dr", "speaking",
        "है", "हूँ", "हूं", "से", "को", "ಬोल",
    }

    en_patterns = [
        r"(?:my name is|this is|i am|i'm|caller is|name is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        r"(?:my name is|this is|i am|i'm|name is)\s+([a-z]{2,20}(?:\s+[a-z]{2,20})?)",
    ]
    for pat in en_patterns:
        m = re.search(pat, transcript, flags=re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            parts = candidate.split()
            filtered = []
            for p in parts:
                if p.lower() in stop_words:
                    break
                filtered.append(p)
            if filtered:
                # Reject single generic lowercase greetings/pronouns
                name = " ".join(w.capitalize() for w in filtered[:2])
                if name.lower() not in stop_words and len(name) >= 2:
                    return name

    # Hindi: "मेरा नाम राहुल है" / "मैं प्रिया बोल रही हूँ"
    hi_match = re.search(r"मेरा नाम\s+([^\s,।.!?]+(?:\s+[^\s,।.!?]+)?)\s+है", transcript)
    if hi_match:
        return hi_match.group(1).strip()
    hi_roman = re.search(r"mera naam\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+hai", transcript, flags=re.IGNORECASE)
    if hi_roman:
        return " ".join(w.capitalize() for w in hi_roman.group(1).split()[:2])

    # Kannada: "ನನ್ನ ಹೆಸರು ರಾಹುಲ್" / "ನಾನು ಅನಿತಾ ಮಾತನಾಡುತ್ತಿದ್ದೇನೆ"
    kn_match = re.search(r"ನನ್ನ ಹೆಸರು\s+([^\s,।.!?]+(?:\s+[^\s,।.!?]+)?)", transcript)
    if kn_match:
        raw = kn_match.group(1).strip()
        kn_stops = {"ಎಂದು", "ಅಂತ", "ಆಗಿದೆ", "ನನಗೆ", "ನಾನು", "ನನ್ನ", "ದಯವಿಟ್ಟು", "ಅಪಾಯಿಂಟ್"}
        parts = []
        for p in raw.split():
            if p in kn_stops:
                break
            parts.append(p)
        if parts:
            return " ".join(parts[:2])

    return None


def extract_date(transcript: str) -> Optional[str]:
    """Extract requested date phrase or ISO date without inventing missing dates."""
    if not transcript:
        return None

    # Explicit ISO date
    m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", transcript)
    if m:
        return m.group(1)

    # Numeric DD/MM/YYYY or DD-MM-YYYY
    m = re.search(r"\b(\d{1,2}[/\-]\d{1,2}[/\-]20\d{2})\b", transcript)
    if m:
        return m.group(1)

    # Month name dates (e.g. "October 15", "15th October", "Jan 5")
    months = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    m = re.search(rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+{months}|{months}\s+\d{{1,2}}(?:st|nd|rd|th)?)\b", transcript, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Relative / weekday terms (EN / HI / KN)
    lower = transcript.lower()
    for term in (
        "day after tomorrow",
        "next monday", "next tuesday", "next wednesday", "next thursday",
        "next friday", "next saturday", "next sunday",
        "this monday", "this tuesday", "this wednesday", "this thursday",
        "this friday", "this saturday", "this sunday",
        "tomorrow", "today",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    ):
        if re.search(rf"\b{re.escape(term)}\b", lower):
            return term

    if "परसों" in transcript:
        return "day after tomorrow"
    if "कल" in transcript:
        return "tomorrow"
    if "आज" in transcript:
        return "today"
    if "ನಾಳೆ" in transcript:
        return "tomorrow"
    if "ಇಂದು" in transcript:
        return "today"
    if "ಸೋಮವಾರ" in transcript:
        return "monday"

    return None


def extract_time(transcript: str) -> Optional[str]:
    """Extract requested time expression if explicitly mentioned."""
    if not transcript:
        return None

    # Explicit clock time (e.g. 10:30 AM, 4 pm, 14:30)
    m = re.search(r"\b((?:[01]?\d|2[0-3]):[0-5]\d\s*(?:am|pm|a\.m\.|p\.m\.)?)\b", transcript, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().upper().replace(".", "")

    m = re.search(r"\b((?:1[0-2]|0?[1-9])\s*(?:am|pm|a\.m\.|p\.m\.))\b", transcript, flags=re.IGNORECASE)
    if m:
        return re.sub(r"\s+", " ", m.group(1).strip()).upper().replace(".", "")

    # Hindi: "सुबह 10 बजे", "शाम 5 बजे"
    hi_time = re.search(r"((?:सुबह|दोपहर|शाम)\s*\d{1,2}\s*बजे|\d{1,2}\s*बजे)", transcript)
    if hi_time:
        return hi_time.group(1).strip()

    # Kannada: "ಬೆಳಗ್ಗೆ 10 ಗಂಟೆಗೆ", "ಸಂಜೆ 4 ಗಂಟೆಗೆ"
    kn_time = re.search(r"((?:ಬೆಳಗ್ಗೆ|ಮಧ್ಯಾಹ್ನ|ಸಂಜೆ)\s*\d{1,2}\s*ಗಂಟೆ(?:ಗೆ)?|\d{1,2}\s*ಗಂಟೆ(?:ಗೆ)?)", transcript)
    if kn_time:
        return kn_time.group(1).strip()

    # General time-of-day cues
    lower = transcript.lower()
    for part in ("in the morning", "in the afternoon", "in the evening", "morning", "afternoon", "evening"):
        if re.search(rf"\b{re.escape(part)}\b", lower):
            return part.replace("in the ", "")

    return None


def extract_appointment_id(transcript: str) -> Optional[str]:
    """Extract booking reference like APT-685915 if mentioned."""
    m = re.search(r"\b(APT[\-\s]?[A-Z0-9]{4,8})\b", transcript or "", flags=re.IGNORECASE)
    if m:
        return m.group(1).upper().replace(" ", "-")
    return None


def extract_doctor_and_service(transcript: str) -> Tuple[Optional[str], Optional[str]]:
    """Match doctors and services configured in clinic.yaml."""
    lower = (transcript or "").lower()
    doctor = None
    for doc in clinic_config.get("doctors", []):
        name = doc.get("name", "")
        last_name = name.split()[-1].lower() if name.split() else ""
        first_name = name.split()[1].lower() if len(name.split()) > 1 else ""
        if (first_name and first_name in lower) or (last_name and last_name in lower):
            doctor = name
            break

    service = None
    service_keywords = {
        "root canal": "Root Canal Consultation",
        "cleaning": "Teeth Cleaning and Polishing",
        "polishing": "Teeth Cleaning and Polishing",
        "whitening": "Teeth Whitening",
        "checkup": "Dental Consultation & Checkup",
        "check-up": "Dental Consultation & Checkup",
        "check up": "Dental Consultation & Checkup",
        "consultation": "Dental Consultation & Checkup",
        "implant": "Orthodontics & Implants",
        "braces": "Orthodontics & Implants",
    }
    for kw, label in service_keywords.items():
        if kw in lower:
            service = label
            break
    return doctor, service


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if s.lower() in ("", "null", "none", "n/a", "unknown", "not mentioned", "not provided", "unavailable"):
        return None
    return s


def extract_entities(
    transcript: str,
    intent: CallIntent,
    stt_language: Optional[str] = None,
    llm_data: Optional[Dict[str, Any]] = None,
    caller_name_hint: Optional[str] = None,
) -> ExtractedEntities:
    """Extract structured caller details using safe verification on top of LLM/rules.

    Phone numbers are always verified through `extract_phone_number` so incomplete
    or clinic-owned numbers are never silently accepted from an LLM hallucination.
    """
    notes: List[str] = []
    language = detect_language(transcript, stt_language=stt_language)

    # Rule-based phone extraction (authoritative guardrail)
    rule_phone, rule_phone_conf, incomplete_detected, phone_notes = extract_phone_number(transcript)
    notes.extend(phone_notes)

    llm_name = _clean_optional_str((llm_data or {}).get("caller_name"))
    llm_date = _clean_optional_str((llm_data or {}).get("requested_date"))
    llm_time = _clean_optional_str((llm_data or {}).get("requested_time"))
    llm_lang = _clean_optional_str((llm_data or {}).get("language"))
    llm_service = _clean_optional_str((llm_data or {}).get("service_mentioned"))
    llm_doctor = _clean_optional_str((llm_data or {}).get("doctor_mentioned"))
    llm_appt_id = _clean_optional_str((llm_data or {}).get("appointment_id"))
    llm_phone_raw = _clean_optional_str((llm_data or {}).get("phone_number"))

    # Accept LLM phone ONLY if it passes strict digit & non-clinic verification
    final_phone = rule_phone
    phone_conf = rule_phone_conf
    if final_phone is None and llm_phone_raw and not incomplete_detected:
        llm_digits = re.sub(r"\D", "", llm_phone_raw)
        if len(llm_digits) == 12 and llm_digits.startswith("91"):
            llm_digits = llm_digits[2:]
        clinic_nums = set(get_clinic_phone_digits(clinic_config))
        # Ensure those digits actually appear (or spoken) and aren't fabricated
        raw_digits_in_text = re.sub(r"\D", "", transcript)
        if len(llm_digits) == 10 and llm_digits in raw_digits_in_text and llm_digits not in clinic_nums:
            final_phone = llm_digits
            phone_conf = 0.85
            notes.append("Verified LLM-extracted phone number against transcript.")
        elif llm_digits:
            notes.append("Rejected unverified or incomplete LLM phone candidate.")

    # Caller name: prefer verified LLM name (if appears in transcript case-insensitively), else rule
    caller_name = _clean_optional_str(caller_name_hint)
    if not caller_name and llm_name:
        if llm_name.split()[0].lower() in transcript.lower():
            caller_name = llm_name
        else:
            notes.append("Rejected LLM caller_name not grounded in transcript.")
    if not caller_name:
        caller_name = extract_caller_name(transcript)

    requested_date = llm_date or extract_date(transcript)
    requested_time = llm_time or extract_time(transcript)
    rule_doctor, rule_service = extract_doctor_and_service(transcript)
    doctor_mentioned = llm_doctor or rule_doctor
    service_mentioned = llm_service or rule_service
    appointment_id = llm_appt_id or extract_appointment_id(transcript)

    if llm_lang:
        norm_lang = llm_lang.lower().split("-")[0]
        if norm_lang in ("en", "hi", "kn"):
            # Script detection remains authoritative for Devanagari / Kannada
            if not re.search(r"[\u0900-\u097F\u0C80-\u0CFF]", transcript):
                language = norm_lang

    return ExtractedEntities(
        caller_name=caller_name,
        phone_number=final_phone,
        phone_confidence=phone_conf,
        incomplete_phone_detected=incomplete_detected,
        requested_date=requested_date,
        requested_time=requested_time,
        service_mentioned=service_mentioned,
        doctor_mentioned=doctor_mentioned,
        appointment_id=appointment_id,
        language=language,
        intent=intent,
        extraction_notes=notes,
    )
