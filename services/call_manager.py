"""End-to-end VoxDesk call processing orchestrator.

Pipeline:
1. Validate audio file (size, format, header) and store temporarily.
2. Transcribe speech to text (Deepgram nova-3 REST or optional local faster-whisper).
3. Run multilingual emergency & medical-safety guardrails.
4. Call Groq/OpenAI LLM once for structured JSON intent + entity extraction (with
   deterministic rule-based fallback and strict phone/name grounding verification).
5. Generate factual summary and honest multilingual receptionist response.
6. Save structured record to SQLite `call_records`.
7. Always clean up temporary audio files.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config import clinic_config, settings
from core.audio_processor import temporary_audio_file, validate_audio_bytes, validate_audio_file
from core.conversation_manager import generate_receptionist_response, generate_summary
from core.entity_extractor import extract_entities
from core.intent_detector import detect_intent_from_llm_payload
from core.llm_client import call_llm_json
from core.safety_handler import assess_safety
from core.schemas import CallIntent, CallProcessResponse, TranscriptionResult
from core.transcription import transcribe_audio
from services.database import save_call_record

logger = logging.getLogger(__name__)


def _build_extraction_messages(transcript: str, language_hint: Optional[str]) -> list:
    clinic = clinic_config.get("clinic", {})
    clinic_name = clinic.get("name", "SmileCare Dental Clinic")
    clinic_phone = clinic.get("phone", "+91-9876543210")
    clinic_address = clinic.get("address", "102, Indiranagar 100ft Road, Bengaluru, Karnataka 560038")

    system_prompt = (
        f"You are an information extraction engine for {clinic_name}'s AI voice receptionist.\n"
        f"Clinic address: {clinic_address}.\n"
        "Hours: Mon-Fri 09:00-18:00, Sat 09:00-14:00, Sun closed. Free valet parking available near metro.\n"
        f"The clinic's own phone number is {clinic_phone} — do NOT extract it as the caller's "
        "callback number unless the caller explicitly identifies it as their own number.\n"
        "Analyze the caller transcript (which may be in English, Hindi, Kannada, or mixed) and "
        "return ONLY a valid JSON object with these exact keys:\n"
        "{\n"
        '  "intent": "appointment_booking | appointment_cancellation | appointment_rescheduling | '
        'general_enquiry | pricing_enquiry | callback_request | emergency | unknown",\n'
        '  "intent_confidence": 0.0,\n'
        '  "intent_reasoning": "short factual reason",\n'
        '  "caller_name": null,\n'
        '  "phone_number": null,\n'
        '  "requested_date": null,\n'
        '  "requested_time": null,\n'
        '  "service_mentioned": null,\n'
        '  "doctor_mentioned": null,\n'
        '  "appointment_id": null,\n'
        '  "language": "en | hi | kn",\n'
        '  "general_reply": null\n'
        "}\n"
        "STRICT RULES:\n"
        "- Never invent or guess missing names, dates, times, or phone numbers. Use null.\n"
        "- If a phone number appears incomplete (fewer than 10 digits), set phone_number to null.\n"
        "- If the transcript is unclear or ambiguous, set intent to 'unknown'.\n"
        "- Never claim an appointment has been booked, cancelled, or rescheduled in general_reply.\n"
        "- Never diagnose illnesses or prescribe medications."
    )
    user_content = f"Detected/Hinted language: {language_hint or 'auto'}\nTranscript:\n{transcript}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _derive_status(
    transcription: TranscriptionResult,
    intent: CallIntent,
    safety_status: str,
    human_handoff: bool,
    is_emergency: bool,
) -> str:
    if not transcription.success:
        return "transcription_failed"
    if not transcription.text.strip():
        return "empty_transcript"
    if is_emergency:
        return "escalated_human_handoff"
    if human_handoff and safety_status == "medical_advice_refused":
        return "handoff_required"
    if intent == CallIntent.UNKNOWN:
        return "needs_clarification"
    if intent == CallIntent.CALLBACK_REQUEST:
        return "callback_pending"
    return "recorded"


def _analyze_transcript(
    transcript: str,
    language_hint: Optional[str] = None,
    caller_name_hint: Optional[str] = None,
    use_llm: bool = True,
) -> Tuple[Any, Any, Any, str, str, str]:
    """Run safety -> intent -> entity extraction -> summary -> response."""
    clean_text = (transcript or "").strip()

    # 1. Safety guardrails FIRST (deterministic, fast, zero hallucination)
    safety = assess_safety(clean_text, language=language_hint)

    # 2. Optional single LLM call for structured extraction
    llm_data: Optional[Dict[str, Any]] = None
    llm_provider = "rule_based"
    if use_llm and len(clean_text) >= 4:
        llm_data, llm_provider = call_llm_json(
            _build_extraction_messages(clean_text, language_hint),
            temperature=0.0,
            max_tokens=500,
        )

    # 3. Intent classification (emergency guardrail always overrides)
    intent_result = detect_intent_from_llm_payload(
        llm_data=llm_data,
        provider_label=llm_provider,
        transcript=clean_text,
        safety=safety,
    )

    # If LLM caught an emergency that keywords missed, elevate safety flags honestly!
    if intent_result.intent == CallIntent.EMERGENCY and not safety.is_emergency:
        safety = assess_safety("emergency " + clean_text, language=language_hint)

    # 4. Entity extraction with strict verification against transcript
    entities = extract_entities(
        transcript=clean_text,
        intent=intent_result.intent,
        stt_language=language_hint,
        llm_data=llm_data,
        caller_name_hint=caller_name_hint,
    )

    # Re-render localized emergency/refusal wording if language detection refined it
    if safety.is_emergency or safety.triggers_medical_refusal:
        safety = assess_safety(clean_text, language=entities.language)

    # 5. Summary & grounded response
    summary = generate_summary(clean_text, entities, safety)
    llm_hint = (llm_data or {}).get("general_reply") if isinstance(llm_data, dict) else None
    response_text = generate_receptionist_response(entities, safety, llm_response_hint=llm_hint)

    return safety, intent_result, entities, summary, response_text, llm_provider


def process_transcript_call(
    transcript: str,
    *,
    language_hint: Optional[str] = None,
    caller_name_hint: Optional[str] = None,
    audio_filename: Optional[str] = None,
    source_type: str = "transcript_api",
    is_demo: bool = False,
    stt_provider: str = "none",
    use_llm: bool = True,
    db_path: Optional[Path] = None,
    call_id: Optional[str] = None,
    transcription_override: Optional[TranscriptionResult] = None,
) -> CallProcessResponse:
    """Process a caller transcript end-to-end and persist it in SQLite."""
    clean_text = (transcript or "").strip()
    transcription = transcription_override or TranscriptionResult(
        success=True,
        text=clean_text,
        language=language_hint,
        confidence=None,
        provider=stt_provider,
    )

    safety, intent_result, entities, summary, response_text, llm_provider = _analyze_transcript(
        clean_text,
        language_hint=transcription.language or language_hint,
        caller_name_hint=caller_name_hint,
        use_llm=use_llm,
    )

    status = _derive_status(
        transcription=transcription,
        intent=intent_result.intent,
        safety_status=safety.escalation_status,
        human_handoff=safety.human_handoff,
        is_emergency=safety.is_emergency,
    )

    notes_str = "; ".join(entities.extraction_notes) if entities.extraction_notes else None
    if transcription.error:
        notes_str = f"{notes_str}; {transcription.error}" if notes_str else transcription.error

    record = save_call_record(
        call_id=call_id,
        caller_name=entities.caller_name,
        phone_number=entities.phone_number,
        intent=intent_result.intent.value,
        language=entities.language,
        transcript=clean_text,
        summary=summary,
        requested_date=entities.requested_date,
        requested_time=entities.requested_time,
        status=status,
        human_handoff=safety.human_handoff,
        is_emergency=safety.is_emergency,
        confidence=intent_result.confidence,
        response_text=response_text,
        audio_filename=audio_filename,
        source_type=source_type,
        is_demo=is_demo,
        stt_provider=transcription.provider,
        llm_provider=llm_provider,
        notes=notes_str,
        db_path=db_path,
    )

    return CallProcessResponse(
        call_id=record.call_id,
        status=record.status,
        transcription=transcription,
        intent=intent_result,
        entities=entities,
        safety=safety,
        summary=summary,
        receptionist_response=response_text,
        record=record,
    )


def process_audio_bytes(
    data: bytes,
    filename: str,
    *,
    language_hint: Optional[str] = None,
    use_llm: bool = True,
    is_demo: bool = False,
    source_type: str = "audio_upload",
    db_path: Optional[Path] = None,
    call_id: Optional[str] = None,
) -> CallProcessResponse:
    """Validate uploaded audio bytes, transcribe, analyze, store, and clean up temp file."""
    meta = validate_audio_bytes(data, filename, max_bytes=settings.max_audio_bytes)

    with temporary_audio_file(data, meta.filename) as tmp_path:
        transcription = transcribe_audio(tmp_path, language_hint=language_hint)

    if not transcription.success:
        # Honest failure: do NOT fabricate a transcript or save fake extracted fields.
        summary = f"Transcription failed for '{meta.filename}': {transcription.error}"
        response_text = (
            "I could not transcribe this audio recording. Please verify your STT configuration "
            "or try uploading a clearer recording."
        )
        record = save_call_record(
            call_id=call_id,
            intent=CallIntent.UNKNOWN.value,
            language=language_hint,
            transcript="",
            summary=summary,
            status="transcription_failed",
            human_handoff=True,
            is_emergency=False,
            confidence=0.0,
            response_text=response_text,
            audio_filename=meta.filename,
            source_type=source_type,
            is_demo=is_demo,
            stt_provider=transcription.provider,
            llm_provider="skipped",
            notes=transcription.error,
            db_path=db_path,
        )
        safety = assess_safety("")
        safety.human_handoff = True
        safety.escalation_status = "transcription_failed"
        from core.schemas import ExtractedEntities, IntentResult

        return CallProcessResponse(
            call_id=record.call_id,
            status=record.status,
            transcription=transcription,
            intent=IntentResult(
                intent=CallIntent.UNKNOWN,
                confidence=0.0,
                reasoning="Transcription failed before intent detection.",
                provider="skipped",
            ),
            entities=ExtractedEntities(
                language=language_hint,
                intent=CallIntent.UNKNOWN,
                extraction_notes=[transcription.error or "Transcription failed."],
            ),
            safety=safety,
            summary=summary,
            receptionist_response=response_text,
            record=record,
        )

    return process_transcript_call(
        transcription.text,
        language_hint=transcription.language or language_hint,
        audio_filename=meta.filename,
        source_type=source_type,
        is_demo=is_demo,
        stt_provider=transcription.provider,
        use_llm=use_llm,
        db_path=db_path,
        call_id=call_id,
        transcription_override=transcription,
    )


def process_audio_file(
    file_path: Path | str,
    *,
    language_hint: Optional[str] = None,
    use_llm: bool = True,
    is_demo: bool = False,
    source_type: str = "audio_upload",
    db_path: Optional[Path] = None,
    call_id: Optional[str] = None,
) -> CallProcessResponse:
    """Validate and process an existing audio file on disk."""
    path = Path(file_path)
    validate_audio_file(path, max_bytes=settings.max_audio_bytes)
    data = path.read_bytes()
    return process_audio_bytes(
        data,
        path.name,
        language_hint=language_hint,
        use_llm=use_llm,
        is_demo=is_demo,
        source_type=source_type,
        db_path=db_path,
        call_id=call_id,
    )
