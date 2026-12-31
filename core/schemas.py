"""Pydantic schemas and enums for VoxDesk structured outputs and API responses."""
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CallIntent(str, Enum):
    """Supported caller primary intents."""

    APPOINTMENT_BOOKING = "appointment_booking"
    APPOINTMENT_CANCELLATION = "appointment_cancellation"
    APPOINTMENT_RESCHEDULING = "appointment_rescheduling"
    GENERAL_ENQUIRY = "general_enquiry"
    PRICING_ENQUIRY = "pricing_enquiry"
    CALLBACK_REQUEST = "callback_request"
    EMERGENCY = "emergency"
    UNKNOWN = "unknown"


class AudioMetadata(BaseModel):
    """Metadata extracted during audio file validation."""

    filename: str
    format: str
    size_bytes: int
    duration_seconds: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    content_type: Optional[str] = None


class TranscriptionResult(BaseModel):
    """Structured result from speech-to-text transcription."""

    success: bool
    text: str = ""
    language: Optional[str] = None
    confidence: Optional[float] = None
    provider: str = "none"
    model: Optional[str] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None


class SafetyAssessment(BaseModel):
    """Output of emergency and medical-safety guardrails."""

    is_emergency: bool = False
    human_handoff: bool = False
    triggers_medical_refusal: bool = False
    matched_keywords: List[str] = Field(default_factory=list)
    escalation_status: str = "none"  # none | escalated_human_handoff | medical_advice_refused
    action: str = "NORMAL_CONVERSATION"
    safe_response: Optional[str] = None


class IntentResult(BaseModel):
    """Structured result of caller intent detection."""

    intent: CallIntent = CallIntent.UNKNOWN
    confidence: float = 0.0
    reasoning: str = ""
    provider: str = "rule_based"


class ExtractedEntities(BaseModel):
    """Structured entities extracted from the call transcript.

    Unavailable or incomplete values MUST be None rather than fabricated.
    """

    caller_name: Optional[str] = None
    phone_number: Optional[str] = None
    phone_confidence: Optional[float] = None
    incomplete_phone_detected: bool = False
    requested_date: Optional[str] = None
    requested_time: Optional[str] = None
    service_mentioned: Optional[str] = None
    doctor_mentioned: Optional[str] = None
    appointment_id: Optional[str] = None
    language: Optional[str] = None
    intent: CallIntent = CallIntent.UNKNOWN
    extraction_notes: List[str] = Field(default_factory=list)


class CallRecord(BaseModel):
    """Full database-backed representation of a processed call."""

    call_id: str
    caller_name: Optional[str] = None
    phone_number: Optional[str] = None
    intent: str = CallIntent.UNKNOWN.value
    language: Optional[str] = None
    transcript: str = ""
    summary: str = ""
    requested_date: Optional[str] = None
    requested_time: Optional[str] = None
    status: str = "recorded"
    human_handoff: bool = False
    is_emergency: bool = False
    confidence: Optional[float] = None
    response_text: str = ""
    audio_filename: Optional[str] = None
    source_type: str = "audio_upload"  # audio_upload | transcript_api | demo_seed
    is_demo: bool = False
    stt_provider: Optional[str] = None
    llm_provider: Optional[str] = None
    notes: Optional[str] = None
    created_at: str


class ProcessTranscriptRequest(BaseModel):
    """Request body for processing a text transcript directly."""

    transcript: str = Field(..., min_length=1, description="Raw caller speech transcript.")
    language: Optional[str] = Field(None, description="Optional ISO language hint (en, hi, kn).")
    caller_name_hint: Optional[str] = None
    source_type: str = "transcript_api"
    is_demo: bool = False


class CallProcessResponse(BaseModel):
    """API response returned after processing an audio file or transcript."""

    call_id: str
    status: str
    transcription: TranscriptionResult
    intent: IntentResult
    entities: ExtractedEntities
    safety: SafetyAssessment
    summary: str
    receptionist_response: str
    record: CallRecord


class AnalyticsSummary(BaseModel):
    """Aggregate call analytics computed from SQLite."""

    total_calls: int
    real_calls: int
    demo_calls: int
    calls_by_intent: Dict[str, int]
    calls_by_language: Dict[str, int]
    calls_by_status: Dict[str, int]
    human_handoff_count: int
    emergency_count: int
    missing_callback_count: int
    missing_caller_name_count: int
    extra: Dict[str, Any] = Field(default_factory=dict)
