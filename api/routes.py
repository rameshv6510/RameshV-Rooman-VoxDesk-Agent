"""FastAPI REST endpoints for VoxDesk Reception & Call Management Agent.

Route ordering note:
Static `/calls/...` paths (search, handoff, analytics, intent, export) are
declared BEFORE `/calls/{call_id}` so FastAPI never shadows them.
"""
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

from config import clinic_config, settings
from core.audio_processor import AudioValidationError
from core.schemas import (
    AnalyticsSummary,
    CallIntent,
    CallProcessResponse,
    CallRecord,
    ProcessTranscriptRequest,
)
from services.call_manager import process_audio_bytes, process_transcript_call
from services.database import (
    DatabaseError,
    filter_calls_by_intent,
    filter_calls_requiring_handoff,
    get_call_by_id,
    list_calls,
    search_calls,
)
from services.report_generator import (
    compute_analytics,
    records_to_csv_str,
    records_to_json_str,
)

router = APIRouter()


UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"


@router.get("/", tags=["Health"])
async def root_health():
    """Health check and project metadata (never exposes secrets)."""
    return {
        "project": "VoxDesk",
        "description": "Intelligent Multilingual AI Receptionist and Call Management Agent",
        "version": "1.0.0",
        "status": "healthy",
        "clinic": clinic_config.get("clinic", {}).get("name", "SmileCare Dental Clinic"),
        "supported_languages": ["en", "hi", "kn"],
        "stt_provider": settings.resolve_stt_provider(),
        "llm_provider": settings.resolve_llm_provider(),
        "database_exists": settings.database_path.exists(),
        "ui_url": "/ui",
        "docs_url": "/docs",
    }


@router.get("/ui", include_in_schema=False)
async def live_voice_ui():
    """Lightweight browser UI for live microphone recording and audio file uploads."""
    if not UI_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Live voice UI not found.")
    return FileResponse(UI_INDEX_PATH, media_type="text/html; charset=utf-8")


@router.post("/calls/process", response_model=CallProcessResponse, status_code=201, tags=["Calls"])
async def process_call_audio(
    file: UploadFile = File(..., description="Audio recording (WAV, MP3, M4A, OGG, FLAC, WebM)."),
    language: Optional[str] = Form(None, description="Optional language hint: en, hi, kn, or auto."),
    use_llm: bool = Form(True, description="Use configured LLM for structured extraction when available."),
):
    """Upload caller audio, transcribe, extract structured info, and store in SQLite."""
    try:
        # Read at most max_audio_bytes + 1 to enforce size limits safely in memory
        data = await file.read(settings.max_audio_bytes + 1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc
    finally:
        await file.close()

    try:
        result = process_audio_bytes(
            data,
            file.filename or "audio.wav",
            language_hint=language,
            use_llm=use_llm,
        )
        return result
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail="Database error while saving call record.") from exc


@router.post(
    "/calls/process-transcript",
    response_model=CallProcessResponse,
    status_code=201,
    tags=["Calls"],
)
async def process_call_transcript(body: ProcessTranscriptRequest):
    """Process a raw caller transcript directly (useful for testing/demo without audio upload)."""
    try:
        return process_transcript_call(
            body.transcript,
            language_hint=body.language,
            caller_name_hint=body.caller_name_hint,
            source_type=body.source_type,
            is_demo=body.is_demo,
            stt_provider="text_input",
        )
    except DatabaseError as exc:
        raise HTTPException(status_code=500, detail="Database error while saving call record.") from exc


@router.get("/calls", response_model=List[CallRecord], tags=["Calls"])
async def list_stored_calls(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    include_demo: bool = Query(True),
):
    """List stored call records ordered newest first."""
    return list_calls(limit=limit, offset=offset, include_demo=include_demo)


@router.get("/calls/search", response_model=List[CallRecord], tags=["Calls"])
async def search_stored_calls(
    q: str = Query(..., min_length=1, description="Caller name, phone number, call ID, or keyword."),
    limit: int = Query(100, ge=1, le=500),
):
    """Search stored calls by caller name, phone number, ID, or summary."""
    return search_calls(q, limit=limit)


@router.get("/calls/handoff", response_model=List[CallRecord], tags=["Safety"])
async def list_handoff_calls(limit: int = Query(100, ge=1, le=500)):
    """Retrieve all calls flagged for human assistance (emergencies or safety refusals)."""
    return filter_calls_requiring_handoff(limit=limit)


@router.get("/calls/analytics", response_model=AnalyticsSummary, tags=["Analytics"])
async def get_call_analytics():
    """Return aggregate statistics across stored call records."""
    return compute_analytics()


@router.get("/calls/intent/{intent}", response_model=List[CallRecord], tags=["Calls"])
async def filter_by_intent(
    intent: str,
    limit: int = Query(100, ge=1, le=500),
):
    """Filter stored call records by primary intent."""
    valid_intents = {item.value for item in CallIntent}
    norm = intent.strip().lower()
    if norm not in valid_intents:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown intent '{intent}'. Valid values: {', '.join(sorted(valid_intents))}.",
        )
    return filter_calls_by_intent(norm, limit=limit)


@router.get("/calls/export/json", tags=["Export"])
async def export_json_endpoint():
    """Export all stored call records as downloadable JSON."""
    records = list_calls(limit=1000, include_demo=True)
    content = records_to_json_str(records)
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="call_records.json"'},
    )


@router.get("/calls/export/csv", tags=["Export"])
async def export_csv_endpoint():
    """Export all stored call records as downloadable CSV."""
    records = list_calls(limit=1000, include_demo=True)
    content = records_to_csv_str(records)
    return Response(
        content="\ufeff" + content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="call_records.csv"'},
    )


@router.get("/calls/{call_id}", response_model=CallRecord, tags=["Calls"])
async def retrieve_call(call_id: str):
    """Retrieve a specific call record by its unique call_id."""
    record = get_call_by_id(call_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Call record '{call_id}' not found.")
    return record
