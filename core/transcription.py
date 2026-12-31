"""Speech-to-Text transcription module for VoxDesk.

Reuses VoiceDesk's Deepgram nova-3 multilingual setup via lightweight REST API
(no heavy Pipecat WebRTC streaming dependency required for file uploads),
and supports optional offline transcription with the already cached
Systran/faster-whisper-base model when `faster-whisper` is installed.

Never fabricates transcripts when transcription fails or is unconfigured.
"""
import logging
from pathlib import Path
from typing import Optional

import httpx

from config import settings
from core.audio_processor import EXTENSION_TO_MIME
from core.schemas import TranscriptionResult

logger = logging.getLogger(__name__)

DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen"

_whisper_model_cache = None


def _map_language_hint(language_hint: Optional[str]) -> str:
    """Normalize language parameter for Deepgram nova-3."""
    if not language_hint:
        return settings.DEEPGRAM_STT_LANGUAGE or "multi"
    hint = language_hint.strip().lower()
    if hint in ("auto", "multi", ""):
        return "multi"
    return hint


def transcribe_with_deepgram(
    audio_path: Path,
    language_hint: Optional[str] = None,
    timeout: float = 45.0,
) -> TranscriptionResult:
    """Transcribe a pre-recorded audio file using Deepgram REST API (nova-3)."""
    if not settings.has_deepgram_key:
        return TranscriptionResult(
            success=False,
            provider="deepgram",
            model=settings.DEEPGRAM_STT_MODEL,
            error="DEEPGRAM_API_KEY is not configured. Set it in .env or switch STT_PROVIDER=faster_whisper.",
        )

    ext = audio_path.suffix.lower()
    content_type = EXTENSION_TO_MIME.get(ext, "application/octet-stream")
    language_param = _map_language_hint(language_hint)

    params = {
        "model": settings.DEEPGRAM_STT_MODEL,
        "language": language_param,
        "smart_format": "true",
        "punctuate": "true",
    }
    # detect_language is useful when requesting a specific non-multi mode,
    # while language=multi already returns per-channel detected_language.
    if language_param != "multi":
        params["detect_language"] = "true"

    headers = {
        "Authorization": f"Token {settings.DEEPGRAM_API_KEY}",
        "Content-Type": content_type,
    }

    try:
        audio_bytes = audio_path.read_bytes()
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                DEEPGRAM_LISTEN_URL,
                params=params,
                headers=headers,
                content=audio_bytes,
            )

        if response.status_code != 200:
            err_detail = response.text[:300]
            logger.error("Deepgram STT HTTP %s: %s", response.status_code, err_detail)
            return TranscriptionResult(
                success=False,
                provider="deepgram",
                model=settings.DEEPGRAM_STT_MODEL,
                error=f"Deepgram STT request failed (HTTP {response.status_code}).",
            )

        payload = response.json()
        results = payload.get("results", {})
        channels = results.get("channels", [])
        metadata = payload.get("metadata", {})
        duration = metadata.get("duration")

        if not channels:
            return TranscriptionResult(
                success=False,
                provider="deepgram",
                model=settings.DEEPGRAM_STT_MODEL,
                duration_seconds=duration,
                error="Deepgram returned no audio channels.",
            )

        channel = channels[0]
        alternatives = channel.get("alternatives", [])
        if not alternatives:
            return TranscriptionResult(
                success=False,
                provider="deepgram",
                model=settings.DEEPGRAM_STT_MODEL,
                duration_seconds=duration,
                error="Deepgram returned no transcription alternatives.",
            )

        best = alternatives[0]
        transcript = (best.get("transcript") or "").strip()
        confidence = best.get("confidence")

        detected_lang = channel.get("detected_language")
        if not detected_lang:
            languages = best.get("languages") or []
            if languages:
                detected_lang = languages[0]
        if not detected_lang and language_param != "multi":
            detected_lang = language_param

        if not transcript:
            return TranscriptionResult(
                success=True,
                text="",
                language=detected_lang,
                confidence=confidence,
                provider="deepgram",
                model=settings.DEEPGRAM_STT_MODEL,
                duration_seconds=duration,
                error="No intelligible speech detected in the audio file.",
            )

        return TranscriptionResult(
            success=True,
            text=transcript,
            language=detected_lang,
            confidence=round(float(confidence), 4) if confidence is not None else None,
            provider="deepgram",
            model=settings.DEEPGRAM_STT_MODEL,
            duration_seconds=round(float(duration), 3) if duration is not None else None,
        )

    except httpx.TimeoutException:
        return TranscriptionResult(
            success=False,
            provider="deepgram",
            model=settings.DEEPGRAM_STT_MODEL,
            error="Deepgram transcription timed out.",
        )
    except Exception as exc:
        logger.error("Deepgram transcription exception: %s", type(exc).__name__)
        return TranscriptionResult(
            success=False,
            provider="deepgram",
            model=settings.DEEPGRAM_STT_MODEL,
            error=f"Deepgram transcription error: {type(exc).__name__}.",
        )


def transcribe_with_faster_whisper(
    audio_path: Path,
    language_hint: Optional[str] = None,
) -> TranscriptionResult:
    """Optional offline transcription using local faster-whisper (cached base model)."""
    global _whisper_model_cache
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return TranscriptionResult(
            success=False,
            provider="faster_whisper",
            model=settings.WHISPER_MODEL_SIZE,
            error=(
                "Optional package 'faster-whisper' is not installed. "
                "Install it (`pip install faster-whisper`) or configure DEEPGRAM_API_KEY."
            ),
        )

    try:
        if _whisper_model_cache is None:
            _whisper_model_cache = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device=settings.WHISPER_DEVICE,
                compute_type=settings.WHISPER_COMPUTE_TYPE,
            )

        lang_arg = None
        if language_hint and language_hint.lower() not in ("auto", "multi", ""):
            lang_arg = language_hint.lower().split("-")[0]

        segments, info = _whisper_model_cache.transcribe(
            str(audio_path),
            language=lang_arg,
            beam_size=1,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        prob = getattr(info, "language_probability", None)
        return TranscriptionResult(
            success=True,
            text=text,
            language=getattr(info, "language", None),
            confidence=round(float(prob), 4) if prob is not None else None,
            provider="faster_whisper",
            model=settings.WHISPER_MODEL_SIZE,
            duration_seconds=round(float(info.duration), 3) if getattr(info, "duration", None) else None,
            error=None if text else "No intelligible speech detected in the audio file.",
        )
    except Exception as exc:
        logger.error("faster-whisper error: %s", type(exc).__name__)
        return TranscriptionResult(
            success=False,
            provider="faster_whisper",
            model=settings.WHISPER_MODEL_SIZE,
            error=f"Local transcription error: {type(exc).__name__}.",
        )


def transcribe_audio(
    audio_path: Path | str,
    language_hint: Optional[str] = None,
) -> TranscriptionResult:
    """Transcribe audio using the configured STT provider with honest errors."""
    path = Path(audio_path)
    provider = settings.resolve_stt_provider()

    if provider == "deepgram":
        return transcribe_with_deepgram(path, language_hint=language_hint)

    if provider == "faster_whisper":
        return transcribe_with_faster_whisper(path, language_hint=language_hint)

    return TranscriptionResult(
        success=False,
        provider="none",
        error=(
            "No STT provider is available. Configure DEEPGRAM_API_KEY in .env "
            "(free credit tier) or install optional 'faster-whisper' for local offline STT. "
            "VoxDesk never fabricates transcripts when STT is unavailable."
        ),
    )
