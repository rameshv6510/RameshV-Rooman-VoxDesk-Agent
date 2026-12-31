"""Audio file validation, header verification, and safe temp-file management."""
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Set, Tuple

from core.schemas import AudioMetadata

logger = logging.getLogger(__name__)

# Formats supported reliably by Deepgram REST API (and local ffmpeg/faster-whisper).
ALLOWED_EXTENSIONS: Set[str] = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}

EXTENSION_TO_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

MIN_AUDIO_BYTES = 44  # Standard WAV header alone is 44 bytes


class AudioValidationError(ValueError):
    """Raised when an uploaded or supplied audio file fails validation."""


def _validate_wav_bytes(data: bytes) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    """Validate WAV RIFF/WAVE header and extract basic metadata using stdlib wave."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Invalid WAV file: missing RIFF/WAVE header.")

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    try:
        os.close(tmp_fd)
        Path(tmp_name).write_bytes(data)
        with wave.open(tmp_name, "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            frames = wf.getnframes()
            if channels <= 0 or sample_rate <= 0:
                raise AudioValidationError("Invalid WAV audio parameters.")
            duration = round(frames / float(sample_rate), 3) if frames > 0 else 0.0
            if duration <= 0.0:
                raise AudioValidationError("WAV file contains no audio frames (empty audio).")
            return duration, sample_rate, channels
    except AudioValidationError:
        raise
    except wave.Error as exc:
        raise AudioValidationError(f"Corrupt or unsupported WAV file: {exc}") from exc
    finally:
        safe_remove(tmp_name)


def _validate_magic_bytes(ext: str, data: bytes) -> None:
    """Perform lightweight container signature checks for non-WAV formats."""
    if ext == ".mp3":
        # MP3 starts with ID3 tag or MPEG audio sync word (0xFF 0xEx / 0xFx)
        is_id3 = data[:3] == b"ID3"
        is_sync = len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
        if not (is_id3 or is_sync):
            raise AudioValidationError("Invalid MP3 file: missing ID3 tag or MPEG frame sync header.")
    elif ext == ".flac":
        if data[:4] != b"fLaC":
            raise AudioValidationError("Invalid FLAC file: missing 'fLaC' signature.")
    elif ext == ".ogg":
        if data[:4] != b"OggS":
            raise AudioValidationError("Invalid OGG file: missing 'OggS' signature.")
    elif ext == ".m4a":
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise AudioValidationError("Invalid M4A file: missing 'ftyp' container header.")
    elif ext == ".webm":
        if data[:4] != b"\x1a\x45\xdf\xa3":
            raise AudioValidationError("Invalid WebM file: missing EBML signature.")


def _probe_duration_with_ffmpeg(file_path: Path) -> Optional[float]:
    """Use ffprobe/ffmpeg if available on PATH to read duration for compressed audio."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return round(float(proc.stdout.strip()), 3)
    except Exception:
        pass
    return None


def validate_audio_bytes(
    data: bytes,
    filename: str,
    max_bytes: int = 25 * 1024 * 1024,
) -> AudioMetadata:
    """Validate audio content, extension, size, and header before transcription.

    Raises AudioValidationError with a clear user-facing message on failure.
    """
    safe_name = Path(filename or "audio.wav").name
    ext = Path(safe_name).suffix.lower()

    if not ext or ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise AudioValidationError(
            f"Unsupported audio format '{ext or 'unknown'}'. Supported formats: {supported}."
        )

    size_bytes = len(data) if data is not None else 0
    if size_bytes == 0:
        raise AudioValidationError("Uploaded audio file is empty (0 bytes).")

    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise AudioValidationError(
            f"Audio file is too large ({actual_mb:.2f} MB). Maximum allowed size is {max_mb:.0f} MB."
        )

    if size_bytes < MIN_AUDIO_BYTES:
        raise AudioValidationError(
            f"Audio file is too small ({size_bytes} bytes) to contain valid audio."
        )

    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None

    if ext == ".wav":
        duration, sample_rate, channels = _validate_wav_bytes(data)
    else:
        _validate_magic_bytes(ext, data)

    return AudioMetadata(
        filename=safe_name,
        format=ext.lstrip("."),
        size_bytes=size_bytes,
        duration_seconds=duration,
        sample_rate=sample_rate,
        channels=channels,
        content_type=EXTENSION_TO_MIME.get(ext, "application/octet-stream"),
    )


def validate_audio_file(file_path: Path | str, max_bytes: int = 25 * 1024 * 1024) -> AudioMetadata:
    """Validate an existing audio file on disk."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise AudioValidationError(f"Audio file not found: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise AudioValidationError(
            f"Audio file is too large ({size / (1024 * 1024):.2f} MB). Maximum allowed size is {max_mb:.0f} MB."
        )
    data = path.read_bytes()
    meta = validate_audio_bytes(data, path.name, max_bytes=max_bytes)
    if meta.duration_seconds is None and meta.format != "wav":
        meta.duration_seconds = _probe_duration_with_ffmpeg(path)
    return meta


@contextmanager
def temporary_audio_file(data: bytes, filename: str) -> Iterator[Path]:
    """Persist uploaded audio bytes to an isolated temp file and always clean it up."""
    ext = Path(filename or "audio.wav").suffix.lower() or ".wav"
    tmp_dir = Path(tempfile.gettempdir()) / "voxdesk_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    try:
        tmp_path.write_bytes(data)
        yield tmp_path
    finally:
        safe_remove(tmp_path)


def safe_remove(path: Path | str | None) -> None:
    """Delete a temporary file without crashing on cleanup errors."""
    if not path:
        return
    try:
        p = Path(path)
        if p.exists():
            p.unlink()
    except OSError as exc:
        logger.warning("Failed to remove temporary file %s: %s", path, exc)
