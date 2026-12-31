"""Tests for audio validation, empty/invalid files, format checks, and temp cleanup."""
import io
import wave
from pathlib import Path

import pytest

from core.audio_processor import (
    AudioValidationError,
    temporary_audio_file,
    validate_audio_bytes,
    validate_audio_file,
)


def make_valid_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Create a valid minimal PCM 16-bit mono WAV in memory."""
    buf = io.BytesIO()
    n_frames = int(sample_rate * duration_sec)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def test_valid_wav_passes_validation():
    wav_bytes = make_valid_wav_bytes(duration_sec=0.5)
    meta = validate_audio_bytes(wav_bytes, "caller.wav")
    assert meta.format == "wav"
    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert meta.duration_seconds == pytest.approx(0.5, abs=0.05)


def test_empty_audio_file_rejected():
    with pytest.raises(AudioValidationError, match="empty"):
        validate_audio_bytes(b"", "empty.wav")


def test_unsupported_extension_rejected():
    with pytest.raises(AudioValidationError, match="Unsupported audio format"):
        validate_audio_bytes(b"RIFF1234WAVE" + b"\x00" * 100, "notes.txt")


def test_invalid_wav_header_rejected():
    with pytest.raises(AudioValidationError, match="Invalid WAV"):
        validate_audio_bytes(b"NOT_A_REAL_WAV_FILE" * 10, "corrupt.wav")


def test_invalid_mp3_magic_rejected():
    with pytest.raises(AudioValidationError, match="Invalid MP3"):
        validate_audio_bytes(b"junk bytes pretending to be mp3" * 5, "fake.mp3")


def test_oversized_audio_rejected():
    wav_bytes = make_valid_wav_bytes(duration_sec=0.1)
    with pytest.raises(AudioValidationError, match="too large"):
        validate_audio_bytes(wav_bytes, "big.wav", max_bytes=100)


def test_missing_file_on_disk_rejected(tmp_path: Path):
    with pytest.raises(AudioValidationError, match="not found"):
        validate_audio_file(tmp_path / "does_not_exist.wav")


def test_temporary_audio_file_cleaned_up():
    wav_bytes = make_valid_wav_bytes()
    saved_path = None
    with temporary_audio_file(wav_bytes, "temp.wav") as tmp_path:
        saved_path = tmp_path
        assert tmp_path.exists()
        assert tmp_path.read_bytes() == wav_bytes
    assert saved_path is not None and not saved_path.exists()


def test_temporary_audio_file_cleaned_up_on_exception():
    wav_bytes = make_valid_wav_bytes()
    saved_path = None
    with pytest.raises(RuntimeError):
        with temporary_audio_file(wav_bytes, "boom.wav") as tmp_path:
            saved_path = tmp_path
            raise RuntimeError("boom")
    assert saved_path is not None and not saved_path.exists()
