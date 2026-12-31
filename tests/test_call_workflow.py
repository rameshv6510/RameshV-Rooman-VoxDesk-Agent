"""End-to-end API and workflow tests (isolated DB + real audio STT test when configured)."""
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app as app_module
from config import PROJECT_ROOT, settings
from core.schemas import TranscriptionResult
from services.call_manager import process_audio_file
from tests.test_audio import make_valid_wav_bytes


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite DB."""
    test_db = tmp_path / "api_test.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", str(test_db))
    monkeypatch.setattr(settings, "LLM_PROVIDER", "rule_based")
    with TestClient(app_module.app) as client:
        yield client, test_db


def test_health_endpoint(isolated_client):
    client, _ = isolated_client
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "VoxDesk"
    assert body["status"] == "healthy"
    assert body["ui_url"] == "/ui"
    assert "GROQ_API_KEY" not in resp.text
    assert "DEEPGRAM_API_KEY" not in resp.text


def test_live_voice_ui_endpoint(isolated_client):
    client, _ = isolated_client
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Start Live Recording" in resp.text
    assert "/calls/process" in resp.text


def test_upload_invalid_and_empty_audio_return_400(isolated_client):
    client, _ = isolated_client
    empty_resp = client.post(
        "/calls/process",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert empty_resp.status_code == 400
    assert "empty" in empty_resp.json()["detail"].lower()

    bad_resp = client.post(
        "/calls/process",
        files={"file": ("not_audio.txt", b"hello world", "text/plain")},
    )
    assert bad_resp.status_code == 400
    assert "unsupported" in bad_resp.json()["detail"].lower()


def test_full_audio_api_workflow_mocked_stt(isolated_client):
    client, _ = isolated_client
    wav_bytes = make_valid_wav_bytes(duration_sec=0.6)
    fake_tx = TranscriptionResult(
        success=True,
        text="Hello, my name is Rahul. I want to book a dental checkup tomorrow at 10 AM. My number is 9845012345.",
        language="en",
        confidence=0.96,
        provider="mock_stt",
    )
    with patch("services.call_manager.transcribe_audio", return_value=fake_tx):
        resp = client.post(
            "/calls/process",
            files={"file": ("booking.wav", wav_bytes, "audio/wav")},
            data={"use_llm": "false"},
        )

    assert resp.status_code == 201
    data = resp.json()
    cid = data["call_id"]
    assert data["intent"]["intent"] == "appointment_booking"
    assert data["entities"]["caller_name"] == "Rahul"
    assert data["entities"]["phone_number"] == "9845012345"
    assert "not yet confirmed" in data["receptionist_response"].lower() or "not booked" in data["receptionist_response"].lower()

    # Retrieve by ID
    get_resp = client.get(f"/calls/{cid}")
    assert get_resp.status_code == 200
    assert get_resp.json()["call_id"] == cid

    # List, search, intent filter, export
    assert len(client.get("/calls").json()) == 1
    assert len(client.get("/calls/search", params={"q": "Rahul"}).json()) == 1
    assert len(client.get("/calls/intent/appointment_booking").json()) == 1
    assert client.get("/calls/export/json").status_code == 200
    assert client.get("/calls/export/csv").status_code == 200
    assert client.get("/calls/DOES-NOT-EXIST").status_code == 404


def test_emergency_api_handoff_endpoint(isolated_client):
    client, _ = isolated_client
    resp = client.post(
        "/calls/process-transcript",
        json={"transcript": "Help, severe bleeding and knocked out tooth!"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["safety"]["is_emergency"] is True
    assert data["safety"]["human_handoff"] is True
    assert data["status"] == "escalated_human_handoff"

    handoffs = client.get("/calls/handoff").json()
    assert len(handoffs) == 1
    assert handoffs[0]["call_id"] == data["call_id"]


def test_failed_stt_never_fabricates_transcript(isolated_client):
    client, _ = isolated_client
    wav_bytes = make_valid_wav_bytes(duration_sec=0.4)
    failed_tx = TranscriptionResult(
        success=False,
        text="",
        provider="none",
        error="No STT provider configured.",
    )
    with patch("services.call_manager.transcribe_audio", return_value=failed_tx):
        resp = client.post(
            "/calls/process",
            files={"file": ("call.wav", wav_bytes, "audio/wav")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "transcription_failed"
    assert data["transcription"]["success"] is False
    assert data["record"]["transcript"] == ""
    assert data["record"]["caller_name"] is None
    assert data["record"]["phone_number"] is None


@pytest.mark.skipif(
    not settings.has_deepgram_key,
    reason="DEEPGRAM_API_KEY not configured for live audio integration test.",
)
def test_real_sample_audio_transcription(tmp_path: Path):
    """Live integration test against an actual spoken sample audio file."""
    sample = PROJECT_ROOT / "data" / "sample_audio" / "call_01_booking_en.wav"
    if not sample.exists():
        pytest.skip("Sample audio file call_01_booking_en.wav not generated yet.")

    res = process_audio_file(
        sample,
        language_hint="auto",
        use_llm=settings.has_groq_key,
        db_path=tmp_path / "live_audio.db",
    )
    assert res.transcription.success is True
    assert len(res.transcription.text) > 10
    assert res.intent.intent.value == "appointment_booking"
    assert res.entities.phone_number is not None
