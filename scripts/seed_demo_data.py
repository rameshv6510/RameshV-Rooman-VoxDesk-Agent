"""Populate VoxDesk SQLite DB with real processed sample audio + clearly labeled demo edge cases.

- Real sample audio files in `data/sample_audio/` are processed through the full
  audio validation -> STT -> safety -> LLM extraction -> SQLite pipeline
  (`source_type='audio_upload'`, `is_demo=False`).
- Optional transcript-only edge cases are saved with `source_type='demo_seed'`,
  `is_demo=True` so reviewers can clearly distinguish them from live audio calls.
- Regenerates `outputs/call_records.json` and `outputs/call_records.csv`.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings
from services.call_manager import process_audio_file, process_transcript_call
from services.database import init_db
from services.report_generator import compute_analytics, export_calls_csv, export_calls_json

AUDIO_DIR = ROOT / "data" / "sample_audio"
TRANSCRIPT_DIR = ROOT / "data" / "sample_transcripts"

DEMO_EDGE_CASE_TRANSCRIPTS = [
    {
        "call_id": "DEMO-001",
        "language": "en",
        "transcript": "Hello, I want to book a checkup tomorrow morning. My phone number is 98765.",
        "note": "Incomplete phone number edge case (must store phone_number as null).",
    },
    {
        "call_id": "DEMO-002",
        "language": "en",
        "transcript": "Can you prescribe me amoxicillin antibiotics for my swollen gums?",
        "note": "Medical prescription refusal & human handoff guardrail demo.",
    },
    {
        "call_id": "DEMO-003",
        "language": "en",
        "transcript": "Where is your clinic located and is free parking available near the metro?",
        "note": "General enquiry with missing caller name and callback number.",
    },
]


def main() -> int:
    # Start fresh for reproducible demo database
    db_path = settings.database_path
    if db_path.exists():
        db_path.unlink()
    init_db(db_path)

    print(f"Database initialized at: {db_path}")
    print(f"STT provider: {settings.resolve_stt_provider()} | LLM provider: {settings.resolve_llm_provider()}\n")

    # 1. Process real audio clips
    audio_files = sorted(
        p for p in AUDIO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm")
    )
    print(f"Processing {len(audio_files)} real sample audio files...")
    for idx, audio_path in enumerate(audio_files, start=1):
        res = process_audio_file(
            audio_path,
            language_hint="auto",
            use_llm=True,
            is_demo=False,
            source_type="audio_upload",
            call_id=f"CALL-AUD-{idx:03d}",
        )
        print(
            f"  [{res.call_id}] {audio_path.name} -> "
            f"stt={res.transcription.provider} ok={res.transcription.success} "
            f"lang={res.entities.language} intent={res.intent.intent.value} "
            f"name={res.entities.caller_name} phone={res.entities.phone_number} "
            f"handoff={res.safety.human_handoff} status={res.status}"
        )

    # 2. Seed clearly marked demo edge-case transcripts
    print("\nSeeding clearly labeled demo edge-case transcript records...")
    edge_path = TRANSCRIPT_DIR / "demo_edge_cases.json"
    edge_path.write_text(json.dumps(DEMO_EDGE_CASE_TRANSCRIPTS, indent=2, ensure_ascii=False), encoding="utf-8")

    for item in DEMO_EDGE_CASE_TRANSCRIPTS:
        res = process_transcript_call(
            item["transcript"],
            language_hint=item["language"],
            source_type="demo_seed",
            is_demo=True,
            stt_provider="demo_transcript",
            use_llm=True,
            call_id=item["call_id"],
        )
        print(
            f"  [{res.call_id}] (is_demo=True) intent={res.intent.intent.value} "
            f"phone={res.entities.phone_number} handoff={res.safety.human_handoff} status={res.status}"
        )

    # 3. Export JSON and CSV artifacts
    jp = export_calls_json()
    cp = export_calls_csv()
    analytics = compute_analytics()

    print(f"\nExported JSON -> {jp}")
    print(f"Exported CSV  -> {cp}")
    print("\nAnalytics summary:")
    print(json.dumps(analytics.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
