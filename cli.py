"""Command-line interface for VoxDesk (convenient for Windows PowerShell demos).

Examples:
    python cli.py process-audio data/sample_audio/call_01_booking_en.wav
    python cli.py process-text "Hi, I'm Rahul, book a checkup tomorrow at 10 AM. My number is 9876543210."
    python cli.py list
    python cli.py search Rahul
    python cli.py export
    python cli.py analytics
"""
import argparse
import json
import sys
from pathlib import Path

from core.audio_processor import AudioValidationError
from services.call_manager import process_audio_file, process_transcript_call
from services.database import list_calls, search_calls
from services.report_generator import compute_analytics, export_calls_csv, export_calls_json


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="VoxDesk AI Receptionist CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audio = sub.add_parser("process-audio", help="Process an audio file end-to-end.")
    p_audio.add_argument("path", help="Path to WAV/MP3/M4A/OGG/FLAC/WebM audio file.")
    p_audio.add_argument("--language", default=None, help="Optional language hint (en, hi, kn, auto).")
    p_audio.add_argument("--no-llm", action="store_true", help="Force rule-based extraction only.")

    p_text = sub.add_parser("process-text", help="Process a text transcript directly.")
    p_text.add_argument("transcript", help="Caller speech transcript.")
    p_text.add_argument("--language", default=None, help="Optional language hint (en, hi, kn).")
    p_text.add_argument("--no-llm", action="store_true", help="Force rule-based extraction only.")

    p_list = sub.add_parser("list", help="List stored call records.")
    p_list.add_argument("--limit", type=int, default=20)

    p_search = sub.add_parser("search", help="Search stored call records.")
    p_search.add_argument("query", help="Name, phone number, call ID, or keyword.")

    sub.add_parser("export", help="Export SQLite call_records to outputs/call_records.{json,csv}.")
    sub.add_parser("analytics", help="Show aggregate call analytics.")

    args = parser.parse_args(argv)

    try:
        if args.command == "process-audio":
            res = process_audio_file(
                Path(args.path),
                language_hint=args.language,
                use_llm=not args.no_llm,
            )
            _print_json(res.model_dump())
        elif args.command == "process-text":
            res = process_transcript_call(
                args.transcript,
                language_hint=args.language,
                use_llm=not args.no_llm,
                stt_provider="text_input",
            )
            _print_json(res.model_dump())
        elif args.command == "list":
            records = list_calls(limit=args.limit)
            _print_json([r.model_dump() for r in records])
        elif args.command == "search":
            records = search_calls(args.query)
            _print_json([r.model_dump() for r in records])
        elif args.command == "export":
            jp = export_calls_json()
            cp = export_calls_csv()
            print(f"Exported JSON -> {jp}")
            print(f"Exported CSV  -> {cp}")
        elif args.command == "analytics":
            _print_json(compute_analytics().model_dump())
        return 0
    except AudioValidationError as exc:
        print(f"Audio validation error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
