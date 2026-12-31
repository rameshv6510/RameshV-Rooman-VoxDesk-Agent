"""Call analytics computation and JSON/CSV export generators."""
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import List, Optional

from config import settings
from core.schemas import AnalyticsSummary, CallRecord
from services.database import list_calls

EXPORT_FIELDS = [
    "call_id",
    "caller_name",
    "phone_number",
    "intent",
    "language",
    "requested_date",
    "requested_time",
    "status",
    "human_handoff",
    "is_emergency",
    "confidence",
    "summary",
    "transcript",
    "response_text",
    "audio_filename",
    "source_type",
    "is_demo",
    "stt_provider",
    "llm_provider",
    "notes",
    "created_at",
]


def compute_analytics(db_path: Optional[Path] = None) -> AnalyticsSummary:
    """Aggregate call statistics across all stored call_records."""
    records = list_calls(limit=1000, include_demo=True, db_path=db_path)

    intent_counts = Counter(r.intent for r in records)
    lang_counts = Counter((r.language or "unknown") for r in records)
    status_counts = Counter(r.status for r in records)

    demo_calls = sum(1 for r in records if r.is_demo)
    real_calls = len(records) - demo_calls
    human_handoff_count = sum(1 for r in records if r.human_handoff)
    emergency_count = sum(1 for r in records if r.is_emergency)
    missing_callback_count = sum(1 for r in records if not r.phone_number)
    missing_name_count = sum(1 for r in records if not r.caller_name)

    return AnalyticsSummary(
        total_calls=len(records),
        real_calls=real_calls,
        demo_calls=demo_calls,
        calls_by_intent=dict(sorted(intent_counts.items())),
        calls_by_language=dict(sorted(lang_counts.items())),
        calls_by_status=dict(sorted(status_counts.items())),
        human_handoff_count=human_handoff_count,
        emergency_count=emergency_count,
        missing_callback_count=missing_callback_count,
        missing_caller_name_count=missing_name_count,
    )


def records_to_json_str(records: List[CallRecord]) -> str:
    """Serialize call records to formatted UTF-8 JSON."""
    payload = [r.model_dump() for r in records]
    return json.dumps(payload, indent=2, ensure_ascii=False)


def records_to_csv_str(records: List[CallRecord]) -> str:
    """Serialize call records to RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        row = rec.model_dump()
        writer.writerow(row)
    return buf.getvalue()


def export_calls_json(
    output_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Path:
    """Export all stored call records to a JSON file and return its path."""
    target = Path(output_path) if output_path else settings.output_dir_path / "call_records.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    records = list_calls(limit=1000, include_demo=True, db_path=db_path)
    target.write_text(records_to_json_str(records), encoding="utf-8")
    return target.resolve()


def export_calls_csv(
    output_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Path:
    """Export all stored call records to a CSV file and return its path."""
    target = Path(output_path) if output_path else settings.output_dir_path / "call_records.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    records = list_calls(limit=1000, include_demo=True, db_path=db_path)
    target.write_text(records_to_csv_str(records), encoding="utf-8-sig")
    return target.resolve()
