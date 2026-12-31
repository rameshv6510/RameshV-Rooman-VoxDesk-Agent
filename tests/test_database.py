"""Tests for SQLite persistence, CRUD, search, filtering, duplicates, and exports."""
import csv
import json
from pathlib import Path

import pytest

from services.database import (
    DuplicateCallIDError,
    filter_calls_by_intent,
    filter_calls_requiring_handoff,
    get_call_by_id,
    init_db,
    list_calls,
    save_call_record,
    search_calls,
)
from services.report_generator import compute_analytics, export_calls_csv, export_calls_json


def test_save_retrieve_and_persistence_across_reinit(tmp_path: Path):
    db = tmp_path / "persist.db"
    init_db(db)
    saved = save_call_record(
        call_id="CALL-P001",
        caller_name="Rahul Sharma",
        phone_number="9845012345",
        intent="appointment_booking",
        language="en",
        transcript="Book checkup tomorrow",
        summary="Rahul Sharma wants to book an appointment.",
        requested_date="tomorrow",
        status="recorded",
        db_path=db,
    )
    assert saved.call_id == "CALL-P001"

    # Simulate application restart by re-initializing against the same file
    init_db(db)
    fetched = get_call_by_id("CALL-P001", db_path=db)
    assert fetched is not None
    assert fetched.caller_name == "Rahul Sharma"
    assert fetched.phone_number == "9845012345"
    assert fetched.intent == "appointment_booking"


def test_duplicate_call_id_raises_error(tmp_path: Path):
    db = tmp_path / "dup.db"
    save_call_record(call_id="CALL-DUP", transcript="first", db_path=db)
    with pytest.raises(DuplicateCallIDError):
        save_call_record(call_id="CALL-DUP", transcript="second", db_path=db)


def test_list_search_and_filter_calls(tmp_path: Path):
    db = tmp_path / "search.db"
    save_call_record(
        call_id="CALL-01",
        caller_name="Priya Nair",
        phone_number="9900112233",
        intent="appointment_cancellation",
        language="en",
        db_path=db,
    )
    save_call_record(
        call_id="CALL-02",
        caller_name="Karthik",
        phone_number="9741234567",
        intent="emergency",
        language="en",
        human_handoff=True,
        is_emergency=True,
        status="escalated_human_handoff",
        db_path=db,
    )
    save_call_record(
        call_id="CALL-03",
        caller_name=None,
        phone_number=None,
        intent="pricing_enquiry",
        language="hi",
        is_demo=True,
        db_path=db,
    )

    all_rows = list_calls(db_path=db)
    assert len(all_rows) == 3

    by_name = search_calls("Priya", db_path=db)
    assert len(by_name) == 1 and by_name[0].call_id == "CALL-01"

    by_phone = search_calls("974123", db_path=db)
    assert len(by_phone) == 1 and by_phone[0].call_id == "CALL-02"

    # Parameterized SQL safety check (SQL injection attempt returns no rows, never crashes)
    assert search_calls("' OR 1=1 --", db_path=db) == []

    cancels = filter_calls_by_intent("appointment_cancellation", db_path=db)
    assert len(cancels) == 1 and cancels[0].call_id == "CALL-01"

    handoffs = filter_calls_requiring_handoff(db_path=db)
    assert len(handoffs) == 1 and handoffs[0].call_id == "CALL-02"

    analytics = compute_analytics(db_path=db)
    assert analytics.total_calls == 3
    assert analytics.real_calls == 2
    assert analytics.demo_calls == 1
    assert analytics.human_handoff_count == 1
    assert analytics.missing_callback_count == 1


def test_json_and_csv_exports(tmp_path: Path):
    db = tmp_path / "export.db"
    save_call_record(
        call_id="CALL-EXP-1",
        caller_name="Anita",
        phone_number="9988776655",
        intent="appointment_booking",
        language="kn",
        transcript="ನಮಸ್ಕಾರ ನನ್ನ ಹೆಸರು ಅನಿತಾ",
        summary="Anita wants to book an appointment.",
        db_path=db,
    )

    json_path = export_calls_json(output_path=tmp_path / "out.json", db_path=db)
    csv_path = export_calls_csv(output_path=tmp_path / "out.csv", db_path=db)

    json_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(json_data) == 1
    assert json_data[0]["call_id"] == "CALL-EXP-1"
    assert json_data[0]["language"] == "kn"

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["caller_name"] == "Anita"
    assert rows[0]["phone_number"] == "9988776655"
