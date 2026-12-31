"""SQLite persistence layer for VoxDesk `call_records`.

Reuses VoiceDesk's WAL-mode connection context manager pattern, adapted to
the Rooman challenge `call_records` schema with parameterized SQL queries,
search/filtering, duplicate ID protection, and clean error handling.
"""
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import settings
from core.schemas import CallRecord

logger = logging.getLogger(__name__)


class DuplicateCallIDError(ValueError):
    """Raised when attempting to insert a call record with an existing call_id."""


class DatabaseError(RuntimeError):
    """Raised on unexpected SQLite errors."""


def get_db_path(db_path: Optional[Path] = None) -> Path:
    path = Path(db_path) if db_path is not None else settings.database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve()


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Yield a WAL-mode SQLite connection with row_factory=sqlite3.Row."""
    resolved = get_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except sqlite3.IntegrityError:
        conn.rollback()
        raise
    except sqlite3.Error as exc:
        conn.rollback()
        logger.error("SQLite error: %s", exc)
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> Path:
    """Create the `call_records` table and indexes if they do not exist."""
    resolved = get_db_path(db_path)
    with get_connection(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS call_records (
                call_id         TEXT PRIMARY KEY,
                caller_name     TEXT,
                phone_number    TEXT,
                intent          TEXT NOT NULL DEFAULT 'unknown',
                language        TEXT,
                transcript      TEXT NOT NULL DEFAULT '',
                summary         TEXT NOT NULL DEFAULT '',
                requested_date  TEXT,
                requested_time  TEXT,
                status          TEXT NOT NULL DEFAULT 'recorded',
                human_handoff   INTEGER NOT NULL DEFAULT 0,
                is_emergency    INTEGER NOT NULL DEFAULT 0,
                confidence      REAL,
                response_text   TEXT NOT NULL DEFAULT '',
                audio_filename  TEXT,
                source_type     TEXT NOT NULL DEFAULT 'audio_upload',
                is_demo         INTEGER NOT NULL DEFAULT 0,
                stt_provider    TEXT,
                llm_provider    TEXT,
                notes           TEXT,
                created_at      TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_call_records_intent ON call_records (intent);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_call_records_handoff ON call_records (human_handoff);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_call_records_phone ON call_records (phone_number);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_call_records_created ON call_records (created_at);")
    return resolved


def generate_call_id() -> str:
    """Generate a short, unique call identifier."""
    return f"CALL-{uuid.uuid4().hex[:8].upper()}"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _row_to_record(row: sqlite3.Row) -> CallRecord:
    data = dict(row)
    data["human_handoff"] = bool(data.get("human_handoff", 0))
    data["is_emergency"] = bool(data.get("is_emergency", 0))
    data["is_demo"] = bool(data.get("is_demo", 0))
    return CallRecord(**data)


def save_call_record(
    *,
    caller_name: Optional[str] = None,
    phone_number: Optional[str] = None,
    intent: str = "unknown",
    language: Optional[str] = None,
    transcript: str = "",
    summary: str = "",
    requested_date: Optional[str] = None,
    requested_time: Optional[str] = None,
    status: str = "recorded",
    human_handoff: bool = False,
    is_emergency: bool = False,
    confidence: Optional[float] = None,
    response_text: str = "",
    audio_filename: Optional[str] = None,
    source_type: str = "audio_upload",
    is_demo: bool = False,
    stt_provider: Optional[str] = None,
    llm_provider: Optional[str] = None,
    notes: Optional[str] = None,
    call_id: Optional[str] = None,
    created_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> CallRecord:
    """Insert a structured call record into SQLite using parameterized SQL."""
    init_db(db_path)
    cid = (call_id or generate_call_id()).strip()
    if not cid:
        raise ValueError("call_id cannot be empty.")
    timestamp = created_at or utc_now_iso()

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO call_records (
                    call_id, caller_name, phone_number, intent, language,
                    transcript, summary, requested_date, requested_time,
                    status, human_handoff, is_emergency, confidence,
                    response_text, audio_filename, source_type, is_demo,
                    stt_provider, llm_provider, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cid,
                    caller_name,
                    phone_number,
                    intent,
                    language,
                    transcript,
                    summary,
                    requested_date,
                    requested_time,
                    status,
                    int(bool(human_handoff)),
                    int(bool(is_emergency)),
                    confidence,
                    response_text,
                    audio_filename,
                    source_type,
                    int(bool(is_demo)),
                    stt_provider,
                    llm_provider,
                    notes,
                    timestamp,
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise DuplicateCallIDError(f"A call record with call_id '{cid}' already exists.") from exc

    record = get_call_by_id(cid, db_path=db_path)
    if record is None:
        raise DatabaseError(f"Failed to read back inserted call record '{cid}'.")
    return record


def get_call_by_id(call_id: str, db_path: Optional[Path] = None) -> Optional[CallRecord]:
    """Retrieve a single call record by primary key."""
    if not call_id or not call_id.strip():
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM call_records WHERE call_id = ?;",
            (call_id.strip(),),
        ).fetchone()
    return _row_to_record(row) if row else None


def list_calls(
    limit: int = 100,
    offset: int = 0,
    include_demo: bool = True,
    db_path: Optional[Path] = None,
) -> List[CallRecord]:
    """List stored call records ordered newest first."""
    init_db(db_path)
    safe_limit = max(1, min(limit, 1000))
    safe_offset = max(0, offset)

    query = "SELECT * FROM call_records"
    params: List[Any] = []
    if not include_demo:
        query += " WHERE is_demo = 0"
    query += " ORDER BY created_at DESC, call_id DESC LIMIT ? OFFSET ?;"
    params.extend([safe_limit, safe_offset])

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_record(r) for r in rows]


def search_calls(
    query: str,
    limit: int = 100,
    db_path: Optional[Path] = None,
) -> List[CallRecord]:
    """Search call records safely by caller_name, phone_number, call_id, or summary."""
    init_db(db_path)
    term = (query or "").strip()
    if not term:
        return []
    safe_limit = max(1, min(limit, 500))
    like = f"%{term}%"
    digits_only = "".join(ch for ch in term if ch.isdigit())

    sql = """
        SELECT * FROM call_records
        WHERE caller_name LIKE ?
           OR phone_number LIKE ?
           OR call_id LIKE ?
           OR summary LIKE ?
    """
    params: List[Any] = [like, like, like, like]

    if len(digits_only) >= 3 and digits_only != term:
        sql += " OR phone_number LIKE ?"
        params.append(f"%{digits_only}%")

    sql += " ORDER BY created_at DESC, call_id DESC LIMIT ?;"
    params.append(safe_limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_record(r) for r in rows]


def filter_calls_by_intent(
    intent: str,
    limit: int = 100,
    db_path: Optional[Path] = None,
) -> List[CallRecord]:
    """Filter call records by primary intent."""
    init_db(db_path)
    safe_limit = max(1, min(limit, 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM call_records
            WHERE LOWER(intent) = LOWER(?)
            ORDER BY created_at DESC, call_id DESC
            LIMIT ?;
            """,
            (intent.strip(), safe_limit),
        ).fetchall()
    return [_row_to_record(r) for r in rows]


def filter_calls_requiring_handoff(
    limit: int = 100,
    db_path: Optional[Path] = None,
) -> List[CallRecord]:
    """Return all calls flagged for human assistance (emergencies or safety refusals)."""
    init_db(db_path)
    safe_limit = max(1, min(limit, 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM call_records
            WHERE human_handoff = 1 OR is_emergency = 1
            ORDER BY is_emergency DESC, created_at DESC
            LIMIT ?;
            """,
            (safe_limit,),
        ).fetchall()
    return [_row_to_record(r) for r in rows]


def delete_call_by_id(call_id: str, db_path: Optional[Path] = None) -> bool:
    """Delete a call record by ID (useful for test cleanup)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM call_records WHERE call_id = ?;", (call_id.strip(),))
        return cur.rowcount > 0


def run_sql_summary_rows(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Run the standard Rooman demonstration SQL query."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT call_id, caller_name, phone_number, intent, language, status, human_handoff, is_demo, created_at
            FROM call_records
            ORDER BY created_at DESC, call_id DESC;
            """
        ).fetchall()
    return [dict(r) for r in rows]
