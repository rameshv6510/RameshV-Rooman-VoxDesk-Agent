"""Run demonstration SQL queries against the populated VoxDesk SQLite database."""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings


def main() -> int:
    db_path = settings.database_path
    if not db_path.exists():
        print(f"Database not found at {db_path}. Run scripts/seed_demo_data.py first.")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    query = (
        "SELECT call_id, caller_name, phone_number, intent, language, status, human_handoff, is_demo, created_at "
        "FROM call_records ORDER BY call_id;"
    )
    print(f"SQLite DB: {db_path}")
    print(f"\nSQL> {query}\n")
    rows = conn.execute(query).fetchall()
    headers = ["call_id", "caller_name", "phone_number", "intent", "lang", "status", "handoff", "demo"]
    print(" | ".join(f"{h:<24}" if h in ("intent", "status") else f"{h:<14}" for h in headers))
    print("-" * 145)
    for r in rows:
        vals = [
            str(r["call_id"] or ""),
            str(r["caller_name"] or "NULL"),
            str(r["phone_number"] or "NULL"),
            str(r["intent"] or ""),
            str(r["language"] or "NULL"),
            str(r["status"] or ""),
            str(r["human_handoff"]),
            str(r["is_demo"]),
        ]
        print(" | ".join(f"{v:<24}" if i in (3, 5) else f"{v:<14}" for i, v in enumerate(vals)))

    print(f"\nTotal rows returned: {len(rows)}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
