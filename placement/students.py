"""Local demo profiles. A UI selection is not production authentication."""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

FIELDS = ("student_id", "name", "cgpa", "branch", "graduation_year", "active_backlogs",
          "tenth_percentage", "twelfth_percentage", "gap_months")


def init_demo_database(path, seed_path, *, reset=False):
    path = Path(path)
    if path.exists() and not reset:
        return
    records = json.loads(Path(seed_path).read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    # A sqlite connection's own context manager handles the transaction only.
    # The outer closing() releases its file handle on success and on failure.
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS students (student_id TEXT PRIMARY KEY, name TEXT, "
                         "cgpa REAL, branch TEXT, graduation_year INTEGER, active_backlogs INTEGER, "
                         "tenth_percentage REAL, twelfth_percentage REAL, gap_months INTEGER)")
            if reset:
                conn.execute("DELETE FROM students")
            conn.executemany("INSERT INTO students VALUES (?,?,?,?,?,?,?,?,?)",
                             [tuple(record.get(key) for key in FIELDS) for record in records])


class StudentStore:
    def __init__(self, path):
        self.path = Path(path)

    def _connect(self):
        if not self.path.is_file():
            raise RuntimeError("No student database. Run: python placement_setup.py")
        conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def get(self, student_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", student_id or ""):
            return None
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
        return dict(row) if row else None

    def choices(self):
        with closing(self._connect()) as conn:
            return [dict(row) for row in conn.execute("SELECT student_id, name FROM students ORDER BY student_id")]
