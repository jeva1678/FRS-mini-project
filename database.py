"""SQLite database layer for the FRS (Face Recognition System)."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/tmp") if os.environ.get("VERCEL") else (BASE_DIR / "data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_ROOT / "database.db"

DEFAULT_TEACHER_USERNAME = "teacher"
DEFAULT_TEACHER_PASSWORD = "admin123"
DEFAULT_TEACHER_NAME = "Default Teacher"


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection configured with row dicts and foreign keys."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create database tables if they do not already exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                section_class TEXT NOT NULL DEFAULT '',
                department TEXT NOT NULL DEFAULT '',
                year TEXT NOT NULL DEFAULT '',
                image_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                distance REAL NOT NULL DEFAULT 0.0,
                method TEXT NOT NULL DEFAULT 'upload',
                UNIQUE(student_id, date),
                FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                num_samples INTEGER NOT NULL DEFAULT 0,
                num_students INTEGER NOT NULL DEFAULT 0,
                n_components INTEGER NOT NULL DEFAULT 0,
                variance_retained REAL NOT NULL DEFAULT 0.0,
                threshold REAL NOT NULL DEFAULT 2500.0,
                trained_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS teachers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed default teacher account if it does not exist yet (safe for fresh /tmp DBs & cold starts)
        existing_default = conn.execute(
            "SELECT id FROM teachers WHERE LOWER(username) = LOWER(?)",
            (DEFAULT_TEACHER_USERNAME,),
        ).fetchone()
        if existing_default is None:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT OR IGNORE INTO teachers (username, full_name, password_hash, department, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    DEFAULT_TEACHER_USERNAME,
                    DEFAULT_TEACHER_NAME,
                    generate_password_hash(DEFAULT_TEACHER_PASSWORD),
                    "Mathematics",
                    now,
                ),
            )

        # Lightweight migration for existing databases created before section_class
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(students)").fetchall()}
        if "section_class" not in cols:
            conn.execute("ALTER TABLE students ADD COLUMN section_class TEXT NOT NULL DEFAULT ''")

        conn.commit()


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def _public_teacher(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    """Convert a teacher row to a dict without exposing password_hash."""
    if row is None:
        return None
    data = dict(row)
    data.pop("password_hash", None)
    return data


# ---------------------------------------------------------------------------
# Teachers (Authentication)
# ---------------------------------------------------------------------------


def create_teacher(username: str, full_name: str, password: str, department: str = "") -> Dict[str, Any]:
    """Create a new teacher account with a hashed password."""
    clean_user = username.strip().lower()
    clean_name = full_name.strip()
    clean_dept = department.strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pw_hash = generate_password_hash(password)

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO teachers (username, full_name, password_hash, department, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_user, clean_name, pw_hash, clean_dept, now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM teachers WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _public_teacher(row)


def get_teacher_by_id(teacher_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM teachers WHERE id = ?", (teacher_id,)).fetchone()
    return _public_teacher(row)


def get_teacher_by_username(username: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM teachers WHERE LOWER(username) = LOWER(?)",
            (username.strip(),),
        ).fetchone()
    return _public_teacher(row)


def verify_teacher_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Return public teacher dict if credentials match, otherwise None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM teachers WHERE LOWER(username) = LOWER(?)",
            (username.strip(),),
        ).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password):
        return None
    return _public_teacher(row)


# ---------------------------------------------------------------------------
# Students
# ---------------------------------------------------------------------------


def add_student(
    roll_no: str,
    name: str,
    section_class: str = "",
    department: str = "",
    year: str = "",
) -> Dict[str, Any]:
    """Insert a new student record or raise sqlite3.IntegrityError on duplicate roll_no."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO students (roll_no, name, section_class, department, year, image_count, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (
                roll_no.strip(),
                name.strip(),
                section_class.strip(),
                department.strip(),
                year.strip(),
                now,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM students WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def list_students() -> List[Dict[str, Any]]:
    """Return all students sorted by roll number."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY roll_no ASC").fetchall()
    return [dict(r) for r in rows]


def get_student_by_id(student_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    return _row_to_dict(row)


def get_student_by_roll(roll_no: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no.strip(),)).fetchone()
    return _row_to_dict(row)


def update_student_image_count(student_id: int, count: int) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE students SET image_count = ? WHERE id = ?", (count, student_id))
        conn.commit()


def delete_student(student_id: int) -> Optional[Dict[str, Any]]:
    """Delete a student (cascading attendance) and return the deleted record."""
    student = get_student_by_id(student_id)
    if not student:
        return None
    with get_connection() as conn:
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
        conn.commit()
    return student


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------


def mark_attendance(
    student_id: int,
    confidence: float,
    distance: float,
    method: str = "upload",
    date_str: Optional[str] = None,
    time_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Record attendance once per student per day.

    Returns a dict with ``already_marked`` indicating whether a record already
    existed for that date.
    """
    now = datetime.now()
    date_val = date_str or now.strftime("%Y-%m-%d")
    time_val = time_str or now.strftime("%H:%M:%S")

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT * FROM attendance WHERE student_id = ? AND date = ?",
            (student_id, date_val),
        ).fetchone()
        if existing:
            return {"already_marked": True, "record": dict(existing)}

        cur = conn.execute(
            """
            INSERT INTO attendance (student_id, date, time, confidence, distance, method)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (student_id, date_val, time_val, round(float(confidence), 2), round(float(distance), 2), method),
        )
        conn.commit()
        row = conn.execute(
            """
            SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            WHERE a.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return {"already_marked": False, "record": dict(row)}


def list_attendance(date_filter: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    """Return attendance records joined with student metadata."""
    with get_connection() as conn:
        if date_filter:
            rows = conn.execute(
                """
                SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
                FROM attendance a
                JOIN students s ON s.id = a.student_id
                WHERE a.date = ?
                ORDER BY a.date DESC, a.time DESC
                LIMIT ?
                """,
                (date_filter, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
                FROM attendance a
                JOIN students s ON s.id = a.student_id
                ORDER BY a.date DESC, a.time DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_attendance(record_id: int) -> bool:
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def get_attendance_sheet(
    date_filter: Optional[str] = None,
    roll_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build a complete Present/Absent sheet across active dates (or a selected date)."""
    roll_query = (roll_filter or "").strip().lower()
    with get_connection() as conn:
        students = [dict(r) for r in conn.execute("SELECT * FROM students ORDER BY roll_no ASC").fetchall()]
        if roll_query:
            students = [
                s for s in students
                if roll_query in s["roll_no"].lower() or roll_query in s["name"].lower()
            ]
        if not students:
            return []

        if date_filter:
            dates = [date_filter.strip()]
            att_rows = conn.execute("SELECT * FROM attendance WHERE date = ?", (date_filter.strip(),)).fetchall()
        else:
            date_rows = conn.execute("SELECT DISTINCT date FROM attendance ORDER BY date DESC").fetchall()
            dates = [str(r["date"]) for r in date_rows]
            att_rows = conn.execute("SELECT * FROM attendance").fetchall()

    by_key = {(int(r["student_id"]), str(r["date"])): dict(r) for r in att_rows}
    sheet: List[Dict[str, Any]] = []
    for d in dates:
        for s in students:
            rec = by_key.get((int(s["id"]), d))
            if rec:
                sheet.append({
                    "id": rec["id"],
                    "student_id": s["id"],
                    "date": d,
                    "roll_no": s["roll_no"],
                    "name": s["name"],
                    "section_class": s.get("section_class", ""),
                    "time": rec["time"],
                    "status": "Present",
                    "confidence": rec["confidence"],
                    "distance": rec["distance"],
                    "method": rec["method"],
                })
            else:
                sheet.append({
                    "id": None,
                    "student_id": s["id"],
                    "date": d,
                    "roll_no": s["roll_no"],
                    "name": s["name"],
                    "section_class": s.get("section_class", ""),
                    "time": "—",
                    "status": "Absent",
                    "confidence": 0.0,
                    "distance": 0.0,
                    "method": "—",
                })
    return sheet


def get_student_attendance_summary(roll_filter: Optional[str] = None) -> Dict[str, Any]:
    """Compute overall attendance percentage for each enrolled student."""
    roll_query = (roll_filter or "").strip().lower()
    with get_connection() as conn:
        total_days = int(conn.execute("SELECT COUNT(DISTINCT date) FROM attendance").fetchone()[0])
        students = [dict(r) for r in conn.execute("SELECT * FROM students ORDER BY roll_no ASC").fetchall()]
        counts = conn.execute(
            "SELECT student_id, COUNT(DISTINCT date) AS present_days FROM attendance GROUP BY student_id"
        ).fetchall()

    present_map = {int(r["student_id"]): int(r["present_days"]) for r in counts}
    summary = []
    for s in students:
        if roll_query and roll_query not in s["roll_no"].lower() and roll_query not in s["name"].lower():
            continue
        present = present_map.get(int(s["id"]), 0)
        absent = max(0, total_days - present)
        pct = round((present / total_days) * 100.0, 1) if total_days > 0 else 0.0
        summary.append({
            "student_id": s["id"],
            "roll_no": s["roll_no"],
            "name": s["name"],
            "section_class": s.get("section_class", ""),
            "present_days": present,
            "absent_days": absent,
            "total_days": total_days,
            "percentage": pct,
        })

    return {"total_days": total_days, "students": summary}


# ---------------------------------------------------------------------------
# Model State & Dashboard Stats
# ---------------------------------------------------------------------------


def save_model_state(
    num_samples: int,
    num_students: int,
    n_components: int,
    variance_retained: float,
    threshold: float,
) -> Dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_state (id, num_samples, num_students, n_components, variance_retained, threshold, trained_at)
            VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                num_samples = excluded.num_samples,
                num_students = excluded.num_students,
                n_components = excluded.n_components,
                variance_retained = excluded.variance_retained,
                threshold = excluded.threshold,
                trained_at = excluded.trained_at
            """,
            (num_samples, num_students, n_components, round(float(variance_retained), 4), float(threshold), now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM model_state WHERE id = 1").fetchone()
    return dict(row)


def get_model_state() -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM model_state WHERE id = 1").fetchone()
    return _row_to_dict(row)


def get_dashboard_stats() -> Dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with get_connection() as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        total_images = conn.execute("SELECT COALESCE(SUM(image_count), 0) FROM students").fetchone()[0]
        today_present = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today,)).fetchone()[0]
        total_attendance = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    return {
        "total_students": int(total_students),
        "total_images": int(total_images),
        "today_present": int(today_present),
        "total_attendance": int(total_attendance),
        "today_date": today,
        "model": get_model_state(),
    }
