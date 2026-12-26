"""SQLite database layer for FRS — Eigenface Attendance System."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from werkzeug.security import check_password_hash, generate_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_USE_TMP_STORAGE = bool(os.environ.get("VERCEL")) or not os.access(PROJECT_ROOT, os.W_OK)
MODELS_DIR = Path("/tmp/frs/models") if _USE_TMP_STORAGE else PROJECT_ROOT / "models"
DB_PATH = MODELS_DIR / "frs.db"

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "frs2026"
DEFAULT_ADMIN_NAME = "Department Admin"
DEFAULT_ADMIN_DEPARTMENT = "Mathematics"


IST = timezone(timedelta(hours=5, minutes=30))


def ist_now() -> datetime:
    """Return the current datetime in IST (Asia/Kolkata, UTC+05:30)."""
    return datetime.now(IST)


def ist_today_str() -> str:
    """Return today's date string (YYYY-MM-DD) in IST (Asia/Kolkata)."""
    return ist_now().date().isoformat()


def ist_time_str() -> str:
    """Return the current time string (hh:mm:ss AM/PM) in IST (Asia/Kolkata)."""
    return ist_now().strftime("%I:%M:%S %p")


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    """Safely add a missing column to an existing SQLite table."""
    existing = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db() -> None:
    """Create database tables if they do not already exist and seed default teacher."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS teachers (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                full_name     TEXT NOT NULL,
                department    TEXT NOT NULL DEFAULT 'Mathematics',
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS students (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name         TEXT NOT NULL,
                section      TEXT NOT NULL DEFAULT '',
                department   TEXT NOT NULL DEFAULT 'Mathematics',
                semester     TEXT DEFAULT '',
                sample_count INTEGER NOT NULL DEFAULT 0,
                created_at   TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id  INTEGER NOT NULL,
                date        TEXT NOT NULL,
                time        TEXT NOT NULL,
                confidence  REAL,
                status      TEXT NOT NULL DEFAULT 'Present',
                created_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE (student_id, date)
            );

            CREATE TABLE IF NOT EXISTS model_meta (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                n_components       INTEGER NOT NULL,
                n_samples          INTEGER NOT NULL,
                n_students         INTEGER NOT NULL DEFAULT 0,
                explained_variance REAL,
                model_path         TEXT,
                trained_at         TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );
            """
        )

        # Lightweight schema migrations for existing local DB files
        _ensure_column(conn, "students", "section", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "students", "sample_count", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "model_meta", "n_students", "INTEGER NOT NULL DEFAULT 0")

        # Pre-seed the default teacher account once (hashed password, never plaintext)
        existing = conn.execute(
            "SELECT id FROM teachers WHERE username = ?",
            (DEFAULT_ADMIN_USERNAME,),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO teachers (username, full_name, department, password_hash)
                VALUES (?, ?, ?, ?)
                """,
                (
                    DEFAULT_ADMIN_USERNAME,
                    DEFAULT_ADMIN_NAME,
                    DEFAULT_ADMIN_DEPARTMENT,
                    generate_password_hash(DEFAULT_ADMIN_PASSWORD),
                ),
            )


# ---------------------------------------------------------------------------
# Teacher Authentication Helpers
# ---------------------------------------------------------------------------

def _public_teacher(row: sqlite3.Row) -> dict[str, Any]:
    """Strip password_hash before returning a teacher record."""
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "department": row["department"],
        "created_at": row["created_at"],
    }


def create_teacher(
    username: str,
    full_name: str,
    password: str,
    department: str = "Mathematics",
) -> dict[str, Any]:
    """Hash password and insert a new teacher record."""
    password_hash = generate_password_hash(password)
    try:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO teachers (username, full_name, department, password_hash)
                VALUES (?, ?, ?, ?)
                """,
                (username.strip(), full_name.strip(), department.strip() or "Mathematics", password_hash),
            )
            row = conn.execute(
                "SELECT id, username, full_name, department, created_at FROM teachers WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"Username '{username}' is already registered.") from exc
    return _public_teacher(row)


def verify_teacher(username: str, password: str) -> dict[str, Any] | None:
    """Validate credentials against the stored hash. Returns public teacher dict or None."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, full_name, department, password_hash, created_at
            FROM teachers
            WHERE username = ?
            """,
            (username.strip(),),
        ).fetchone()
    if row is None:
        return None
    if not check_password_hash(row["password_hash"], password):
        return None
    return _public_teacher(row)


def get_teacher_by_id(teacher_id: int) -> dict[str, Any] | None:
    """Fetch a teacher record by primary key without exposing password_hash."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, full_name, department, created_at
            FROM teachers
            WHERE id = ?
            """,
            (teacher_id,),
        ).fetchone()
    return _public_teacher(row) if row else None


# ---------------------------------------------------------------------------
# Student Helpers
# ---------------------------------------------------------------------------

def get_students() -> list[dict[str, Any]]:
    """Return all enrolled students ordered by roll number."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, roll_no, name, section, department, semester, sample_count, created_at
            FROM students
            ORDER BY roll_no ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_student_by_roll(roll_no: str) -> dict[str, Any] | None:
    """Fetch a single student record by roll number (case-insensitive)."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, roll_no, name, section, department, semester, sample_count, created_at
            FROM students
            WHERE UPPER(roll_no) = UPPER(?)
            """,
            (roll_no.strip(),),
        ).fetchone()
    return dict(row) if row else None


def add_student(
    roll_no: str,
    name: str,
    section: str = "",
    department: str = "Mathematics",
    semester: str = "",
    sample_count: int = 0,
) -> dict[str, Any]:
    """Insert a new student into SQLite."""
    clean_roll = roll_no.strip().upper()
    try:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO students (roll_no, name, section, department, semester, sample_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_roll,
                    name.strip(),
                    section.strip().upper(),
                    department.strip() or "Mathematics",
                    semester.strip(),
                    int(sample_count),
                ),
            )
            row = conn.execute(
                """
                SELECT id, roll_no, name, section, department, semester, sample_count, created_at
                FROM students
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"Roll number '{clean_roll}' is already enrolled.") from exc
    return dict(row)


def update_student_sample_count(student_id: int, sample_count: int) -> None:
    """Update the number of stored face samples for a student."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE students SET sample_count = ? WHERE id = ?",
            (int(sample_count), student_id),
        )


def delete_student(student_id: int) -> dict[str, Any] | None:
    """Delete a student by ID and return the deleted record (or None if missing)."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, roll_no, name FROM students WHERE id = ?",
            (student_id,),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
    return dict(row)


# ---------------------------------------------------------------------------
# Attendance Helpers
# ---------------------------------------------------------------------------

def get_students_map_by_roll() -> dict[str, dict[str, Any]]:
    """Return enrolled students keyed by uppercase roll number for fast lookup."""
    return {s["roll_no"].upper(): s for s in get_students()}


def is_marked_today(student_id: int) -> bool:
    """Check whether a student already has an attendance row for today (IST)."""
    today = ist_today_str()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM attendance WHERE student_id = ? AND date = ? LIMIT 1",
            (student_id, today),
        ).fetchone()
    return row is not None


def mark_attendance(
    student_id: int,
    confidence: float | None = None,
    status: str = "Present",
) -> dict[str, Any]:
    """Mark attendance for a student today (IST). Raises ValueError on invalid/duplicate."""
    today_str = ist_today_str()
    time_str = ist_time_str()

    with get_connection() as conn:
        student = conn.execute(
            "SELECT id, roll_no, name FROM students WHERE id = ?",
            (student_id,),
        ).fetchone()
        if student is None:
            raise ValueError("Student not found.")

        try:
            cursor = conn.execute(
                """
                INSERT INTO attendance (student_id, date, time, confidence, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (student_id, today_str, time_str, confidence, status),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Attendance already marked today for {student['name']}.") from exc

        row = conn.execute(
            """
            SELECT
                a.id, a.date, a.time, a.confidence, a.status,
                s.roll_no, s.name, s.section, s.department, s.semester
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            WHERE a.id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
    return dict(row)


def set_attendance_status(
    student_id: int,
    target_date: str,
    status: str = "Present",
) -> dict[str, Any]:
    """Insert or override a student's Present/Absent status for a specific date."""
    clean_status = status.strip().capitalize()
    if clean_status not in ("Present", "Absent"):
        raise ValueError("Status must be 'Present' or 'Absent'.")

    now_time = ist_time_str()
    with get_connection() as conn:
        student = conn.execute(
            "SELECT id FROM students WHERE id = ?",
            (student_id,),
        ).fetchone()
        if student is None:
            raise ValueError("Student not found.")

        conn.execute(
            """
            INSERT INTO attendance (student_id, date, time, confidence, status)
            VALUES (?, ?, ?, NULL, ?)
            ON CONFLICT(student_id, date) DO UPDATE SET
                status = excluded.status,
                time = CASE
                    WHEN attendance.status = excluded.status AND attendance.time IS NOT NULL AND attendance.time != '' AND attendance.time != '—'
                    THEN attendance.time
                    ELSE excluded.time
                END
            """,
            (student_id, target_date, now_time, clean_status),
        )
        row = conn.execute(
            """
            SELECT
                a.id, a.student_id, a.date, a.time, a.confidence, a.status,
                s.roll_no, s.name, s.section, s.department, s.semester
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            WHERE a.student_id = ? AND a.date = ?
            """,
            (student_id, target_date),
        ).fetchone()
    return dict(row)


def update_attendance_status_by_id(record_id: int, status: str) -> dict[str, Any] | None:
    """Toggle an existing attendance record's status between Present and Absent."""
    clean_status = status.strip().capitalize()
    if clean_status not in ("Present", "Absent"):
        raise ValueError("Status must be 'Present' or 'Absent'.")

    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE attendance SET status = ? WHERE id = ?",
            (clean_status, record_id),
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            """
            SELECT
                a.id, a.student_id, a.date, a.time, a.confidence, a.status,
                s.roll_no, s.name, s.section, s.department, s.semester
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            WHERE a.id = ?
            """,
            (record_id,),
        ).fetchone()
    return dict(row)


def clear_all_attendance() -> int:
    """Delete all attendance rows from SQLite while keeping students and samples intact."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM attendance")
        return int(cursor.rowcount or 0)


def get_today_attendance() -> list[dict[str, Any]]:
    """Return today's attendance entries joined with student details (IST)."""
    return get_attendance_records(date_filter=ist_today_str())


def get_attendance_records(
    date_filter: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Return attendance records with optional date, date-range, and text search filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if date_filter:
        clauses.append("a.date = ?")
        params.append(date_filter)
    else:
        if start_date:
            clauses.append("a.date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("a.date <= ?")
            params.append(end_date)

    if search:
        pattern = f"%{search.strip()}%"
        clauses.append("(s.roll_no LIKE ? OR s.name LIKE ? OR s.section LIKE ? OR s.department LIKE ?)")
        params.extend([pattern, pattern, pattern, pattern])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            a.id,
            a.student_id,
            a.date,
            a.time,
            a.confidence,
            a.status,
            s.roll_no,
            s.name,
            s.section,
            s.department,
            s.semester
        FROM attendance a
        JOIN students s ON s.id = a.student_id
        {where_sql}
        ORDER BY a.date DESC, a.time DESC
    """
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def restore_attendance_records(records: list[dict[str, Any]]) -> int:
    """Restore cached attendance records into SQLite without creating duplicates."""
    if not records:
        return 0
    restored = 0
    with get_connection() as conn:
        roll_rows = conn.execute("SELECT id, UPPER(roll_no) AS roll_upper FROM students").fetchall()
        roll_to_id = {row["roll_upper"]: row["id"] for row in roll_rows}

        for rec in records:
            if not isinstance(rec, dict):
                continue
            roll_upper = str(rec.get("roll_no") or rec.get("roll_number") or "").strip().upper()
            student_id = roll_to_id.get(roll_upper)
            if student_id is None:
                continue
            rec_date = str(rec.get("date", "")).strip()[:10]
            try:
                datetime.strptime(rec_date, "%Y-%m-%d")
            except ValueError:
                continue
            raw_time = str(rec.get("time", "")).strip()
            rec_time = raw_time if raw_time and raw_time not in ("—", "--") else "--"
            status = str(rec.get("status", "Present")).strip()
            if status not in ("Present", "Absent"):
                continue
            conf = rec.get("confidence")
            conf_val = float(conf) if conf is not None else None
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO attendance (student_id, date, time, confidence, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (student_id, rec_date, rec_time, conf_val, status),
            )
            if cursor.rowcount > 0:
                restored += 1
    return restored


def get_attendance_summary() -> dict[str, Any]:
    """Compute top-level attendance KPIs including students below 75% attendance."""
    today = ist_today_str()
    with get_connection() as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        today_present = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date = ? AND status = 'Present'",
            (today,),
        ).fetchone()[0]
        total_session_days = conn.execute(
            "SELECT COUNT(DISTINCT date) FROM attendance"
        ).fetchone()[0]

        student_rows = conn.execute(
            """
            SELECT
                s.id,
                s.roll_no,
                s.name,
                s.section,
                SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS present_days
            FROM students s
            LEFT JOIN attendance a ON a.student_id = s.id
            GROUP BY s.id
            ORDER BY s.roll_no ASC
            """
        ).fetchall()

    today_pct = round((today_present / total_students) * 100.0, 1) if total_students > 0 else 0.0

    below_75_students: list[dict[str, Any]] = []
    if total_session_days > 0:
        for row in student_rows:
            present = int(row["present_days"] or 0)
            pct = round((present / total_session_days) * 100.0, 1)
            if pct < 75.0:
                below_75_students.append(
                    {
                        "id": row["id"],
                        "roll_no": row["roll_no"],
                        "name": row["name"],
                        "section": row["section"],
                        "present_days": present,
                        "total_days": int(total_session_days),
                        "attendance_pct": pct,
                    }
                )
        below_75_students.sort(key=lambda item: item["attendance_pct"])

    return {
        "total_students": int(total_students),
        "today_present_count": int(today_present),
        "today_attendance_pct": today_pct,
        "total_session_days": int(total_session_days),
        "below_75_count": len(below_75_students),
        "below_75_students": below_75_students,
    }


# ---------------------------------------------------------------------------
# Model Metadata Helpers
# ---------------------------------------------------------------------------

def save_model_meta(
    n_components: int,
    n_samples: int,
    n_students: int,
    explained_variance: float,
    model_path: str,
) -> dict[str, Any]:
    """Persist PCA Eigenface training summary into SQLite."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO model_meta (n_components, n_samples, n_students, explained_variance, model_path)
            VALUES (?, ?, ?, ?, ?)
            """,
            (int(n_components), int(n_samples), int(n_students), float(explained_variance), model_path),
        )
        row = conn.execute(
            """
            SELECT id, n_components, n_samples, n_students, explained_variance, model_path, trained_at
            FROM model_meta
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
    return dict(row)


def get_system_stats() -> dict[str, Any]:
    """Return aggregate counts from SQLite for the dashboard status strip."""
    today = ist_today_str()
    with get_connection() as conn:
        teacher_count = conn.execute("SELECT COUNT(*) FROM teachers").fetchone()[0]
        student_count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        today_count = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date = ?",
            (today,),
        ).fetchone()[0]
        total_records = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        latest_model = conn.execute(
            """
            SELECT n_components, n_samples, n_students, explained_variance, trained_at, model_path
            FROM model_meta
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

    try:
        db_display = DB_PATH.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        db_display = DB_PATH.as_posix()

    return {
        "teachers_count": teacher_count,
        "students_count": student_count,
        "today_attendance_count": today_count,
        "total_attendance_records": total_records,
        "latest_model": dict(latest_model) if latest_model else None,
        "database_path": db_display,
    }
