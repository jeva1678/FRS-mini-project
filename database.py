"""Database layer for FRS — supports PostgreSQL (DATABASE_URL/POSTGRES_URL) with SQLite fallback.

When DATABASE_URL or POSTGRES_URL is set (e.g. Neon, Supabase, Vercel Postgres,
or Render Postgres), all tables—including `students`, `face_samples`,
`attendance`, `trained_model`, and `teachers`—are stored persistently in
PostgreSQL so Vercel serverless instances share the exact same data and model.

When neither variable is set, falls back to local SQLite (`data/database.db` or
`/tmp/database.db` on Vercel) and `is_db_configured()` returns False so the
dashboard can warn the operator.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from werkzeug.security import check_password_hash, generate_password_hash

try:
    import psycopg2
    import psycopg2.extras

    HAS_PSYCOPG2 = True
except ImportError:
    psycopg2 = None
    HAS_PSYCOPG2 = False


def _resolve_postgres_url() -> str:
    raw = (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://"):]
    return raw


DATABASE_URL = _resolve_postgres_url()
USE_POSTGRES = bool(DATABASE_URL and HAS_PSYCOPG2)

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/tmp") if os.environ.get("VERCEL") else (BASE_DIR / "data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_ROOT / "database.db"

DEFAULT_TEACHER_USERNAME = "teacher"
DEFAULT_TEACHER_PASSWORD = "admin123"
DEFAULT_TEACHER_NAME = "Default Teacher"


def is_db_configured() -> bool:
    """Return True when DATABASE_URL or POSTGRES_URL is configured."""
    return bool(DATABASE_URL)


def get_backend_name() -> str:
    return "postgresql" if USE_POSTGRES else "sqlite"


def _sql(query: str) -> str:
    """Convert `?` placeholders to `%s` when using PostgreSQL."""
    return query.replace("?", "%s") if USE_POSTGRES else query


def _to_bytes(val: Any) -> Optional[bytes]:
    if val is None:
        return None
    if isinstance(val, memoryview):
        return val.tobytes()
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    return bytes(val)


@contextmanager
def _db_cursor() -> Iterator[Tuple[Any, Any]]:
    """Yield (conn, cursor) with automatic commit/rollback and cleanup."""
    if USE_POSTGRES:
        conn = psycopg2.connect(DATABASE_URL, connect_timeout=10)
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            yield conn, cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()
    else:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        cur = conn.cursor()
        try:
            yield conn, cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()


def _dict_or_none(row: Any) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def _public_teacher(row: Any) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    data = dict(row)
    data.pop("password_hash", None)
    return data


# ---------------------------------------------------------------------------
# Schema Initialization & Default Teacher Seed
# ---------------------------------------------------------------------------


def init_db() -> None:
    """Create all tables in PostgreSQL (or SQLite fallback) and seed default teacher."""
    with _db_cursor() as (_, cur):
        if USE_POSTGRES:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS students (
                    id SERIAL PRIMARY KEY,
                    roll_no TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    section_class TEXT NOT NULL DEFAULT '',
                    department TEXT NOT NULL DEFAULT '',
                    year TEXT NOT NULL DEFAULT '',
                    image_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS face_samples (
                    id SERIAL PRIMARY KEY,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    roll_no TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    image_bytes BYTEA NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(student_id, filename)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance (
                    id SERIAL PRIMARY KEY,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    distance DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    method TEXT NOT NULL DEFAULT 'upload',
                    UNIQUE(student_id, date)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS trained_model (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    model_bytes BYTEA NOT NULL,
                    num_samples INTEGER NOT NULL DEFAULT 0,
                    num_students INTEGER NOT NULL DEFAULT 0,
                    n_components INTEGER NOT NULL DEFAULT 0,
                    variance_retained DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    threshold DOUBLE PRECISION NOT NULL DEFAULT 650.0,
                    trained_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS teachers (
                    id SERIAL PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    department TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                """
                INSERT INTO teachers (username, full_name, password_hash, department, created_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (username) DO NOTHING
                """,
                (
                    DEFAULT_TEACHER_USERNAME,
                    DEFAULT_TEACHER_NAME,
                    generate_password_hash(DEFAULT_TEACHER_PASSWORD),
                    "Mathematics",
                    now,
                ),
            )
        else:
            cur.executescript(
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

                CREATE TABLE IF NOT EXISTS face_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    roll_no TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    image_bytes BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(student_id, filename),
                    FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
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

                CREATE TABLE IF NOT EXISTS trained_model (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    model_bytes BLOB NOT NULL,
                    num_samples INTEGER NOT NULL DEFAULT 0,
                    num_students INTEGER NOT NULL DEFAULT 0,
                    n_components INTEGER NOT NULL DEFAULT 0,
                    variance_retained REAL NOT NULL DEFAULT 0.0,
                    threshold REAL NOT NULL DEFAULT 650.0,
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
            cols = {row["name"] for row in cur.execute("PRAGMA table_info(students)").fetchall()}
            if "section_class" not in cols:
                cur.execute("ALTER TABLE students ADD COLUMN section_class TEXT NOT NULL DEFAULT ''")

            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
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


def _is_integrity_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    if HAS_PSYCOPG2 and isinstance(exc, psycopg2.IntegrityError):
        return True
    return False


# ---------------------------------------------------------------------------
# Teachers (Authentication)
# ---------------------------------------------------------------------------


def create_teacher(username: str, full_name: str, password: str, department: str = "") -> Dict[str, Any]:
    clean_user = username.strip().lower()
    clean_name = full_name.strip()
    clean_dept = department.strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pw_hash = generate_password_hash(password)

    with _db_cursor() as (_, cur):
        if USE_POSTGRES:
            cur.execute(
                """
                INSERT INTO teachers (username, full_name, password_hash, department, created_at)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (clean_user, clean_name, pw_hash, clean_dept, now),
            )
            return _public_teacher(cur.fetchone())
        cur.execute(
            """
            INSERT INTO teachers (username, full_name, password_hash, department, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_user, clean_name, pw_hash, clean_dept, now),
        )
        cur.execute("SELECT * FROM teachers WHERE id = ?", (cur.lastrowid,))
        return _public_teacher(cur.fetchone())


def get_teacher_by_id(teacher_id: int) -> Optional[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("SELECT * FROM teachers WHERE id = ?"), (teacher_id,))
        return _public_teacher(cur.fetchone())


def get_teacher_by_username(username: str) -> Optional[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("SELECT * FROM teachers WHERE LOWER(username) = LOWER(?)"), (username.strip(),))
        return _public_teacher(cur.fetchone())


def verify_teacher_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("SELECT * FROM teachers WHERE LOWER(username) = LOWER(?)"), (username.strip(),))
        row = cur.fetchone()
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
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_cursor() as (_, cur):
        if USE_POSTGRES:
            cur.execute(
                """
                INSERT INTO students (roll_no, name, section_class, department, year, image_count, created_at)
                VALUES (%s, %s, %s, %s, %s, 0, %s)
                RETURNING *
                """,
                (roll_no.strip(), name.strip(), section_class.strip(), department.strip(), year.strip(), now),
            )
            return dict(cur.fetchone())
        cur.execute(
            """
            INSERT INTO students (roll_no, name, section_class, department, year, image_count, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (roll_no.strip(), name.strip(), section_class.strip(), department.strip(), year.strip(), now),
        )
        cur.execute("SELECT * FROM students WHERE id = ?", (cur.lastrowid,))
        return dict(cur.fetchone())


def list_students() -> List[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute("SELECT * FROM students ORDER BY roll_no ASC")
        return [dict(r) for r in cur.fetchall()]


def get_student_by_id(student_id: int) -> Optional[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("SELECT * FROM students WHERE id = ?"), (student_id,))
        return _dict_or_none(cur.fetchone())


def get_student_by_roll(roll_no: str) -> Optional[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("SELECT * FROM students WHERE roll_no = ?"), (roll_no.strip(),))
        return _dict_or_none(cur.fetchone())


def update_student_image_count(student_id: int, count: int) -> None:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("UPDATE students SET image_count = ? WHERE id = ?"), (int(count), student_id))


def delete_student(student_id: int) -> Optional[Dict[str, Any]]:
    student = get_student_by_id(student_id)
    if not student:
        return None
    with _db_cursor() as (_, cur):
        cur.execute(_sql("DELETE FROM students WHERE id = ?"), (student_id,))
    return student


# ---------------------------------------------------------------------------
# Face Samples (Stored persistently in PostgreSQL BYTEA / SQLite BLOB)
# ---------------------------------------------------------------------------


def save_face_sample(student_id: int, roll_no: str, image_bytes: bytes, filename: Optional[str] = None) -> Dict[str, Any]:
    """Save a normalized 100x100 grayscale PNG face sample into `face_samples`."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_cursor() as (_, cur):
        if not filename:
            cur.execute(_sql("SELECT filename FROM face_samples WHERE student_id = ?"), (student_id,))
            existing_indices = []
            for row in cur.fetchall():
                stem = Path(row["filename"]).stem
                if stem.startswith("face_"):
                    try:
                        existing_indices.append(int(stem.split("_", 1)[1]))
                    except ValueError:
                        pass
            next_idx = max(existing_indices, default=0) + 1
            filename = f"face_{next_idx:03d}.png"

        payload = psycopg2.Binary(image_bytes) if USE_POSTGRES else image_bytes
        if USE_POSTGRES:
            cur.execute(
                """
                INSERT INTO face_samples (student_id, roll_no, filename, image_bytes, created_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (student_id, filename) DO UPDATE SET image_bytes = EXCLUDED.image_bytes
                RETURNING id, student_id, roll_no, filename, created_at
                """,
                (student_id, roll_no, filename, payload, now),
            )
            saved = dict(cur.fetchone())
        else:
            cur.execute(
                """
                INSERT INTO face_samples (student_id, roll_no, filename, image_bytes, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id, filename) DO UPDATE SET image_bytes = excluded.image_bytes
                """,
                (student_id, roll_no, filename, payload, now),
            )
            saved = {
                "id": cur.lastrowid,
                "student_id": student_id,
                "roll_no": roll_no,
                "filename": filename,
                "created_at": now,
            }

        cur.execute(_sql("SELECT COUNT(*) AS cnt FROM face_samples WHERE student_id = ?"), (student_id,))
        cnt = int(cur.fetchone()["cnt"])
        cur.execute(_sql("UPDATE students SET image_count = ? WHERE id = ?"), (cnt, student_id))
        saved["image_count"] = cnt
        return saved


def list_face_sample_names(roll_no: str) -> List[str]:
    with _db_cursor() as (_, cur):
        cur.execute(
            _sql("SELECT filename FROM face_samples WHERE roll_no = ? ORDER BY filename ASC"),
            (roll_no,),
        )
        return [str(r["filename"]) for r in cur.fetchall()]


def list_all_face_samples() -> List[Dict[str, Any]]:
    """Return every face sample (with raw PNG bytes) for PCA training."""
    with _db_cursor() as (_, cur):
        cur.execute("SELECT student_id, roll_no, filename, image_bytes FROM face_samples ORDER BY roll_no ASC, filename ASC")
        rows = []
        for r in cur.fetchall():
            rows.append({
                "student_id": r["student_id"],
                "roll_no": str(r["roll_no"]),
                "filename": str(r["filename"]),
                "image_bytes": _to_bytes(r["image_bytes"]),
            })
        return rows


def get_face_sample_bytes(roll_no: str, filename: str) -> Optional[bytes]:
    with _db_cursor() as (_, cur):
        cur.execute(
            _sql("SELECT image_bytes FROM face_samples WHERE roll_no = ? AND filename = ?"),
            (roll_no, filename),
        )
        row = cur.fetchone()
    return _to_bytes(row["image_bytes"]) if row else None


def count_face_samples(roll_no: Optional[str] = None) -> int:
    with _db_cursor() as (_, cur):
        if roll_no:
            cur.execute(_sql("SELECT COUNT(*) AS cnt FROM face_samples WHERE roll_no = ?"), (roll_no,))
        else:
            cur.execute("SELECT COUNT(*) AS cnt FROM face_samples")
        return int(cur.fetchone()["cnt"])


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
    now = datetime.now()
    date_val = date_str or now.strftime("%Y-%m-%d")
    time_val = time_str or now.strftime("%H:%M:%S")

    with _db_cursor() as (_, cur):
        cur.execute(
            _sql("SELECT * FROM attendance WHERE student_id = ? AND date = ?"),
            (student_id, date_val),
        )
        existing = cur.fetchone()
        if existing:
            return {"already_marked": True, "record": dict(existing)}

        if USE_POSTGRES:
            cur.execute(
                """
                INSERT INTO attendance (student_id, date, time, confidence, distance, method)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (student_id, date_val, time_val, round(float(confidence), 2), round(float(distance), 4), method),
            )
            new_id = cur.fetchone()["id"]
        else:
            cur.execute(
                """
                INSERT INTO attendance (student_id, date, time, confidence, distance, method)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (student_id, date_val, time_val, round(float(confidence), 2), round(float(distance), 4), method),
            )
            new_id = cur.lastrowid

        cur.execute(
            _sql(
                """
                SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
                FROM attendance a
                JOIN students s ON s.id = a.student_id
                WHERE a.id = ?
                """
            ),
            (new_id,),
        )
        return {"already_marked": False, "record": dict(cur.fetchone())}


def list_attendance(date_filter: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    with _db_cursor() as (_, cur):
        if date_filter:
            cur.execute(
                _sql(
                    """
                    SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
                    FROM attendance a
                    JOIN students s ON s.id = a.student_id
                    WHERE a.date = ?
                    ORDER BY a.date DESC, a.time DESC
                    LIMIT ?
                    """
                ),
                (date_filter, limit),
            )
        else:
            cur.execute(
                _sql(
                    """
                    SELECT a.*, s.roll_no, s.name, s.section_class, s.department, s.year
                    FROM attendance a
                    JOIN students s ON s.id = a.student_id
                    ORDER BY a.date DESC, a.time DESC
                    LIMIT ?
                    """
                ),
                (limit,),
            )
        return [dict(r) for r in cur.fetchall()]


def delete_attendance(record_id: int) -> bool:
    with _db_cursor() as (_, cur):
        cur.execute(_sql("DELETE FROM attendance WHERE id = ?"), (record_id,))
        return cur.rowcount > 0


def get_attendance_sheet(
    date_filter: Optional[str] = None,
    roll_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    roll_query = (roll_filter or "").strip().lower()
    with _db_cursor() as (_, cur):
        cur.execute("SELECT * FROM students ORDER BY roll_no ASC")
        students = [dict(r) for r in cur.fetchall()]
        if roll_query:
            students = [
                s for s in students
                if roll_query in s["roll_no"].lower() or roll_query in s["name"].lower()
            ]
        if not students:
            return []

        if date_filter:
            dates = [date_filter.strip()]
            cur.execute(_sql("SELECT * FROM attendance WHERE date = ?"), (date_filter.strip(),))
            att_rows = cur.fetchall()
        else:
            cur.execute("SELECT DISTINCT date FROM attendance ORDER BY date DESC")
            dates = [str(r["date"]) for r in cur.fetchall()]
            cur.execute("SELECT * FROM attendance")
            att_rows = cur.fetchall()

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
    roll_query = (roll_filter or "").strip().lower()
    with _db_cursor() as (_, cur):
        cur.execute("SELECT COUNT(DISTINCT date) AS cnt FROM attendance")
        total_days = int(cur.fetchone()["cnt"])
        cur.execute("SELECT * FROM students ORDER BY roll_no ASC")
        students = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT student_id, COUNT(DISTINCT date) AS present_days FROM attendance GROUP BY student_id")
        counts = cur.fetchall()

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
# Trained PCA Model (Stored persistently in PostgreSQL BYTEA / SQLite BLOB)
# ---------------------------------------------------------------------------


def save_trained_model(
    model_bytes: bytes,
    num_samples: int,
    num_students: int,
    n_components: int,
    variance_retained: float,
    threshold: float,
) -> Dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = psycopg2.Binary(model_bytes) if USE_POSTGRES else model_bytes
    with _db_cursor() as (_, cur):
        if USE_POSTGRES:
            cur.execute(
                """
                INSERT INTO trained_model (id, model_bytes, num_samples, num_students, n_components, variance_retained, threshold, trained_at)
                VALUES (1, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    model_bytes = EXCLUDED.model_bytes,
                    num_samples = EXCLUDED.num_samples,
                    num_students = EXCLUDED.num_students,
                    n_components = EXCLUDED.n_components,
                    variance_retained = EXCLUDED.variance_retained,
                    threshold = EXCLUDED.threshold,
                    trained_at = EXCLUDED.trained_at
                RETURNING num_samples, num_students, n_components, variance_retained, threshold, trained_at
                """,
                (payload, int(num_samples), int(num_students), int(n_components), round(float(variance_retained), 4), float(threshold), now),
            )
            return dict(cur.fetchone())
        cur.execute(
            """
            INSERT INTO trained_model (id, model_bytes, num_samples, num_students, n_components, variance_retained, threshold, trained_at)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                model_bytes = excluded.model_bytes,
                num_samples = excluded.num_samples,
                num_students = excluded.num_students,
                n_components = excluded.n_components,
                variance_retained = excluded.variance_retained,
                threshold = excluded.threshold,
                trained_at = excluded.trained_at
            """,
            (payload, int(num_samples), int(num_students), int(n_components), round(float(variance_retained), 4), float(threshold), now),
        )
        cur.execute("SELECT num_samples, num_students, n_components, variance_retained, threshold, trained_at FROM trained_model WHERE id = 1")
        return dict(cur.fetchone())


def get_model_state() -> Optional[Dict[str, Any]]:
    """Return trained PCA model metadata (without downloading model_bytes)."""
    with _db_cursor() as (_, cur):
        cur.execute(
            "SELECT num_samples, num_students, n_components, variance_retained, threshold, trained_at FROM trained_model WHERE id = 1"
        )
        return _dict_or_none(cur.fetchone())


def load_trained_model() -> Optional[Dict[str, Any]]:
    """Return trained PCA model metadata plus serialized `.npz` bytes."""
    with _db_cursor() as (_, cur):
        cur.execute(
            "SELECT model_bytes, num_samples, num_students, n_components, variance_retained, threshold, trained_at FROM trained_model WHERE id = 1"
        )
        row = cur.fetchone()
    if row is None:
        return None
    data = dict(row)
    data["model_bytes"] = _to_bytes(data["model_bytes"])
    return data


def save_model_state(
    num_samples: int,
    num_students: int,
    n_components: int,
    variance_retained: float,
    threshold: float,
) -> Dict[str, Any]:
    """Update model metadata row without modifying stored model_bytes."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_cursor() as (_, cur):
        cur.execute(
            _sql(
                """
                UPDATE trained_model
                SET num_samples = ?, num_students = ?, n_components = ?,
                    variance_retained = ?, threshold = ?, trained_at = ?
                WHERE id = 1
                """
            ),
            (int(num_samples), int(num_students), int(n_components), round(float(variance_retained), 4), float(threshold), now),
        )
        cur.execute(
            "SELECT num_samples, num_students, n_components, variance_retained, threshold, trained_at FROM trained_model WHERE id = 1"
        )
        return _dict_or_none(cur.fetchone()) or {}


def get_dashboard_stats() -> Dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with _db_cursor() as (_, cur):
        cur.execute("SELECT COUNT(*) AS cnt FROM students")
        total_students = int(cur.fetchone()["cnt"])
        cur.execute("SELECT COUNT(*) AS cnt FROM face_samples")
        total_images = int(cur.fetchone()["cnt"])
        cur.execute(_sql("SELECT COUNT(*) AS cnt FROM attendance WHERE date = ?"), (today,))
        today_present = int(cur.fetchone()["cnt"])
        cur.execute("SELECT COUNT(*) AS cnt FROM attendance")
        total_attendance = int(cur.fetchone()["cnt"])
    return {
        "total_students": total_students,
        "total_images": total_images,
        "today_present": today_present,
        "total_attendance": total_attendance,
        "today_date": today,
        "db_configured": is_db_configured(),
        "db_backend": get_backend_name(),
        "model": get_model_state(),
    }
