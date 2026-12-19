"""Firebase Cloud Firestore database layer for FRS (Face Recognition System).

Reads ``FIREBASE_SERVICE_ACCOUNT_JSON`` from the environment, parses it with
``json.loads``, normalizes escaped newlines in ``private_key``, and initializes
``firebase_admin`` safely (checking ``if not firebase_admin._apps:``).

Collections
-----------
- ``teachers``      : teacher accounts (doc ID = lowercase username)
- ``students``      : enrolled student records (doc ID = roll_no)
- ``face_samples``  : individual 100x100 CLAHE face PNGs as base64 strings
- ``attendance``    : daily attendance records (doc ID = ``<roll_no>__<date>``)
- ``models``        : ``trained_model`` doc storing zlib-compressed, base64-encoded
                      float32 PCA matrices (fits comfortably under Firestore's 1 MB limit)
"""

from __future__ import annotations

import base64
import json
import os
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

try:
    import firebase_admin
    from firebase_admin import credentials, firestore

    HAS_FIREBASE = True
except ImportError:
    firebase_admin = None
    credentials = None
    firestore = None
    HAS_FIREBASE = False

DEFAULT_TEACHER_USERNAME = "teacher"
DEFAULT_TEACHER_PASSWORD = "admin123"
DEFAULT_TEACHER_NAME = "Default Teacher"

FIRESTORE_MAX_B64_CHARS = 940_000  # Safety margin below Firestore's 1 MiB doc limit

_db_client = None
_init_error: Optional[str] = None
_init_attempted = False


def _ensure_client():
    """Lazily initialize Firebase Admin and return the Firestore client (or None)."""
    global _db_client, _init_error, _init_attempted
    if _db_client is not None:
        return _db_client
    if _init_attempted:
        return None
    _init_attempted = True

    if not HAS_FIREBASE:
        _init_error = "firebase-admin package is not installed."
        return None

    raw = (
        os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")
        or os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSO")
        or ""
    ).strip()
    if not raw:
        _init_error = "FIREBASE_SERVICE_ACCOUNT_JSON is not set in Vercel Environment Variables."
        return None

    try:
        # Strip accidental wrapping single/double quotes around the env var
        while len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
            raw = raw[1:-1].strip()

        # Support Base64-encoded service account JSON when not starting with '{'
        if not raw.startswith("{"):
            compact = "".join(raw.split())
            pad = len(compact) % 4
            if pad:
                compact += "=" * (4 - pad)
            raw = base64.b64decode(compact).decode("utf-8").strip()
            while len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                raw = raw[1:-1].strip()

        # Allow raw newlines/control characters inside JSON strings
        cred_dict = json.loads(raw, strict=False)
        if not isinstance(cred_dict, dict):
            raise ValueError("Service account JSON must be an object.")
        if isinstance(cred_dict.get("private_key"), str):
            cred_dict["private_key"] = cred_dict["private_key"].replace("\\n", "\n")

        if not firebase_admin._apps:
            cred = credentials.Certificate(cred_dict)
            firebase_admin.initialize_app(cred)

        _db_client = firestore.client()
        _init_error = None
        return _db_client
    except Exception as exc:
        _init_error = f"Firebase initialization failed: {exc}"
        print(f"[FRS] {_init_error}")
        return None


def _require_client():
    client = _ensure_client()
    if client is None:
        raise RuntimeError(
            _init_error
            or "Firebase Firestore is not configured. Set FIREBASE_SERVICE_ACCOUNT_JSON."
        )
    return client


def is_db_configured() -> bool:
    """Return True when Firebase Cloud Firestore is initialized and ready."""
    return _ensure_client() is not None


def get_backend_name() -> str:
    return "firestore" if is_db_configured() else "unconfigured"


def get_db_error() -> Optional[str]:
    _ensure_client()
    return _init_error


def _is_integrity_error(exc: Exception) -> bool:
    return "already exists" in str(exc).lower() or exc.__class__.__name__ in (
        "AlreadyExists",
        "Conflict",
    )


def _public_teacher(data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not data:
        return None
    out = dict(data)
    out.pop("password_hash", None)
    return out


# ---------------------------------------------------------------------------
# Initialization & Default Teacher Seed
# ---------------------------------------------------------------------------


def init_db() -> None:
    """Initialize Firestore and safely seed the default teacher account."""
    client = _ensure_client()
    if client is None:
        return

    doc_ref = client.collection("teachers").document(DEFAULT_TEACHER_USERNAME)
    snap = doc_ref.get()
    if not snap.exists:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            doc_ref.create(
                {
                    "id": DEFAULT_TEACHER_USERNAME,
                    "username": DEFAULT_TEACHER_USERNAME,
                    "full_name": DEFAULT_TEACHER_NAME,
                    "password_hash": generate_password_hash(DEFAULT_TEACHER_PASSWORD),
                    "department": "Mathematics",
                    "created_at": now,
                }
            )
        except Exception as exc:
            if not _is_integrity_error(exc):
                print(f"[FRS] Default teacher seed warning: {exc}")


# ---------------------------------------------------------------------------
# Teachers (Authentication)
# ---------------------------------------------------------------------------


def create_teacher(username: str, full_name: str, password: str, department: str = "") -> Dict[str, Any]:
    client = _require_client()
    clean_user = username.strip().lower()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_ref = client.collection("teachers").document(clean_user)
    payload = {
        "id": clean_user,
        "username": clean_user,
        "full_name": full_name.strip(),
        "password_hash": generate_password_hash(password),
        "department": department.strip(),
        "created_at": now,
    }
    doc_ref.create(payload)  # Raises AlreadyExists if username is taken
    return _public_teacher(payload)


def get_teacher_by_id(teacher_id: Any) -> Optional[Dict[str, Any]]:
    client = _ensure_client()
    if client is None or not teacher_id:
        return None
    snap = client.collection("teachers").document(str(teacher_id).strip().lower()).get()
    return _public_teacher(snap.to_dict()) if snap.exists else None


def get_teacher_by_username(username: str) -> Optional[Dict[str, Any]]:
    return get_teacher_by_id(username)


def verify_teacher_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    client = _ensure_client()
    clean_user = username.strip().lower()
    if client is None:
        return None
    snap = client.collection("teachers").document(clean_user).get()
    if not snap.exists:
        return None
    data = snap.to_dict() or {}
    pw_hash = data.get("password_hash", "")
    if not pw_hash or not check_password_hash(pw_hash, password):
        return None
    return _public_teacher(data)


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
    client = _require_client()
    clean_roll = roll_no.strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "id": clean_roll,
        "roll_no": clean_roll,
        "name": name.strip(),
        "section_class": section_class.strip(),
        "department": department.strip(),
        "year": year.strip(),
        "image_count": 0,
        "created_at": now,
    }
    client.collection("students").document(clean_roll).create(payload)
    return payload


def list_students() -> List[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return []
    docs = [d.to_dict() for d in client.collection("students").stream()]
    docs = [d for d in docs if d]
    docs.sort(key=lambda s: str(s.get("roll_no", "")))
    return docs


def get_student_by_id(student_id: Any) -> Optional[Dict[str, Any]]:
    client = _ensure_client()
    if client is None or not student_id:
        return None
    snap = client.collection("students").document(str(student_id).strip()).get()
    return snap.to_dict() if snap.exists else None


def get_student_by_roll(roll_no: str) -> Optional[Dict[str, Any]]:
    return get_student_by_id(roll_no)


def update_student_image_count(student_id: Any, count: int) -> None:
    client = _ensure_client()
    if client is None or not student_id:
        return
    client.collection("students").document(str(student_id).strip()).update({"image_count": int(count)})


def delete_student(student_id: Any) -> Optional[Dict[str, Any]]:
    client = _require_client()
    sid = str(student_id).strip()
    doc_ref = client.collection("students").document(sid)
    snap = doc_ref.get()
    if not snap.exists:
        return None
    student = snap.to_dict() or {"id": sid, "roll_no": sid}
    roll_no = str(student.get("roll_no", sid))

    # Cascade delete face_samples and attendance for this student
    for sample_snap in client.collection("face_samples").where("roll_no", "==", roll_no).stream():
        sample_snap.reference.delete()
    for att_snap in client.collection("attendance").where("student_id", "==", sid).stream():
        att_snap.reference.delete()
    doc_ref.delete()
    return student


# ---------------------------------------------------------------------------
# Face Samples (Each 100x100 CLAHE PNG stored as base64 in its own doc)
# ---------------------------------------------------------------------------


def save_face_sample(
    student_id: Any,
    roll_no: str,
    image_bytes: bytes,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    client = _require_client()
    sid = str(student_id).strip()
    clean_roll = roll_no.strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    existing_docs = list(client.collection("face_samples").where("roll_no", "==", clean_roll).stream())
    if not filename:
        indices = []
        for snap in existing_docs:
            data = snap.to_dict() or {}
            stem = Path(str(data.get("filename", ""))).stem
            if stem.startswith("face_"):
                try:
                    indices.append(int(stem.split("_", 1)[1]))
                except ValueError:
                    pass
        next_idx = max(indices, default=0) + 1
        filename = f"face_{next_idx:03d}.png"

    doc_id = f"{clean_roll}__{filename}"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "id": doc_id,
        "student_id": sid,
        "roll_no": clean_roll,
        "filename": filename,
        "image_b64": b64,
        "created_at": now,
    }
    client.collection("face_samples").document(doc_id).set(payload)

    new_count = count_face_samples(clean_roll)
    update_student_image_count(sid, new_count)
    return {
        "id": doc_id,
        "student_id": sid,
        "roll_no": clean_roll,
        "filename": filename,
        "created_at": now,
        "image_count": new_count,
    }


def list_face_sample_names(roll_no: str) -> List[str]:
    client = _ensure_client()
    if client is None:
        return []
    names = [
        str((s.to_dict() or {}).get("filename", ""))
        for s in client.collection("face_samples").where("roll_no", "==", roll_no.strip()).stream()
    ]
    return sorted(n for n in names if n)


def list_all_face_samples() -> List[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return []
    out: List[Dict[str, Any]] = []
    for snap in client.collection("face_samples").stream():
        data = snap.to_dict() or {}
        b64 = data.get("image_b64")
        if not b64:
            continue
        try:
            raw = base64.b64decode(b64)
        except Exception:
            continue
        out.append(
            {
                "student_id": data.get("student_id"),
                "roll_no": str(data.get("roll_no", "")),
                "filename": str(data.get("filename", "")),
                "image_bytes": raw,
            }
        )
    out.sort(key=lambda r: (r["roll_no"], r["filename"]))
    return out


def get_face_sample_bytes(roll_no: str, filename: str) -> Optional[bytes]:
    client = _ensure_client()
    if client is None:
        return None
    doc_id = f"{roll_no.strip()}__{filename}"
    snap = client.collection("face_samples").document(doc_id).get()
    if not snap.exists:
        return None
    b64 = (snap.to_dict() or {}).get("image_b64")
    if not b64:
        return None
    return base64.b64decode(b64)


def count_face_samples(roll_no: Optional[str] = None) -> int:
    client = _ensure_client()
    if client is None:
        return 0
    if roll_no:
        return sum(1 for _ in client.collection("face_samples").where("roll_no", "==", roll_no.strip()).stream())
    return sum(1 for _ in client.collection("face_samples").stream())


# ---------------------------------------------------------------------------
# Attendance (Doc ID = "<roll_no>__<YYYY-MM-DD>" prevents same-day duplicates)
# ---------------------------------------------------------------------------


def mark_attendance(
    student_id: Any,
    confidence: float,
    distance: float,
    method: str = "upload",
    date_str: Optional[str] = None,
    time_str: Optional[str] = None,
) -> Dict[str, Any]:
    client = _require_client()
    sid = str(student_id).strip()
    student = get_student_by_id(sid) or {"id": sid, "roll_no": sid, "name": sid, "section_class": "", "department": "", "year": ""}
    roll_no = str(student.get("roll_no", sid))

    now = datetime.now()
    date_val = date_str or now.strftime("%Y-%m-%d")
    time_val = time_str or now.strftime("%H:%M:%S")
    doc_id = f"{roll_no}__{date_val}"
    doc_ref = client.collection("attendance").document(doc_id)

    snap = doc_ref.get()
    if snap.exists:
        return {"already_marked": True, "record": snap.to_dict()}

    payload = {
        "id": doc_id,
        "student_id": sid,
        "roll_no": roll_no,
        "name": student.get("name", roll_no),
        "section_class": student.get("section_class", ""),
        "department": student.get("department", ""),
        "year": student.get("year", ""),
        "date": date_val,
        "time": time_val,
        "confidence": round(float(confidence), 2),
        "distance": round(float(distance), 4),
        "method": method,
    }
    try:
        doc_ref.create(payload)
        return {"already_marked": False, "record": payload}
    except Exception as exc:
        if _is_integrity_error(exc):
            existing = doc_ref.get().to_dict() or payload
            return {"already_marked": True, "record": existing}
        raise


def list_attendance(date_filter: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return []
    query = client.collection("attendance")
    if date_filter:
        query = query.where("date", "==", date_filter.strip())
    rows = [d.to_dict() for d in query.stream()]
    rows = [r for r in rows if r]
    rows.sort(key=lambda r: (str(r.get("date", "")), str(r.get("time", ""))), reverse=True)
    return rows[:limit]


def delete_attendance(record_id: Any) -> bool:
    client = _require_client()
    doc_ref = client.collection("attendance").document(str(record_id).strip())
    if not doc_ref.get().exists:
        return False
    doc_ref.delete()
    return True


def get_attendance_sheet(
    date_filter: Optional[str] = None,
    roll_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return []
    roll_query = (roll_filter or "").strip().lower()
    students = list_students()
    if roll_query:
        students = [
            s for s in students
            if roll_query in str(s.get("roll_no", "")).lower() or roll_query in str(s.get("name", "")).lower()
        ]
    if not students:
        return []

    all_att = list_attendance(date_filter=date_filter, limit=10000)
    if date_filter:
        dates = [date_filter.strip()]
    else:
        dates = sorted({str(r.get("date", "")) for r in all_att if r.get("date")}, reverse=True)

    by_key = {(str(r.get("student_id", r.get("roll_no", ""))), str(r.get("date", ""))): r for r in all_att}
    sheet: List[Dict[str, Any]] = []
    for d in dates:
        for s in students:
            sid = str(s.get("id", s.get("roll_no", "")))
            rec = by_key.get((sid, d))
            if rec:
                sheet.append(
                    {
                        "id": rec.get("id"),
                        "student_id": sid,
                        "date": d,
                        "roll_no": s.get("roll_no", ""),
                        "name": s.get("name", ""),
                        "section_class": s.get("section_class", ""),
                        "time": rec.get("time", "—"),
                        "status": "Present",
                        "confidence": rec.get("confidence", 0.0),
                        "distance": rec.get("distance", 0.0),
                        "method": rec.get("method", "—"),
                    }
                )
            else:
                sheet.append(
                    {
                        "id": None,
                        "student_id": sid,
                        "date": d,
                        "roll_no": s.get("roll_no", ""),
                        "name": s.get("name", ""),
                        "section_class": s.get("section_class", ""),
                        "time": "—",
                        "status": "Absent",
                        "confidence": 0.0,
                        "distance": 0.0,
                        "method": "—",
                    }
                )
    return sheet


def get_student_attendance_summary(roll_filter: Optional[str] = None) -> Dict[str, Any]:
    client = _ensure_client()
    if client is None:
        return {"total_days": 0, "students": []}
    roll_query = (roll_filter or "").strip().lower()
    students = list_students()
    all_att = list_attendance(limit=10000)

    all_dates = {str(r.get("date", "")) for r in all_att if r.get("date")}
    total_days = len(all_dates)

    present_dates: Dict[str, set] = {}
    for r in all_att:
        sid = str(r.get("student_id", r.get("roll_no", "")))
        if r.get("date"):
            present_dates.setdefault(sid, set()).add(str(r["date"]))

    summary = []
    for s in students:
        roll = str(s.get("roll_no", ""))
        name = str(s.get("name", ""))
        if roll_query and roll_query not in roll.lower() and roll_query not in name.lower():
            continue
        sid = str(s.get("id", roll))
        present = len(present_dates.get(sid, set()))
        absent = max(0, total_days - present)
        pct = round((present / total_days) * 100.0, 1) if total_days > 0 else 0.0
        summary.append(
            {
                "student_id": sid,
                "roll_no": roll,
                "name": name,
                "section_class": s.get("section_class", ""),
                "present_days": present,
                "absent_days": absent,
                "total_days": total_days,
                "percentage": pct,
            }
        )
    return {"total_days": total_days, "students": summary}


# ---------------------------------------------------------------------------
# Trained PCA Model (models/trained_model: zlib-compressed float32 + base64)
# ---------------------------------------------------------------------------


def save_trained_model(
    model_bytes: bytes,
    num_samples: int,
    num_students: int,
    n_components: int,
    variance_retained: float,
    threshold: float,
) -> Dict[str, Any]:
    client = _require_client()
    compressed = zlib.compress(model_bytes, level=9)
    model_b64 = base64.b64encode(compressed).decode("ascii")
    if len(model_b64) > FIRESTORE_MAX_B64_CHARS:
        raise ValueError(
            f"Compressed PCA model ({len(model_b64):,} chars) exceeds Firestore's 1 MB document limit. "
            "Try training with fewer principal components (k)."
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta = {
        "num_samples": int(num_samples),
        "num_students": int(num_students),
        "n_components": int(n_components),
        "variance_retained": round(float(variance_retained), 4),
        "threshold": float(threshold),
        "trained_at": now,
        "compressed_bytes": len(compressed),
    }
    client.collection("models").document("trained_model").set({**meta, "model_b64": model_b64})
    return meta


def get_model_state() -> Optional[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return None
    snap = client.collection("models").document("trained_model").get()
    if not snap.exists:
        return None
    data = snap.to_dict() or {}
    data.pop("model_b64", None)
    return data


def load_trained_model() -> Optional[Dict[str, Any]]:
    client = _ensure_client()
    if client is None:
        return None
    snap = client.collection("models").document("trained_model").get()
    if not snap.exists:
        return None
    data = snap.to_dict() or {}
    b64 = data.pop("model_b64", None)
    if not b64:
        return None
    raw_compressed = base64.b64decode(b64)
    try:
        model_bytes = zlib.decompress(raw_compressed)
    except zlib.error:
        model_bytes = raw_compressed
    data["model_bytes"] = model_bytes
    return data


def save_model_state(
    num_samples: int,
    num_students: int,
    n_components: int,
    variance_retained: float,
    threshold: float,
) -> Dict[str, Any]:
    client = _require_client()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    update_fields = {
        "num_samples": int(num_samples),
        "num_students": int(num_students),
        "n_components": int(n_components),
        "variance_retained": round(float(variance_retained), 4),
        "threshold": float(threshold),
        "trained_at": now,
    }
    client.collection("models").document("trained_model").update(update_fields)
    return update_fields


def get_dashboard_stats() -> Dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    configured = is_db_configured()
    if not configured:
        return {
            "total_students": 0,
            "total_images": 0,
            "today_present": 0,
            "total_attendance": 0,
            "today_date": today,
            "db_configured": False,
            "db_backend": "unconfigured",
            "db_error": get_db_error(),
            "model": None,
        }

    students = list_students()
    total_images = count_face_samples()
    all_att = list_attendance(limit=10000)
    today_present = sum(1 for r in all_att if str(r.get("date", "")) == today)
    return {
        "total_students": len(students),
        "total_images": total_images,
        "today_present": today_present,
        "total_attendance": len(all_att),
        "today_date": today,
        "db_configured": True,
        "db_backend": "firestore",
        "db_error": None,
        "model": get_model_state(),
    }
