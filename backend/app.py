"""Flask entry point for FRS — Eigenface Attendance System."""

from __future__ import annotations

import csv
import io
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from flask import Flask, Response, jsonify, make_response, redirect, request, send_from_directory, session, url_for

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Allow running via both `python backend/app.py` and `python -m backend.app`
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.auth import (  # noqa: E402
    get_current_teacher,
    is_safe_next_url,
    login_required_api,
    login_required_page,
    validate_registration,
)
from backend.database import (  # noqa: E402
    DB_PATH,
    add_student,
    clear_all_attendance,
    create_teacher,
    delete_student,
    get_attendance_records,
    get_attendance_summary,
    get_student_by_roll,
    get_students,
    get_students_map_by_roll,
    get_system_stats,
    get_today_attendance,
    init_db,
    is_marked_today,
    ist_now,
    ist_today_str,
    mark_attendance,
    restore_attendance_records,
    save_model_meta,
    set_attendance_status,
    update_attendance_status_by_id,
    update_student_sample_count,
    verify_teacher,
)
from backend.eigenface_engine import (  # noqa: E402
    EigenfaceEngine,
    sanitize_roll_no,
)
from backend.liveness import LivenessManager  # noqa: E402

APP_TITLE = "FRS — Eigenface Attendance System"

# Disable implicit static serving so protected HTML files (dashboard.html)
# cannot bypass @login_required_page.
app = Flask(__name__, static_folder=None)
app.secret_key = os.environ.get("SECRET_KEY", "frs-eigenface-static-secret-2026")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FRS_COOKIE_SECURE", "0") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
)

engine = EigenfaceEngine()
liveness_manager = LivenessManager()

# Ensure SQLite schema & default teacher account exist on startup/import
init_db()


@app.before_request
def ensure_database_initialized():
    """Ensure SQLite DB in /tmp exists and default teacher is seeded on cold start."""
    if not DB_PATH.exists():
        init_db()


@app.after_request
def add_camera_permissions_policy(response):
    """Explicitly allow camera access for same-origin pages."""
    response.headers.setdefault("Permissions-Policy", "camera=(self)")
    return response


# ---------------------------------------------------------------------------
# Static Assets (CSS / JS only)
# ---------------------------------------------------------------------------

@app.get("/css/<path:filename>")
def serve_css(filename: str):
    return send_from_directory(FRONTEND_DIR / "css", filename)


@app.get("/js/<path:filename>")
def serve_js(filename: str):
    return send_from_directory(FRONTEND_DIR / "js", filename)


@app.get("/static/<path:filename>")
def serve_static_asset(filename: str):
    """Serve static assets from frontend/static or root static/ directory."""
    for base in (FRONTEND_DIR / "static", PROJECT_ROOT / "static"):
        candidate = (base / filename).resolve()
        if base.resolve() in candidate.parents and candidate.is_file():
            return send_from_directory(base, filename)
    return jsonify({"error": "Static asset not found."}), 404


@app.get("/manifest.webmanifest")
def serve_manifest():
    """Serve the PWA web app manifest anonymously with the spec MIME type."""
    return send_from_directory(
        FRONTEND_DIR / "static",
        "manifest.webmanifest",
        mimetype="application/manifest+json",
    )


@app.get("/icons/<path:filename>")
def serve_pwa_icon(filename: str):
    """Serve PWA icon PNGs anonymously."""
    return send_from_directory(
        FRONTEND_DIR / "static" / "icons",
        filename,
        mimetype="image/png",
    )


@app.get("/sw.js")
def serve_service_worker():
    """Serve root-scoped PWA service worker with no-cache headers."""
    resp = send_from_directory(
        FRONTEND_DIR / "static",
        "sw.js",
        mimetype="application/javascript",
    )
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/pwa.js")
def serve_pwa_script():
    """Serve shared PWA registration script anonymously."""
    resp = send_from_directory(
        FRONTEND_DIR / "js",
        "pwa.js",
        mimetype="application/javascript",
    )
    resp.headers["Cache-Control"] = "no-cache"
    return resp


# ---------------------------------------------------------------------------
# Public Pages
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    """Serve the public landing page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/login")
def login_page():
    """Dedicated teacher login & registration page."""
    if get_current_teacher() is not None:
        return redirect(url_for("dashboard_page"))
    return send_from_directory(FRONTEND_DIR, "login.html")


def _clear_session_cookie(response):
    """Clear Flask session cookie with the exact attributes used during login."""
    response.delete_cookie(
        key=app.config.get("SESSION_COOKIE_NAME", "session"),
        path=app.config.get("SESSION_COOKIE_PATH", "/"),
        domain=app.config.get("SESSION_COOKIE_DOMAIN"),
        secure=bool(app.config.get("SESSION_COOKIE_SECURE", False)),
        httponly=bool(app.config.get("SESSION_COOKIE_HTTPONLY", True)),
        samesite=app.config.get("SESSION_COOKIE_SAMESITE", "Lax"),
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.get("/logout")
def logout_page():
    """Clear session and return to login page."""
    try:
        session.clear()
    except Exception:
        pass
    return _clear_session_cookie(redirect(url_for("login_page")))


# ---------------------------------------------------------------------------
# Protected Teacher Pages
# ---------------------------------------------------------------------------

@app.get("/dashboard")
@login_required_page
def dashboard_page():
    """Protected Teacher Dashboard with sidebar tabs (no-store to block Back-button bfcache flashes)."""
    resp = make_response(send_from_directory(FRONTEND_DIR, "dashboard.html"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.get("/dashboard.html")
@login_required_page
def dashboard_html_redirect():
    """Redirect direct requests to /dashboard.html through auth guard."""
    return redirect(url_for("dashboard_page"))


@app.get("/enroll")
@login_required_page
def enroll_route():
    return redirect("/dashboard#enroll")


@app.get("/attendance")
@login_required_page
def attendance_route():
    return redirect("/dashboard#attendance")


@app.get("/review")
@login_required_page
def review_route():
    return redirect("/dashboard#review")


@app.get("/math-lab")
@login_required_page
def math_lab_route():
    return redirect("/dashboard#math-lab")


# ---------------------------------------------------------------------------
# Auth API Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/auth/login")
def api_login():
    """Authenticate a teacher and establish a secure server-side session."""
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    next_url = str(data.get("next", "")).strip()

    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    teacher = verify_teacher(username, password)
    if teacher is None:
        return jsonify({"error": "Invalid username or password."}), 401

    # Clear old session contents to mitigate session fixation
    session.clear()
    session.permanent = True
    session["teacher"] = teacher["username"]
    session["teacher_id"] = teacher["id"]
    session["teacher_profile"] = {
        "id": teacher["id"],
        "username": teacher["username"],
        "full_name": teacher["full_name"],
        "department": teacher["department"],
    }

    target = next_url if is_safe_next_url(next_url) and next_url != "/login" else "/dashboard"
    return jsonify({"ok": True, "teacher": teacher, "redirect": target})


@app.post("/api/auth/register")
def api_register():
    """Register a new teacher with a hashed password and start their session."""
    data = request.get_json(silent=True) or {}
    full_name = str(data.get("full_name", "")).strip()
    username = str(data.get("username", "")).strip()
    department = str(data.get("department", "Mathematics")).strip() or "Mathematics"
    password = str(data.get("password", ""))

    validation_error = validate_registration(username, full_name, password)
    if validation_error:
        return jsonify({"error": validation_error}), 400

    try:
        teacher = create_teacher(username, full_name, password, department)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409

    session.clear()
    session.permanent = True
    session["teacher"] = teacher["username"]
    session["teacher_id"] = teacher["id"]
    session["teacher_profile"] = {
        "id": teacher["id"],
        "username": teacher["username"],
        "full_name": teacher["full_name"],
        "department": teacher["department"],
    }

    return jsonify({"ok": True, "teacher": teacher, "redirect": "/dashboard"}), 201


@app.post("/api/auth/firebase-session")
def api_firebase_session():
    """Establish a Flask session for an authenticated Firebase teacher user."""
    data = request.get_json(silent=True) or {}
    uid = str(data.get("uid", "")).strip()
    email = str(data.get("email", "")).strip()
    display_name = str(data.get("displayName", "")).strip()

    if not uid or not email or "@" not in email:
        return jsonify({"error": "Valid Firebase uid and email are required."}), 400

    full_name = display_name or email.split("@", 1)[0]
    session.clear()
    session.permanent = True
    session["teacher"] = email
    session["teacher_id"] = 1
    session["teacher_profile"] = {
        "id": 1,
        "username": email,
        "email": email,
        "full_name": full_name,
        "department": "Department of Mathematics",
        "uid": uid,
    }
    return jsonify(
        {
            "ok": True,
            "teacher": session["teacher_profile"],
            "redirect": "/dashboard",
        }
    )


@app.post("/api/auth/logout")
def api_logout():
    """Log out the current teacher and clear their session cookie cleanly."""
    try:
        session.clear()
    except Exception:
        pass
    resp = jsonify({"ok": True, "redirect": "/login"})
    return _clear_session_cookie(resp), 200


@app.get("/api/auth/me")
@login_required_api
def api_me():
    """Return the currently authenticated teacher profile."""
    return jsonify({"teacher": get_current_teacher()})


# ---------------------------------------------------------------------------
# Public Health & Aggregate Status Endpoints (no personal data)
# ---------------------------------------------------------------------------

@app.get("/api/health")
def api_health():
    """Basic health check endpoint."""
    return jsonify(
        {
            "status": "ok",
            "app": APP_TITLE,
            "timestamp": ist_now().isoformat(timespec="seconds"),
        }
    )


@app.get("/api/status")
def api_status():
    """Aggregate SQLite counts, dataset status, and math-stack readiness."""
    db_stats = get_system_stats()
    model_status = engine.status()
    return jsonify(
        {
            "status": "ok",
            "app": APP_TITLE,
            "authenticated": get_current_teacher() is not None,
            "database": db_stats,
            "model": model_status,
            "timestamp": ist_now().isoformat(timespec="seconds"),
        }
    )


# ---------------------------------------------------------------------------
# Protected Core API Routes (Teacher Login Required)
# ---------------------------------------------------------------------------

@app.get("/api/students")
@login_required_api
def api_students_list():
    """List all enrolled students."""
    students = get_students()
    return jsonify({"count": len(students), "students": students})


@app.post("/api/students")
@login_required_api
def api_students_create():
    """Enroll a student record in SQLite."""
    data = request.get_json(silent=True) or {}
    roll_no = str(data.get("roll_no", "")).strip()
    name = str(data.get("name", "")).strip()
    section = str(data.get("section", "")).strip()
    department = str(data.get("department", "Mathematics")).strip() or "Mathematics"
    semester = str(data.get("semester", "")).strip()

    if not roll_no or not name:
        return jsonify({"error": "Roll number and student name are required."}), 400

    try:
        safe_roll = sanitize_roll_no(roll_no)
        student = add_student(safe_roll, name, section=section, department=department, semester=semester)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"ok": True, "student": student}), 201


@app.delete("/api/students/<identifier>")
@login_required_api
def api_students_delete(identifier: str):
    """Cold-start-safe, idempotent delete by roll_number (or numeric id) with safe PCA retrain."""
    from urllib.parse import unquote

    decoded = unquote(str(identifier or "")).strip()
    if not decoded:
        return jsonify({"error": "Roll number is required."}), 400

    safe_roll = None
    target = None
    try:
        safe_roll = sanitize_roll_no(decoded)
        target = get_student_by_roll(safe_roll)
    except ValueError:
        safe_roll = decoded.upper()
        target = get_student_by_roll(safe_roll)

    deleted = None
    if target is not None:
        deleted = delete_student(int(target["id"]))
    elif decoded.isdigit():
        deleted = delete_student(int(decoded))

    deleted_roll = (deleted["roll_no"] if deleted else safe_roll) or decoded.upper()

    try:
        engine.delete_student_samples(deleted_roll)
    except Exception:
        pass

    retrain_info: dict = {"trained": False, "n_samples": 0, "n_students": 0}
    try:
        retrain_info = engine.retrain_from_dataset()
        if retrain_info.get("trained"):
            save_model_meta(
                n_components=retrain_info["n_components"],
                n_samples=retrain_info["n_samples"],
                n_students=retrain_info["n_students"],
                explained_variance=retrain_info["explained_variance_ratio"],
                model_path=retrain_info["model_path"],
            )
    except Exception as exc:
        retrain_info = {"trained": False, "error": str(exc)}

    remaining_students = get_students()
    try:
        export_dataset = engine.export_dataset_samples()
        export_model = engine.export_model_b64()
    except Exception:
        export_dataset = {}
        export_model = None

    return jsonify(
        {
            "success": True,
            "ok": True,
            "deleted": deleted_roll,
            "deleted_record": deleted,
            "model": retrain_info,
            "students": remaining_students,
            "sync_bundle": {
                "students": remaining_students,
                "dataset": export_dataset,
                "model_b64": export_model,
            },
        }
    )


# ---------------------------------------------------------------------------
# Protected Enrollment, Haar Detection & Auto-PCA Retrain APIs
# ---------------------------------------------------------------------------

@app.post("/api/enroll/validate")
@login_required_api
def api_enroll_validate():
    """Validate Student Name, Roll Number, and Section before webcam capture."""
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    roll_raw = str(data.get("roll_no", "")).strip()
    section = str(data.get("section", "")).strip()

    if len(name) < 2:
        return jsonify({"error": "Student name must be at least 2 characters."}), 400
    if not roll_raw:
        return jsonify({"error": "Roll number is required."}), 400
    if not section:
        return jsonify({"error": "Section is required (e.g., AIML-C)."}), 400

    try:
        safe_roll = sanitize_roll_no(roll_raw)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if get_student_by_roll(safe_roll) is not None:
        return jsonify({"error": f"Roll number '{safe_roll}' is already enrolled."}), 409

    return jsonify({"ok": True, "roll_no": safe_roll, "name": name, "section": section.upper()})


@app.post("/api/enroll/sample")
@login_required_api
def api_enroll_sample():
    """Convert browser-cropped face to grayscale 100x100, normalize, and flatten."""
    data = request.get_json(silent=True) or {}
    image = data.get("image")
    if not image:
        return jsonify({"error": "Missing webcam frame image."}), 400

    try:
        processed = engine.preprocess_face_matrix(image)
        return jsonify(processed)
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except ValueError as exc:
        return jsonify({"detected": False, "error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": f"Preprocessing error: {exc}"}), 500


@app.post("/api/enroll/complete")
@login_required_api
def api_enroll_complete():
    """Persist student in SQLite, save 20 face matrices to /dataset/<roll_no>/, and retrain PCA."""
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    roll_raw = str(data.get("roll_no", "")).strip()
    section = str(data.get("section", "")).strip().upper()
    samples = data.get("samples") or []

    if len(name) < 2:
        return jsonify({"error": "Student name must be at least 2 characters."}), 400
    if not section:
        return jsonify({"error": "Section is required (e.g., AIML-C)."}), 400
    if not isinstance(samples, list) or len(samples) < 5:
        return jsonify({"error": "Please capture valid face samples before enrolling."}), 400

    try:
        safe_roll = sanitize_roll_no(roll_raw)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    existing_student = get_student_by_roll(safe_roll)
    if existing_student is not None:
        name = name or existing_student["name"]
        section = section or existing_student.get("section", "")

    # 1. Save processed 100x100 matrices & flattened vectors to /dataset/<roll_no>/
    try:
        dataset_info = engine.save_student_samples(safe_roll, samples)
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # 2. Persist or update student metadata in SQLite
    try:
        if existing_student is not None:
            update_student_sample_count(existing_student["id"], dataset_info["saved_count"])
            student = get_student_by_roll(safe_roll)
        else:
            student = add_student(
                roll_no=safe_roll,
                name=name,
                section=section,
                department="Mathematics",
                sample_count=dataset_info["saved_count"],
            )
    except ValueError as exc:
        if existing_student is None:
            engine.delete_student_samples(safe_roll)
        return jsonify({"error": str(exc)}), 409

    # 3. Automatically retrain the Eigenfaces (PCA) model
    try:
        model_info = engine.retrain_from_dataset()
        if model_info.get("trained"):
            save_model_meta(
                n_components=model_info["n_components"],
                n_samples=model_info["n_samples"],
                n_students=model_info["n_students"],
                explained_variance=model_info["explained_variance_ratio"],
                model_path=model_info["model_path"],
            )
    except Exception as exc:
        model_info = {"trained": False, "error": str(exc)}

    return (
        jsonify(
            {
                "ok": True,
                "student": student,
                "dataset": dataset_info,
                "model": model_info,
                "sync_bundle": {
                    "students": get_students(),
                    "attendance": get_attendance_records(),
                    "dataset": engine.export_dataset_samples(),
                    "model_b64": engine.export_model_b64(),
                },
            }
        ),
        201,
    )


@app.delete("/api/students/<roll_no>/samples/<int:sample_index>")
@login_required_api
def api_student_delete_sample(roll_no: str, sample_index: int):
    """Delete a single face sample for a student, update count, and retrain PCA."""
    try:
        safe_roll = sanitize_roll_no(roll_no)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    student = get_student_by_roll(safe_roll)
    if student is None:
        return jsonify({"error": "Student not found."}), 404

    try:
        res = engine.delete_single_student_sample(safe_roll, sample_index)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except IndexError as exc:
        return jsonify({"error": str(exc)}), 400

    update_student_sample_count(student["id"], res["sample_count"])

    retrain_info = None
    try:
        retrain_info = engine.retrain_from_dataset()
        if retrain_info.get("trained"):
            save_model_meta(
                n_components=retrain_info["n_components"],
                n_samples=retrain_info["n_samples"],
                n_students=retrain_info["n_students"],
                explained_variance=retrain_info["explained_variance_ratio"],
                model_path=retrain_info["model_path"],
            )
    except Exception as exc:
        retrain_info = {"trained": False, "error": str(exc)}

    return jsonify(
        {
            "ok": True,
            "roll_no": safe_roll,
            "sample_count": res["sample_count"],
            "model": retrain_info,
            "students": get_students(),
            "sync_bundle": {
                "students": get_students(),
                "dataset": engine.export_dataset_samples(),
                "model_b64": engine.export_model_b64(),
            },
        }
    )


@app.post("/api/sync-model")
@login_required_api
def api_sync_model():
    """Restore /tmp SQLite students, attendance, dataset samples, and trained PCA model."""
    data = request.get_json(silent=True) or {}
    students = data.get("students") or []
    attendance = data.get("attendance") or []
    dataset = data.get("dataset") or {}
    model_b64 = data.get("model_b64")

    restored_students = 0
    if isinstance(students, list):
        for s in students:
            if not isinstance(s, dict):
                continue
            roll_raw = str(s.get("roll_no", "")).strip()
            name = str(s.get("name", "")).strip()
            if not roll_raw or not name:
                continue
            try:
                safe_roll = sanitize_roll_no(roll_raw)
            except ValueError:
                continue
            existing = get_student_by_roll(safe_roll)
            sample_count = int(s.get("sample_count") or 0)
            if existing is None:
                try:
                    add_student(
                        roll_no=safe_roll,
                        name=name,
                        section=str(s.get("section", "")).strip().upper(),
                        department=str(s.get("department", "Mathematics")).strip() or "Mathematics",
                        semester=str(s.get("semester", "")).strip(),
                        sample_count=sample_count,
                    )
                    restored_students += 1
                except ValueError:
                    pass
            elif int(existing.get("sample_count") or 0) != sample_count:
                update_student_sample_count(existing["id"], sample_count)

    restored_attendance = restore_attendance_records(attendance) if isinstance(attendance, list) else 0

    try:
        model_status = engine.import_sync_bundle(model_b64=model_b64, dataset=dataset)
        return jsonify(
            {
                "ok": True,
                "restored_students": restored_students,
                "restored_attendance": restored_attendance,
                "model": model_status,
                "students": get_students(),
                "attendance": get_attendance_records(),
                "summary": get_attendance_summary(),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Model sync failed: {exc}"}), 500


@app.post("/api/math/retrain")
@app.post("/api/retrain")
@login_required_api
def api_math_retrain():
    """Manually trigger Eigenfaces PCA model retraining from /dataset/*."""
    try:
        model_info = engine.retrain_from_dataset()
        if model_info.get("trained"):
            save_model_meta(
                n_components=model_info["n_components"],
                n_samples=model_info["n_samples"],
                n_students=model_info["n_students"],
                explained_variance=model_info["explained_variance_ratio"],
                model_path=model_info["model_path"],
            )
        return jsonify(
            {
                "ok": True,
                "model": model_info,
                "sync_bundle": {
                    "students": get_students(),
                    "attendance": get_attendance_records(),
                    "dataset": engine.export_dataset_samples(),
                    "model_b64": engine.export_model_b64(),
                },
            }
        )
    except ImportError as exc:
        return jsonify({"error": f"Math stack not installed: {exc}"}), 503
    except Exception as exc:
        return jsonify({"error": f"Retraining failed: {exc}"}), 500


@app.get("/api/attendance/today")
@login_required_api
def api_attendance_today():
    """Return today's attendance entries."""
    records = get_today_attendance()
    return jsonify({"count": len(records), "records": records})


def _csv_safe(value: object) -> str:
    """Neutralize spreadsheet formula injection when exporting CSV cells."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@"):
        return "'" + text
    return text


@app.get("/api/attendance/summary")
@login_required_api
def api_attendance_summary():
    """Return attendance KPI summary including students below 75%."""
    return jsonify(get_attendance_summary())


@app.get("/api/attendance")
@login_required_api
def api_attendance_review():
    """Return filterable attendance records + live KPI summary."""
    date_filter = request.args.get("date", "").strip() or None
    start_date = request.args.get("start_date", "").strip() or None
    end_date = request.args.get("end_date", "").strip() or None
    search = request.args.get("q", "").strip() or None

    records = get_attendance_records(
        date_filter=date_filter,
        start_date=start_date,
        end_date=end_date,
        search=search,
    )
    return jsonify(
        {
            "count": len(records),
            "records": records,
            "summary": get_attendance_summary(),
        }
    )


@app.patch("/api/attendance/<int:record_id>")
@login_required_api
def api_attendance_toggle(record_id: int):
    """Manual override toggle to edit an existing record's Present/Absent status."""
    data = request.get_json(silent=True) or {}
    status = str(data.get("status", "")).strip()
    roll_no = str(data.get("roll_no", "")).strip()
    rec_date = str(data.get("date", "")).strip()
    try:
        updated = update_attendance_status_by_id(record_id, status)
        if updated is None and roll_no and rec_date:
            student = get_student_by_roll(roll_no)
            if student is not None:
                updated = set_attendance_status(student["id"], rec_date, status)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if updated is None:
        return jsonify({"error": "Attendance record not found."}), 404

    return jsonify(
        {
            "ok": True,
            "record": updated,
            "summary": get_attendance_summary(),
            "attendance": get_attendance_records(),
        }
    )


@app.put("/api/attendance/override")
@login_required_api
def api_attendance_override():
    """Manual override upsert for any student and date (Present / Absent)."""
    data = request.get_json(silent=True) or {}
    raw_id = data.get("student_id")
    roll_no = str(data.get("roll_no", "")).strip()
    target_date = str(data.get("date", "")).strip() or ist_today_str()
    status = str(data.get("status", "Present")).strip()

    student_id = None
    if roll_no:
        student = get_student_by_roll(roll_no)
        if student is None:
            return jsonify({"error": f"Student with roll number '{roll_no}' not found."}), 404
        student_id = int(student["id"])
    else:
        try:
            student_id = int(raw_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Valid student_id or roll_no is required."}), 400

    try:
        datetime.strptime(target_date, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "Date must be in YYYY-MM-DD format."}), 400

    try:
        record = set_attendance_status(student_id, target_date, status)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "ok": True,
            "record": record,
            "summary": get_attendance_summary(),
            "attendance": get_attendance_records(),
        }
    )


@app.delete("/api/attendance/clear")
@login_required_api
def api_attendance_clear():
    """Delete all attendance records from SQLite while keeping enrolled students untouched."""
    deleted_count = clear_all_attendance()
    return jsonify(
        {
            "ok": True,
            "deleted_count": deleted_count,
            "summary": get_attendance_summary(),
            "attendance": [],
        }
    )


@app.get("/api/attendance/export")
@login_required_api
def api_attendance_export():
    """Download filtered attendance report as a CSV file."""
    date_filter = request.args.get("date", "").strip() or None
    start_date = request.args.get("start_date", "").strip() or None
    end_date = request.args.get("end_date", "").strip() or None
    search = request.args.get("q", "").strip() or None

    records = get_attendance_records(
        date_filter=date_filter,
        start_date=start_date,
        end_date=end_date,
        search=search,
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["Date", "Time", "Roll Number", "Student Name", "Section", "Department", "Confidence (%)", "Status"]
    )
    for row in records:
        conf = f"{float(row['confidence']):.1f}" if row.get("confidence") is not None else "Manual"
        writer.writerow(
            [
                _csv_safe(row.get("date")),
                _csv_safe(row.get("time")),
                _csv_safe(row.get("roll_no")),
                _csv_safe(row.get("name")),
                _csv_safe(row.get("section")),
                _csv_safe(row.get("department")),
                _csv_safe(conf),
                _csv_safe(row.get("status")),
            ]
        )

    if date_filter:
        suffix = date_filter
    elif start_date or end_date:
        suffix = f"{start_date or 'start'}_to_{end_date or 'latest'}"
    else:
        suffix = ist_today_str()

    filename = f"frs-attendance-report-{suffix}.csv"
    return Response(
        buffer.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/attendance/session/start")
@login_required_api
def api_attendance_session_start():
    """Initialize a live attendance session and Anti-Spoofing liveness challenge."""
    data = request.get_json(silent=True) or {}
    mode = str(data.get("liveness_mode", "auto")).strip().lower()
    session_info = liveness_manager.start_session(mode=mode)
    model_status = engine.status()
    return jsonify(
        {
            "ok": True,
            **session_info,
            "model_trained": model_status["trained"],
            "n_components": model_status["n_components"],
            "threshold": model_status["threshold"],
        }
    )


@app.post("/api/attendance/session/stop")
@login_required_api
def api_attendance_session_stop():
    """Tear down an active attendance liveness session."""
    data = request.get_json(silent=True) or {}
    liveness_manager.stop_session(data.get("session_token"))
    return jsonify({"ok": True})


@app.post("/api/attendance/session/next-challenge")
@login_required_api
def api_attendance_next_challenge():
    """Issue a new liveness challenge for the next student."""
    data = request.get_json(silent=True) or {}
    refreshed = liveness_manager.reset_for_next_person(data.get("session_token"))
    if refreshed is None:
        return jsonify({"error": "Session not found."}), 404
    return jsonify({"ok": True, **refreshed})


@app.post("/api/recognize")
@app.post("/api/attendance/recognize")
@login_required_api
def api_attendance_recognize():
    """Project live webcam face(s) into Face Space, run liveness check & auto-mark Present."""
    data = request.get_json(silent=True) or {}
    image = data.get("image")
    session_token = data.get("session_token")
    target_roll_no = str(data.get("target_roll_no", "")).strip().upper() or None
    instant_mark = bool(data.get("instant_mark", False))
    if not image:
        return jsonify({"error": "Missing webcam frame image."}), 400

    try:
        rec_result = engine.recognize_faces(
            image,
            box=data.get("box"),
            frame_width=data.get("frame_width"),
            frame_height=data.get("frame_height"),
        )
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Recognition error: {exc}"}), 500

    if not rec_result.get("model_trained"):
        return jsonify(rec_result), 200

    students_map = get_students_map_by_roll()
    faces = rec_result.get("faces", [])
    primary_face = faces[0] if faces else None

    # Update server-side Anti-Spoofing Liveness state for the primary detected face
    liveness_state = liveness_manager.update(
        token=session_token,
        primary_face=primary_face,
        frame_width=rec_result.get("frame_width", 0),
        frame_height=rec_result.get("frame_height", 0),
    )

    newly_marked: list[dict] = []

    for face in faces:
        roll_no = face.get("roll_no")
        student = students_map.get(roll_no.upper()) if roll_no else None
        if student is None:
            face["name"] = "Unknown"
            face["section"] = ""
            face["already_marked"] = False
            face["marked_now"] = False
            face["liveness_verified"] = False
            continue

        face["student_id"] = student["id"]
        face["roll_number"] = student["roll_no"]
        face["name"] = student["name"]
        face["section"] = student.get("section", "")
        face["department"] = student.get("department", "Mathematics")

        if target_roll_no and str(student["roll_no"]).upper() != target_roll_no:
            face["target_mismatch"] = True
            face["expected_roll_no"] = target_roll_no
            face["already_marked"] = False
            face["marked_now"] = False
            face["liveness_verified"] = False
            continue

        already = is_marked_today(student["id"])
        face["already_marked"] = already
        face["marked_now"] = False
        face["liveness_verified"] = bool(instant_mark or liveness_state["verified"])

        # Auto-mark Present when verified (instant match or liveness passed) and not already marked
        if face is primary_face and (instant_mark or liveness_state["verified"]) and not already:
            try:
                record = mark_attendance(
                    student_id=student["id"],
                    confidence=face["confidence"],
                    status="Present",
                )
                record.setdefault("roll_number", record.get("roll_no", ""))
                record["distance"] = face.get("distance")
                record["threshold"] = face.get("threshold")
                face["marked_now"] = True
                face["already_marked"] = True
                newly_marked.append(record)
            except ValueError:
                face["already_marked"] = True

    if primary_face is not None:
        rec_result["matched"] = primary_face.get("matched", False)
        rec_result["name"] = primary_face.get("name", "Unknown")
        rec_result["roll_number"] = primary_face.get("roll_number")
        rec_result["department"] = primary_face.get("department")
        rec_result["confidence"] = primary_face.get("confidence", 0.0)
        rec_result["distance"] = primary_face.get("distance")
        rec_result["d1"] = primary_face.get("d1")
        rec_result["d2"] = primary_face.get("d2")
        rec_result["runner_up"] = primary_face.get("runner_up")
        rec_result["margin_ratio"] = primary_face.get("margin_ratio")
        rec_result["cosine_sim"] = primary_face.get("cosine_sim")
        rec_result["matched_by"] = primary_face.get("matched_by")
        rec_result["reason"] = primary_face.get("reason")
        rec_result["threshold"] = primary_face.get("threshold", rec_result.get("threshold"))

    rec_result["liveness"] = liveness_state
    rec_result["newly_marked"] = newly_marked
    if newly_marked:
        rec_result["summary"] = get_attendance_summary()
        rec_result["attendance"] = get_attendance_records()
    return jsonify(rec_result)


@app.post("/api/attendance/mark")
@login_required_api
def api_attendance_mark():
    """Mark attendance for a student today (IST). Returns explicit marked/alreadyMarked flags."""
    data = request.get_json(silent=True) or {}
    raw_id = data.get("student_id")
    roll_no = str(data.get("roll_no") or data.get("roll_number") or "").strip().upper()

    student_id = None
    student = None
    if roll_no:
        student = get_student_by_roll(roll_no)
        if student is None:
            return jsonify({"ok": False, "error": f"Student with roll number '{roll_no}' not found."}), 404
        student_id = int(student["id"])
    else:
        if raw_id is None:
            return jsonify({"ok": False, "error": "student_id or roll_no is required."}), 400
        try:
            student_id = int(raw_id)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "student_id must be a valid integer."}), 400

    confidence = data.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = None

    status = str(data.get("status", "Present")).strip() or "Present"
    try:
        record = mark_attendance(student_id, confidence=confidence, status=status)
        record.setdefault("roll_number", record.get("roll_no", ""))
        return jsonify(
            {
                "ok": True,
                "marked": True,
                "alreadyMarked": False,
                "record": record,
                "summary": get_attendance_summary(),
                "attendance": get_attendance_records(),
            }
        ), 201
    except ValueError as exc:
        msg = str(exc)
        if "already marked" in msg.lower():
            existing_rows = get_today_attendance()
            target_roll = str((student or {}).get("roll_no") or roll_no or "").strip().upper()
            existing_record = next(
                (r for r in existing_rows if str(r.get("roll_no") or "").strip().upper() == target_roll),
                None,
            )
            if existing_record is not None:
                existing_record.setdefault("roll_number", existing_record.get("roll_no", ""))
            return jsonify(
                {
                    "ok": True,
                    "marked": False,
                    "alreadyMarked": True,
                    "record": existing_record,
                    "summary": get_attendance_summary(),
                    "attendance": get_attendance_records(),
                }
            ), 200
        return jsonify({"ok": False, "error": msg}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Database error marking attendance: {exc}"}), 500


@app.get("/api/math/status")
@login_required_api
def api_math_status():
    """Return Eigenface PCA model configuration and math library versions."""
    return jsonify(
        {
            "database": get_system_stats(),
            "model": engine.status(),
        }
    )


@app.get("/api/math/student-matrix/<roll_no>")
@login_required_api
def api_math_student_matrix(roll_no: str):
    """Return a student's 100x100 pixel matrix, 10x10 sample grid, and matrix stats."""
    try:
        safe_roll = sanitize_roll_no(roll_no)
        student = get_student_by_roll(safe_roll)
        data = engine.get_student_matrix_data(safe_roll)
        data["student"] = student
        return jsonify(data)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except Exception as exc:
        return jsonify({"error": f"Could not load matrix: {exc}"}), 500


@app.get("/api/math/eigenfaces")
@app.get("/api/math-lab/pca")
@login_required_api
def api_math_eigenfaces():
    """Return the class Mean Face, top 6 Eigenfaces, and Eigenvalues chart data."""
    try:
        viz = engine.get_eigenfaces_visualization(top_n=6)
        return jsonify(viz)
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except Exception as exc:
        return jsonify({"error": f"Could not render eigenfaces: {exc}"}), 500


@app.route("/api/math-lab/inspector-basis", methods=["GET", "POST"])
@login_required_api
def api_math_lab_inspector_basis():
    """Return compact pure-NumPy 64x64 PCA basis & Turk-Pentland data for Matrix Inspector & Morph."""
    try:
        students_map = dict(get_students_map_by_roll())
        inline_samples: dict[str, list[str]] | None = None
        expected_count = len(students_map)

        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            raw_dataset = body.get("dataset")
            if isinstance(raw_dataset, dict):
                inline_samples = {}
                for raw_roll, imgs in raw_dataset.items():
                    roll = str(raw_roll or "").strip().upper()
                    if roll and isinstance(imgs, list) and imgs:
                        inline_samples[roll] = [str(x) for x in imgs if isinstance(x, str) and x.strip()]

            raw_students = body.get("students")
            if isinstance(raw_students, list):
                expected_count = max(expected_count, len(raw_students))
                for s in raw_students:
                    if not isinstance(s, dict):
                        continue
                    roll = str(s.get("roll_no") or s.get("roll_number") or "").strip().upper()
                    if not roll:
                        continue
                    if roll not in students_map:
                        students_map[roll] = {
                            "roll_no": roll,
                            "name": str(s.get("name") or roll).strip() or roll,
                            "department": str(s.get("department") or "Mathematics").strip() or "Mathematics",
                        }
                    # Support any common sample field name stored by client/Firestore
                    for key in ("samples", "face_samples", "images", "thumbnails"):
                        val = s.get(key)
                        if isinstance(val, list) and val:
                            if inline_samples is None:
                                inline_samples = {}
                            if roll not in inline_samples or not inline_samples[roll]:
                                inline_samples[roll] = [str(x) for x in val if isinstance(x, str) and x.strip()]
                    for single_key in ("thumbnail", "dataUrl"):
                        sval = s.get(single_key)
                        if isinstance(sval, str) and sval.strip():
                            if inline_samples is None:
                                inline_samples = {}
                            if roll not in inline_samples or not inline_samples[roll]:
                                inline_samples[roll] = [sval.strip()]

        payload = engine.get_inspector_basis(
            students_meta=students_map,
            inline_samples=inline_samples,
            expected_student_count=expected_count,
        )
        return jsonify(payload), 200
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except Exception as exc:
        return jsonify({"error": f"Could not compute inspector basis: {exc}"}), 500


@app.route("/api/math-lab/reconstruct", methods=["GET", "POST"])
@login_required_api
def api_math_reconstruct():
    """Reconstruct a student's face using the top-k eigenfaces and return error + variance."""
    payload = request.get_json(silent=True) or {} if request.method == "POST" else {}
    roll_number = (
        payload.get("roll_number")
        or payload.get("roll_no")
        or request.args.get("roll_number")
        or request.args.get("roll_no")
        or ""
    ).strip()

    raw_k = payload.get("k") if "k" in payload else request.args.get("k", "1")
    try:
        k_val = int(raw_k)
    except (TypeError, ValueError):
        return jsonify({"error": "Parameter 'k' must be an integer."}), 400

    if not roll_number:
        return jsonify({"error": "Parameter 'roll_number' is required."}), 400

    try:
        safe_roll = sanitize_roll_no(roll_number)
        result = engine.reconstruct_face(safe_roll, k=k_val)
        if result.get("trained"):
            result["student"] = get_student_by_roll(safe_roll)
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except ImportError as exc:
        return jsonify({"error": f"Pillow/NumPy not installed: {exc}"}), 503
    except Exception as exc:
        return jsonify({"error": f"Could not reconstruct face: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    print(f"\n  {APP_TITLE}")
    print(f"  Running on http://127.0.0.1:{port}")
    print("  Teacher Login: http://127.0.0.1:{}/login (default: admin / frs2026)\n".format(port))
    app.run(host="127.0.0.1", port=port, debug=debug)
