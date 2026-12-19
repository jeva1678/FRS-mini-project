"""Flask backend for FRS (Face Recognition System) - College Mathematics Mini-Project."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

import database as db
from face_engine import DATASET_DIR, DEFAULT_THRESHOLD, FaceEngine

BASE_DIR = Path(__file__).resolve().parent
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.environ.get("SECRET_KEY", "frs-aiml-project-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SECURE"] = bool(os.environ.get("VERCEL") or os.environ.get("RENDER"))

try:
    db.init_db()
except Exception as _db_init_err:
    print(f"[FRS] Database init warning: {_db_init_err}")

engine = FaceEngine(dataset_dir=DATASET_DIR)


def load_model_from_db() -> bool:
    """Reload the latest trained PCA model from PostgreSQL/SQLite when needed."""
    try:
        return engine.load_model_from_db()
    except Exception as exc:
        print(f"[FRS] load_model_from_db warning: {exc}")
        return False


# ---------------------------------------------------------------------------
# Authentication Helpers
# ---------------------------------------------------------------------------


def _is_logged_in() -> bool:
    """Verify login state directly from the signed Flask session cookie."""
    return bool(session.get("teacher_id") or session.get("username"))


def _current_teacher():
    """Return teacher info from the signed session cookie without invalidating on cold starts."""
    if not _is_logged_in():
        return None
    username = session.get("username") or session.get("teacher_username") or "teacher"
    full_name = session.get("teacher_name") or username
    return {
        "id": session.get("teacher_id"),
        "username": username,
        "full_name": full_name,
        "department": session.get("teacher_department", ""),
    }


def _set_teacher_session(teacher: dict) -> None:
    session.clear()
    session["teacher_id"] = teacher["id"]
    session["username"] = teacher["username"]
    session["teacher_username"] = teacher["username"]
    session["teacher_name"] = teacher["full_name"]
    session["teacher_department"] = teacher.get("department", "")


def _is_api_request() -> bool:
    return request.path.startswith("/api/") or request.path.startswith("/dataset/")


def login_required(view_func):
    """Protect routes using the signed session cookie (safe across serverless instances)."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not (session.get("teacher_id") or session.get("username")):
            if _is_api_request():
                return jsonify({"error": "Authentication required. Please log in."}), 401
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------------


def _sync_student_count(student_id: int, roll_no: str) -> int:
    count = db.count_face_samples(roll_no)
    db.update_student_image_count(student_id, count)
    return count


def _student_lookup_by_roll() -> dict:
    return {s["roll_no"]: s for s in db.list_students()}


def _build_student_payload(student: dict) -> dict:
    safe_roll = engine.sanitize_roll_no(student["roll_no"])
    names = db.list_face_sample_names(student["roll_no"])
    if not names:
        names = [p.name for p in engine.list_student_images(student["roll_no"])]
    payload = dict(student)
    payload["image_count"] = len(names)
    payload["thumbnail_url"] = f"/dataset/{safe_roll}/{names[0]}" if names else None
    payload["images"] = [f"/dataset/{safe_roll}/{n}" for n in names]
    return payload


# ---------------------------------------------------------------------------
# Public Authentication Routes
# ---------------------------------------------------------------------------


@app.route("/login", methods=["GET", "POST"])
def login():
    if _current_teacher() is not None and request.method == "GET":
        return redirect(url_for("index"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if not username or not password:
            return render_template(
                "login.html",
                active_mode="login",
                error="Please enter both username and password.",
                login_username=username,
                default_username=db.DEFAULT_TEACHER_USERNAME,
                default_password=db.DEFAULT_TEACHER_PASSWORD,
            ), 400

        if not db.is_db_configured():
            return render_template(
                "login.html",
                active_mode="login",
                error=db.get_db_error() or "Firebase Firestore is not configured. Set FIREBASE_SERVICE_ACCOUNT_JSON.",
                login_username=username,
                default_username=db.DEFAULT_TEACHER_USERNAME,
                default_password=db.DEFAULT_TEACHER_PASSWORD,
            ), 503

        teacher = db.verify_teacher_credentials(username, password)
        if not teacher:
            return render_template(
                "login.html",
                active_mode="login",
                error="Invalid username or password.",
                login_username=username,
                default_username=db.DEFAULT_TEACHER_USERNAME,
                default_password=db.DEFAULT_TEACHER_PASSWORD,
            ), 401

        _set_teacher_session(teacher)
        return redirect(url_for("index"))

    return render_template(
        "login.html",
        active_mode="login",
        default_username=db.DEFAULT_TEACHER_USERNAME,
        default_password=db.DEFAULT_TEACHER_PASSWORD,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if _current_teacher() is not None and request.method == "GET":
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        username = (request.form.get("username") or "").strip().lower()
        department = (request.form.get("department") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        form_ctx = {
            "active_mode": "register",
            "reg_full_name": full_name,
            "reg_username": username,
            "reg_department": department,
            "default_username": db.DEFAULT_TEACHER_USERNAME,
            "default_password": db.DEFAULT_TEACHER_PASSWORD,
        }

        if not full_name or not username or not password:
            return render_template("login.html", error="Full name, username, and password are required.", **form_ctx), 400

        if not USERNAME_RE.match(username):
            return render_template(
                "login.html",
                error="Username must be 3–32 characters using letters, numbers, dots, dashes, or underscores.",
                **form_ctx,
            ), 400

        if len(password) < 6:
            return render_template("login.html", error="Password must be at least 6 characters long.", **form_ctx), 400

        if password != confirm_password:
            return render_template("login.html", error="Passwords do not match.", **form_ctx), 400

        try:
            teacher = db.create_teacher(username, full_name, password, department)
        except Exception as exc:
            if db._is_integrity_error(exc):
                return render_template(
                    "login.html",
                    error=f"Username '{username}' is already taken. Please choose another.",
                    **form_ctx,
                ), 409
            return render_template("login.html", error=f"Registration error: {exc}", **form_ctx), 500

        _set_teacher_session(teacher)
        return redirect(url_for("index"))

    return render_template(
        "login.html",
        active_mode="register",
        default_username=db.DEFAULT_TEACHER_USERNAME,
        default_password=db.DEFAULT_TEACHER_PASSWORD,
    )


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Protected Pages & Safe Dataset Image Serving
# ---------------------------------------------------------------------------


@app.route("/")
@login_required
def index():
    teacher = _current_teacher()
    trained = load_model_from_db()
    return render_template(
        "index.html",
        teacher=teacher,
        db_configured=db.is_db_configured(),
        db_backend=db.get_backend_name(),
        db_error=db.get_db_error(),
        model_trained=trained,
    )


@app.route("/dataset/<roll_no>/<filename>")
@login_required
def serve_dataset_image(roll_no: str, filename: str):
    """Serve cropped face images from PostgreSQL/SQLite `face_samples` (with disk fallback)."""
    try:
        safe_roll = engine.sanitize_roll_no(roll_no)
    except ValueError:
        return jsonify({"error": "Invalid roll number."}), 400
    raw = db.get_face_sample_bytes(safe_roll, filename)
    if raw:
        return Response(raw, mimetype="image/png", headers={"Cache-Control": "private, max-age=300"})
    folder = (DATASET_DIR / safe_roll).resolve()
    target = (folder / filename).resolve()
    if not str(target).startswith(str(folder)) or not target.is_file():
        return jsonify({"error": "Image not found."}), 404
    return send_from_directory(str(folder), target.name)


# ---------------------------------------------------------------------------
# Protected Dashboard & Status API
# ---------------------------------------------------------------------------


@app.route("/api/model-status", methods=["GET"])
@login_required
def api_model_status():
    trained = load_model_from_db()
    meta = db.get_model_state()
    return jsonify({
        "trained": bool(trained),
        "db_configured": db.is_db_configured(),
        "db_backend": db.get_backend_name(),
        "db_error": db.get_db_error(),
        "model": meta,
    })


@app.route("/api/dashboard", methods=["GET"])
@login_required
def api_dashboard():
    trained = load_model_from_db()
    stats = db.get_dashboard_stats()
    stats["trained"] = bool(trained)
    stats["model_loaded"] = bool(trained)
    stats["active_threshold"] = round(engine.threshold, 2)
    stats["recent_attendance"] = db.list_attendance(limit=10)
    stats["teacher"] = _current_teacher()
    stats["top_eigenvalues"] = engine.get_top_eigenvalues(limit=8) if trained else []
    return jsonify(stats)


# ---------------------------------------------------------------------------
# Protected Student Management API
# ---------------------------------------------------------------------------


@app.route("/api/students", methods=["GET"])
@login_required
def api_list_students():
    students = [_build_student_payload(s) for s in db.list_students()]
    return jsonify({"students": students})


@app.route("/api/students", methods=["POST"])
@login_required
def api_create_student():
    data = request.get_json(silent=True) or {}
    roll_no = str(data.get("roll_no", "")).strip()
    name = str(data.get("name", "")).strip()
    section_class = str(data.get("section_class") or data.get("section") or "").strip()
    department = str(data.get("department", "")).strip()
    year = str(data.get("year", "")).strip()

    if not roll_no or not name or not section_class:
        return jsonify({"error": "Student name, roll number, and section/class are required."}), 400

    try:
        safe_roll = engine.sanitize_roll_no(roll_no)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        student = db.add_student(safe_roll, name, section_class, department, year)
    except Exception as exc:
        if db._is_integrity_error(exc):
            return jsonify({"error": f"Student with roll number '{safe_roll}' already exists."}), 409
        return jsonify({"error": f"Database error: {exc}"}), 500

    return jsonify({"student": _build_student_payload(student)}), 201


@app.route("/api/students/<student_id>", methods=["DELETE"])
@login_required
def api_delete_student(student_id: str):
    student = db.delete_student(student_id)
    if not student:
        return jsonify({"error": "Student not found."}), 404

    folder = engine.student_folder(student["roll_no"])
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)

    return jsonify({
        "deleted": student,
        "message": "Student deleted. Retrain the PCA model to update recognition.",
    })


@app.route("/api/students/<student_id>/images", methods=["POST"])
@login_required
def api_upload_student_images(student_id: str):
    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found."}), 404

    saved = []
    errors = []

    if request.content_type and "application/json" in request.content_type:
        data = request.get_json(silent=True) or {}
        images_b64 = data.get("images", [])
        allow_fallback = bool(data.get("allow_fallback", False))
        if not isinstance(images_b64, list) or not images_b64:
            return jsonify({"error": "No images provided."}), 400
        for idx, img_data in enumerate(images_b64, start=1):
            try:
                bgr = engine.decode_base64_image(str(img_data))
                res = engine.extract_face_sample_bytes(bgr, allow_full_image_fallback=allow_fallback)
                if res["saved"]:
                    rec = db.save_face_sample(student_id, student["roll_no"], res["image_bytes"])
                    saved.append({
                        "saved": True,
                        "filename": rec["filename"],
                        "used_fallback": res["used_fallback"],
                        "matrix_shape": res["matrix_shape"],
                        "preview": res["preview"],
                    })
                else:
                    errors.append(f"Frame {idx}: {res['reason']}")
            except Exception as exc:
                errors.append(f"Frame {idx}: {exc}")
    else:
        files = request.files.getlist("files")
        allow_fallback = request.form.get("allow_fallback", "false").lower() in ("1", "true", "yes")
        if not files:
            return jsonify({"error": "No image files uploaded."}), 400
        for file_storage in files:
            fname = file_storage.filename or "upload"
            try:
                raw = file_storage.read()
                bgr = engine.decode_image_bytes(raw)
                res = engine.extract_face_sample_bytes(bgr, allow_full_image_fallback=allow_fallback)
                if res["saved"]:
                    rec = db.save_face_sample(student_id, student["roll_no"], res["image_bytes"])
                    saved.append({
                        "source": fname,
                        "saved": True,
                        "filename": rec["filename"],
                        "used_fallback": res["used_fallback"],
                        "matrix_shape": res["matrix_shape"],
                        "preview": res["preview"],
                    })
                else:
                    errors.append(f"{fname}: {res['reason']}")
            except Exception as exc:
                errors.append(f"{fname}: {exc}")

    total_count = _sync_student_count(student_id, student["roll_no"])
    return jsonify({
        "saved_count": len(saved),
        "saved": saved,
        "errors": errors,
        "image_count": total_count,
        "student": _build_student_payload(db.get_student_by_id(student_id)),
    })


# ---------------------------------------------------------------------------
# Protected PCA Model Training & Configuration API
# ---------------------------------------------------------------------------


@app.route("/api/model/train", methods=["POST"])
@login_required
def api_train_model():
    data = request.get_json(silent=True) or {}
    n_components = data.get("n_components")
    threshold = data.get("threshold", engine.threshold or DEFAULT_THRESHOLD)

    try:
        k_val = int(n_components) if n_components not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        return jsonify({"error": "n_components must be an integer."}), 400

    try:
        thresh_val = float(threshold)
    except (TypeError, ValueError):
        return jsonify({"error": "threshold must be a number."}), 400

    try:
        summary = engine.train(n_components=k_val, threshold=thresh_val)
    except ValueError as exc:
        return jsonify({"error": str(exc), "trained": False}), 400
    except Exception as exc:
        return jsonify({"error": f"Training failed: {exc}", "trained": False}), 500

    summary["trained"] = True
    summary["db_configured"] = db.is_db_configured()
    summary["db_backend"] = db.get_backend_name()
    return jsonify(summary)


@app.route("/api/model/threshold", methods=["POST"])
@login_required
def api_update_threshold():
    data = request.get_json(silent=True) or {}
    try:
        val = float(data.get("threshold"))
    except (TypeError, ValueError):
        return jsonify({"error": "threshold must be a valid number."}), 400

    load_model_from_db()
    updated = engine.set_threshold(val)
    state = db.get_model_state()
    if state:
        db.save_model_state(
            num_samples=state["num_samples"],
            num_students=state["num_students"],
            n_components=state["n_components"],
            variance_retained=state["variance_retained"],
            threshold=updated,
        )
    return jsonify({"threshold": round(updated, 2)})


# ---------------------------------------------------------------------------
# Protected Face Recognition & Attendance API
# ---------------------------------------------------------------------------


@app.route("/api/recognize", methods=["POST"])
@login_required
def api_recognize():
    if not load_model_from_db():
        return jsonify({"error": "Model is not trained yet. Train the PCA model in the Enroll Student tab first."}), 400

    metric = "cosine"
    auto_mark = False
    method = "upload"
    bgr = None

    if request.content_type and "application/json" in request.content_type:
        data = request.get_json(silent=True) or {}
        img_data = data.get("image")
        if not img_data:
            return jsonify({"error": "No image provided."}), 400
        metric = str(data.get("metric", "cosine"))
        auto_mark = bool(data.get("auto_mark", False))
        method = str(data.get("method", "webcam"))
        try:
            bgr = engine.decode_base64_image(str(img_data))
        except Exception as exc:
            return jsonify({"error": f"Invalid image data: {exc}"}), 400
    else:
        file_storage = request.files.get("file")
        if not file_storage:
            return jsonify({"error": "No image file uploaded."}), 400
        metric = str(request.form.get("metric", "cosine"))
        auto_mark = request.form.get("auto_mark", "false").lower() in ("1", "true", "yes")
        method = "upload"
        try:
            bgr = engine.decode_image_bytes(file_storage.read())
        except Exception as exc:
            return jsonify({"error": f"Invalid image file: {exc}"}), 400

    lookup = _student_lookup_by_roll()
    output = engine.recognize_image(
        bgr,
        metric=metric,
        student_lookup=lookup,
    )

    marked_events = []
    seen_students_in_frame = set()
    if auto_mark:
        for res in output["results"]:
            if res["matched"] and res["student"]:
                sid = res["student"]["id"]
                if sid in seen_students_in_frame:
                    continue
                seen_students_in_frame.add(sid)
                att = db.mark_attendance(
                    student_id=sid,
                    confidence=res["confidence"],
                    distance=res["distance"],
                    method=method,
                )
                res["attendance"] = {
                    "marked": not att["already_marked"],
                    "already_marked": att["already_marked"],
                    "time": att["record"]["time"],
                    "date": att["record"]["date"],
                }
                marked_events.append({
                    "roll_no": res["student"]["roll_no"],
                    "name": res["student"]["name"],
                    **res["attendance"],
                })

    output["attendance_events"] = marked_events
    return jsonify(output)


@app.route("/api/attendance", methods=["GET"])
@login_required
def api_list_attendance():
    date_filter = request.args.get("date", "").strip() or None
    roll_filter = request.args.get("roll", "").strip() or None
    records = db.get_attendance_sheet(date_filter=date_filter, roll_filter=roll_filter)
    summary = db.get_student_attendance_summary(roll_filter=roll_filter)
    return jsonify({
        "records": records,
        "summary": summary["students"],
        "total_days": summary["total_days"],
        "date": date_filter,
        "roll": roll_filter,
    })


@app.route("/api/attendance", methods=["POST"])
@login_required
def api_manual_attendance():
    data = request.get_json(silent=True) or {}
    student_id = str(data.get("student_id", "")).strip()
    if not student_id:
        return jsonify({"error": "student_id is required."}), 400
    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"error": "Student not found."}), 404

    date_str = str(data.get("date", "")).strip() or None
    res = db.mark_attendance(
        student_id=student["id"],
        confidence=float(data.get("confidence", 100.0)),
        distance=float(data.get("distance", 0.0)),
        method=str(data.get("method", "manual")),
        date_str=date_str,
    )
    return jsonify(res), (200 if res["already_marked"] else 201)


@app.route("/api/attendance/<record_id>", methods=["DELETE"])
@login_required
def api_delete_attendance(record_id: str):
    if not db.delete_attendance(record_id):
        return jsonify({"error": "Attendance record not found."}), 404
    return jsonify({"deleted": True})


@app.route("/api/attendance/export", methods=["GET"])
@login_required
def api_export_attendance():
    date_filter = request.args.get("date", "").strip() or None
    roll_filter = request.args.get("roll", "").strip() or None
    records = db.get_attendance_sheet(date_filter=date_filter, roll_filter=roll_filter)
    summary = db.get_student_attendance_summary(roll_filter=roll_filter)
    pct_map = {s["roll_no"]: s["percentage"] for s in summary["students"]}

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Date",
        "Roll Number",
        "Student Name",
        "Section/Class",
        "Time Marked",
        "Status",
        "Overall Attendance (%)",
        "Confidence (%)",
        "Method",
    ])
    for r in records:
        writer.writerow([
            r["date"],
            r["roll_no"],
            r["name"],
            r.get("section_class", ""),
            r["time"],
            r["status"],
            pct_map.get(r["roll_no"], 0.0),
            r["confidence"] if r["status"] == "Present" else "",
            r["method"],
        ])

    stamp = date_filter or datetime.now().strftime("%Y-%m-%d")
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="frs_attendance_{stamp}.csv"'},
    )


# ---------------------------------------------------------------------------
# Protected Math Lab (Eigenfaces / PCA Inspection) API
# ---------------------------------------------------------------------------


@app.route("/api/math/summary", methods=["GET"])
@login_required
def api_math_summary():
    if not load_model_from_db():
        return jsonify({"error": "Model is not trained yet. Train the PCA model first."}), 400
    lookup = _student_lookup_by_roll()
    summary = engine.get_math_summary(max_eigenfaces=12)
    for pt in summary["projection_points"]:
        info = lookup.get(pt["roll_no"])
        pt["name"] = info["name"] if info else pt["roll_no"]
    summary["class_names"] = {
        roll: (lookup[roll]["name"] if roll in lookup else roll)
        for roll in summary["classes"]
    }
    return jsonify(summary)


@app.route("/api/math/reconstruct", methods=["POST"])
@login_required
def api_math_reconstruct():
    if not load_model_from_db():
        return jsonify({"error": "Model is not trained yet."}), 400
    data = request.get_json(silent=True) or {}
    sample_file = str(data.get("sample_file", "")).strip()
    if not sample_file:
        return jsonify({"error": "sample_file is required."}), 400
    try:
        k = int(data.get("k", 5))
        result = engine.reconstruct_sample(sample_file, k)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
