"""Authentication & route-protection helpers for FRS."""

from __future__ import annotations

import re
import secrets
from functools import wraps
from pathlib import Path
from typing import Callable

from flask import jsonify, redirect, request, session, url_for

from backend.database import MODELS_DIR, get_teacher_by_id

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 6
SECRET_KEY_PATH = MODELS_DIR / ".secret_key"


def load_or_create_secret_key() -> str:
    """Return a persistent strong secret key stored in models/.secret_key."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_PATH.exists():
        key = SECRET_KEY_PATH.read_text(encoding="utf-8").strip()
        if len(key) >= 32:
            return key
    key = secrets.token_hex(32)
    SECRET_KEY_PATH.write_text(key, encoding="utf-8")
    return key


def is_safe_next_url(target: str | None) -> bool:
    """Ensure redirect targets stay within this application (prevent open redirects)."""
    if not target:
        return False
    return target.startswith("/") and not target.startswith("//") and "\\" not in target


def get_current_teacher() -> dict | None:
    """Return the logged-in teacher dict from the signed session cookie, or None."""
    teacher_username = session.get("teacher")
    if teacher_username:
        profile = session.get("teacher_profile")
        if isinstance(profile, dict) and profile.get("username") == teacher_username:
            return profile
        teacher_id = session.get("teacher_id")
        if teacher_id is not None:
            teacher = get_teacher_by_id(int(teacher_id))
            if teacher is not None:
                return teacher
        return {
            "id": session.get("teacher_id", 1),
            "username": teacher_username,
            "full_name": teacher_username,
            "department": "Mathematics",
        }

    teacher_id = session.get("teacher_id")
    if not teacher_id:
        return None
    teacher = get_teacher_by_id(int(teacher_id))
    if teacher is None:
        session.clear()
        return None
    return teacher


def validate_registration(username: str, full_name: str, password: str) -> str | None:
    """Return an error message if registration inputs are invalid, else None."""
    if not full_name or len(full_name.strip()) < 2:
        return "Full name must be at least 2 characters."
    if not USERNAME_PATTERN.match(username.strip()):
        return "Username must be 3–32 characters using letters, numbers, '.', '_', or '-'."
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    return None


def login_required_page(view: Callable) -> Callable:
    """Redirect unauthenticated HTML page requests to /login."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if get_current_teacher() is None:
            next_path = request.path
            return redirect(url_for("login_page", next=next_path))
        return view(*args, **kwargs)

    return wrapped


def login_required_api(view: Callable) -> Callable:
    """Return 401 JSON for unauthenticated API requests."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if get_current_teacher() is None:
            return jsonify({"error": "Authentication required. Please log in as a teacher."}), 401
        return view(*args, **kwargs)

    return wrapped
