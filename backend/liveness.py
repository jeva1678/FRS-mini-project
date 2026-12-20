"""Server-side Anti-Spoofing Liveness Check tracker for FRS attendance sessions.

Supports two lightweight, zero-extra-dependency liveness challenges:
1. Blink Detection (OpenCV Eye Haar Cascade):
       Tracks open -> closed (0 eyes) -> reopened eye-count transitions while
       the face centroid stays relatively steady (defeats stationary photos).
2. Head-Turn Prompt:
       Captures the student's neutral horizontal face centroid and verifies a
       deliberate left/right displacement past a threshold delta.
"""

from __future__ import annotations

import random
import secrets
import threading
import time
from typing import Any

CHALLENGE_PROMPTS = {
    "blink": "Blink naturally once to verify liveness",
    "turn_left": "Slowly turn your head slightly LEFT",
    "turn_right": "Slowly turn your head slightly RIGHT",
}


class LivenessManager:
    """Thread-safe in-memory liveness challenge state keyed by session token."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._ttl_seconds = ttl_seconds

    def _pick_challenge(self, mode: str) -> str:
        mode = (mode or "auto").lower()
        if mode == "blink":
            return "blink"
        if mode == "turn":
            return random.choice(["turn_left", "turn_right"])
        return random.choice(["blink", "turn_left", "turn_right"])

    def _fresh_state(self, mode: str) -> dict[str, Any]:
        challenge = self._pick_challenge(mode)
        return {
            "mode": mode,
            "challenge": challenge,
            "prompt": CHALLENGE_PROMPTS[challenge],
            "verified": False,
            "stage": "waiting",
            "eyes_seen_open": False,
            "eyes_seen_closed": False,
            "closed_frames": 0,
            "baseline_cx": None,
            "baseline_cy": None,
            "turn_progress": 0.0,
            "no_face_frames": 0,
            "last_roll": None,
            "updated_at": time.time(),
        }

    def _cleanup_expired(self) -> None:
        now = time.time()
        expired = [
            token
            for token, state in self._sessions.items()
            if now - state.get("updated_at", 0) > self._ttl_seconds
        ]
        for token in expired:
            self._sessions.pop(token, None)

    def start_session(self, mode: str = "auto") -> dict[str, Any]:
        """Create a fresh liveness session token and initial challenge."""
        token = secrets.token_urlsafe(24)
        normalized_mode = mode if mode in ("auto", "blink", "turn") else "auto"
        with self._lock:
            self._cleanup_expired()
            state = self._fresh_state(normalized_mode)
            self._sessions[token] = state
            return {
                "session_token": token,
                "mode": normalized_mode,
                "challenge": state["challenge"],
                "prompt": state["prompt"],
                "verified": False,
                "stage": state["stage"],
                "progress": 0,
            }

    def stop_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def reset_for_next_person(self, token: str | None) -> dict[str, Any] | None:
        """Issue a fresh challenge after a student is marked or steps out of frame."""
        if not token:
            return None
        with self._lock:
            existing = self._sessions.get(token)
            if not existing:
                return None
            new_state = self._fresh_state(existing["mode"])
            self._sessions[token] = new_state
            return self._serialize(new_state)

    def _serialize(self, state: dict[str, Any]) -> dict[str, Any]:
        challenge = state["challenge"]
        if state["verified"]:
            progress = 100
        elif challenge == "blink":
            if state["eyes_seen_closed"]:
                progress = 68
            elif state["eyes_seen_open"]:
                progress = 34
            else:
                progress = 10
        else:
            progress = int(min(95, max(0, state["turn_progress"] * 100)))

        return {
            "mode": state["mode"],
            "challenge": challenge,
            "prompt": state["prompt"],
            "verified": bool(state["verified"]),
            "stage": state["stage"],
            "progress": progress,
        }

    def update(
        self,
        token: str | None,
        primary_face: dict[str, Any] | None,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, Any]:
        """Advance liveness state using the latest frame's primary detected face."""
        if not token:
            return {
                "mode": "none",
                "challenge": "blink",
                "prompt": "Start an attendance session to activate liveness check",
                "verified": False,
                "stage": "inactive",
                "progress": 0,
            }

        with self._lock:
            state = self._sessions.get(token)
            if state is None:
                state = self._fresh_state("auto")
                self._sessions[token] = state

            state["updated_at"] = time.time()

            # Reset automatically if face leaves frame for 3+ consecutive frames
            if primary_face is None or frame_width <= 0 or frame_height <= 0:
                state["no_face_frames"] += 1
                if state["no_face_frames"] >= 3:
                    state = self._fresh_state(state["mode"])
                    self._sessions[token] = state
                return self._serialize(state)

            state["no_face_frames"] = 0
            box = primary_face["box"]
            cx = (box["x"] + box["w"] / 2.0) / float(frame_width)
            cy = (box["y"] + box["h"] / 2.0) / float(frame_height)
            eyes_count = int(primary_face.get("eyes_detected", 0))
            roll_no = primary_face.get("roll_no")

            # If a different recognized student steps in, reset challenge for them
            if roll_no and state["last_roll"] and roll_no != state["last_roll"]:
                state = self._fresh_state(state["mode"])
                state["last_roll"] = roll_no
                self._sessions[token] = state
            elif roll_no:
                state["last_roll"] = roll_no

            if state["verified"]:
                return self._serialize(state)

            # Initialize baseline center for stability & head-turn detection
            if state["baseline_cx"] is None:
                state["baseline_cx"] = cx
                state["baseline_cy"] = cy

            challenge = state["challenge"]
            dx = cx - state["baseline_cx"]
            dy = cy - state["baseline_cy"]

            if challenge == "blink":
                # Keep baseline gentle-drifting only when not blinked yet so face must remain steady
                shift = (dx * dx + dy * dy) ** 0.5
                if shift > 0.14:
                    # Someone waved a photo around aggressively — reset blink progress
                    state["eyes_seen_open"] = False
                    state["eyes_seen_closed"] = False
                    state["closed_frames"] = 0
                    state["baseline_cx"] = cx
                    state["baseline_cy"] = cy
                    state["stage"] = "hold_steady"
                elif not state["eyes_seen_open"]:
                    if eyes_count >= 1:
                        state["eyes_seen_open"] = True
                        state["stage"] = "eyes_open"
                    else:
                        state["stage"] = "align_eyes"
                elif not state["eyes_seen_closed"]:
                    if eyes_count == 0:
                        state["eyes_seen_closed"] = True
                        state["closed_frames"] = 1
                        state["stage"] = "eyes_closed"
                    else:
                        state["stage"] = "awaiting_blink"
                else:
                    if eyes_count >= 1:
                        state["verified"] = True
                        state["stage"] = "verified"
                    else:
                        state["closed_frames"] += 1
                        state["stage"] = "eyes_closed"

            elif challenge in ("turn_left", "turn_right"):
                # Raw webcam frames are un-mirrored: turning head LEFT physically moves
                # the face box RIGHT (+dx) in raw pixels, which is LEFT on a mirrored view.
                target_threshold = 0.055
                signed_progress = (dx / target_threshold) if challenge == "turn_left" else (-dx / target_threshold)
                state["turn_progress"] = max(state["turn_progress"], max(0.0, signed_progress))

                if signed_progress >= 1.0:
                    state["verified"] = True
                    state["stage"] = "verified"
                elif signed_progress >= 0.35:
                    state["stage"] = "turning"
                else:
                    state["stage"] = "awaiting_turn"

            return self._serialize(state)
