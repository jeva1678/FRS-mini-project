"""Eigenface (PCA) facial recognition engine.

Mathematical Preprocessing & Linear Transformations
---------------------------------------------------
Each captured webcam frame undergoes the following deterministic pipeline:

1. Haar Cascade Detection:
       Locate frontal face bounding box(es) (x, y, w, h).
2. Geometric Alignment (2D Affine Rotation):
       Detect eyes inside the upper face ROI. Compute tilt angle
       theta = atan2(dy, dx) (clamped to +/- 25 deg) and apply the affine
       rotation matrix R(theta) to level the eyes horizontally.
3. Grayscale Projection:
       Convert BGR image tensor I in R^{H x W x 3} -> grayscale matrix G in R^{H x W}.
4. Standardized Resizing:
       Map G -> standardized matrix M in R^{100 x 100}.
5. Brightness Normalization (Affine Intensity Scaling):
       Apply CLAHE for illumination invariance, then linearly scale intensities
       M_hat = 255 * (M - min(M)) / (max(M) - min(M)).
6. Vectorization (Flattening):
       Reshape M_hat in R^{100 x 100} -> column vector x in R^{10000}.

Eigenfaces via Explicit Covariance Matrix (Turk & Pentland PCA)
---------------------------------------------------------------
Given N flattened face vectors stacked into matrix X in R^{N x 10000}:
    1. Mean face:         mu = (1 / N) * sum_{i=1..N} x_i
    2. Centered matrix:   A  = X - mu                  (shape N x 10000)
    3. Dual covariance:   L  = (1 / N) * (A @ A^T)     (shape N x N)
    4. Eigendecomposition: L v_i = lambda_i v_i        (np.linalg.eigh)
    5. Eigenfaces of C = (1/N) A^T A:
                          u_i = (A^T @ v_i) / ||A^T @ v_i||_2
    6. Face Space matrix: U_k = [u_1, ..., u_k]        (shape 10000 x k)
    7. Projection:        w   = U_k^T (x - mu)         (shape k)
    8. Recognition:       d   = ||w - w_j||_2          (Euclidean distance)
"""

from __future__ import annotations

import base64
import math
import os
import pickle
import re
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_USE_TMP_STORAGE = bool(os.environ.get("VERCEL")) or not os.access(PROJECT_ROOT, os.W_OK)
DATASET_DIR = Path("/tmp/frs/dataset") if _USE_TMP_STORAGE else PROJECT_ROOT / "dataset"
MODELS_DIR = Path("/tmp/frs/models") if _USE_TMP_STORAGE else PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "eigenface_model.pkl"


def _display_path(path: Path) -> str:
    """Return path relative to PROJECT_ROOT when possible, else POSIX path."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SAFE_ROLL_PATTERN = re.compile(r"^[A-Z0-9_-]{1,40}$")


def sanitize_roll_no(roll_no: str) -> str:
    """Sanitize a roll number into a safe uppercase folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", str(roll_no).strip().upper())
    if not cleaned or not SAFE_ROLL_PATTERN.match(cleaned):
        raise ValueError("Roll number may only contain letters, numbers, '-' or '_'.")
    return cleaned


def resolve_student_dir(roll_no: str) -> Path:
    """Return the resolved /dataset/<roll_no> directory, guarded against path traversal."""
    safe_roll = sanitize_roll_no(roll_no)
    base = DATASET_DIR.resolve()
    target = (base / safe_roll).resolve()
    if target.parent != base:
        raise ValueError("Invalid roll number path.")
    return target


def decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL (e.g. data:image/jpeg;base64,...) into raw bytes."""
    if not data_url or not isinstance(data_url, str):
        raise ValueError("Empty image payload.")
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    try:
        return base64.b64decode(encoded)
    except Exception as exc:
        raise ValueError("Invalid base64 image data.") from exc


def check_dependencies() -> dict[str, dict[str, Any]]:
    """Inspect whether OpenCV, NumPy, and Scikit-Learn are installed and importable."""
    results: dict[str, dict[str, Any]] = {}
    packages = [
        ("opencv", "cv2"),
        ("numpy", "numpy"),
        ("scikit_learn", "sklearn"),
    ]
    for key, module_name in packages:
        try:
            module = __import__(module_name)
            results[key] = {
                "installed": True,
                "version": getattr(module, "__version__", "installed"),
            }
        except Exception as exc:  # pragma: no cover - runtime check
            results[key] = {
                "installed": False,
                "version": None,
                "error": str(exc),
            }
    return results


def count_dataset_images() -> int:
    """Count image files currently stored inside /dataset."""
    if not DATASET_DIR.exists():
        return 0
    return sum(
        1
        for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


class EigenfaceEngine:
    """OpenCV Haar Cascade + Covariance-Matrix PCA (Eigenfaces) recognition engine."""

    def __init__(
        self,
        image_size: tuple[int, int] = (100, 100),
        n_components: int = 20,
        threshold: float = 3600.0,
    ) -> None:
        self.image_size = image_size
        self.n_components = n_components
        self.threshold = threshold
        self.model_path = MODEL_FILE
        self._face_cascade = None
        self._eye_cascade = None
        self._cached_model: dict[str, Any] | None = None
        self._cached_mtime: float = 0.0

    def _resolve_cascade_file(self, filename: str) -> Path | None:
        """Locate a Haar Cascade XML file, prioritizing the bundled backend/ XML."""
        import cv2

        bundled = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), filename))
        if bundled.is_file():
            return bundled

        candidates: list[Path] = [Path(__file__).resolve().parent / "cascades" / filename]
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if haar_dir:
            candidates.append(Path(haar_dir) / filename)
        cv2_dir = Path(cv2.__file__).resolve().parent
        candidates.append(cv2_dir / "data" / filename)

        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _load_cascades(self):
        """Lazy-load OpenCV Haar Cascade XML classifiers."""
        import cv2

        if self._face_cascade is None:
            face_xml = self._resolve_cascade_file("haarcascade_frontalface_default.xml")
            if face_xml is None:
                raise RuntimeError("Haar Cascade XML not found: haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier(str(face_xml))
            if cascade.empty():
                raise RuntimeError(f"Failed to load Haar Cascade: {face_xml}")
            self._face_cascade = cascade

        if self._eye_cascade is None:
            eye_xml = (
                self._resolve_cascade_file("haarcascade_eye_tree_eyeglasses.xml")
                or self._resolve_cascade_file("haarcascade_eye.xml")
            )
            if eye_xml is not None:
                cascade = cv2.CascadeClassifier(str(eye_xml))
                self._eye_cascade = cascade if not cascade.empty() else False
            else:
                self._eye_cascade = False

        return self._face_cascade, self._eye_cascade

    def _load_model(self) -> dict[str, Any] | None:
        """Load the trained Eigenfaces model from disk, caching until file changes."""
        if not self.model_path.exists():
            self._cached_model = None
            self._cached_mtime = 0.0
            return None

        mtime = self.model_path.stat().st_mtime
        if self._cached_model is not None and mtime == self._cached_mtime:
            return self._cached_model

        with self.model_path.open("rb") as handle:
            payload = pickle.load(handle)

        self._cached_model = payload
        self._cached_mtime = mtime
        return payload

    def status(self) -> dict[str, Any]:
        """Return readiness info for the Eigenface model and dataset."""
        deps = check_dependencies()
        math_ready = all(item["installed"] for item in deps.values())
        model_exists = self.model_path.exists()
        dataset_images = count_dataset_images()
        model_meta: dict[str, Any] = {}

        if model_exists:
            try:
                payload = self._load_model() or {}
                model_meta = {
                    "active_threshold": round(float(payload.get("threshold", self.threshold)), 2),
                    "active_components": int(payload.get("n_components", 0)),
                    "n_students": int(payload.get("n_students", 0)),
                    "top_eigenvalues": [
                        round(float(v), 2) for v in (payload.get("eigenvalues") or [])[:8]
                    ],
                    "method": payload.get("method", "Covariance Matrix PCA (Eigenfaces)"),
                }
            except Exception:
                model_meta = {}

        return {
            "trained": model_exists,
            "model_path": _display_path(self.model_path),
            "image_size": f"{self.image_size[0]}x{self.image_size[1]}",
            "vector_dim": int(self.image_size[0] * self.image_size[1]),
            "n_components": model_meta.get("active_components") or self.n_components,
            "threshold": model_meta.get("active_threshold") or self.threshold,
            "dataset_images": dataset_images,
            "math_stack_ready": math_ready,
            "libraries": deps,
            "top_eigenvalues": model_meta.get("top_eigenvalues", []),
            "method": model_meta.get("method", "Covariance Matrix PCA (Eigenfaces)"),
        }

    def _decode_bgr(self, image_bytes: bytes):
        import cv2
        import numpy as np

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image bytes.")
        return frame

    def detect_face(self, data_url: str) -> dict[str, Any]:
        """Detect the largest face in a webcam frame using OpenCV Haar Cascades."""
        import cv2

        frame = self._decode_bgr(decode_data_url(data_url))
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)

        face_cascade, _ = self._load_cascades()
        faces = face_cascade.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )

        if len(faces) == 0:
            return {
                "detected": False,
                "count": 0,
                "box": None,
                "frame_width": int(width),
                "frame_height": int(height),
            }

        largest = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        x, y, w, h = [int(v) for v in largest]
        return {
            "detected": True,
            "count": int(len(faces)),
            "box": {"x": x, "y": y, "w": w, "h": h},
            "frame_width": int(width),
            "frame_height": int(height),
        }

    def _count_eyes_in_face(self, gray_frame, box: tuple[int, int, int, int]) -> int:
        """Count visible eyes in the upper region of a face ROI for blink liveness check."""
        x, y, w, h = box
        fh, fw = gray_frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + int(h * 0.58))
        if x1 <= x0 or y1 <= y0:
            return 0

        upper_roi = gray_frame[y0:y1, x0:x1]
        _, eye_cascade = self._load_cascades()
        if not eye_cascade:
            return 0

        eyes = eye_cascade.detectMultiScale(
            upper_roi,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(max(14, w // 9), max(12, h // 10)),
            maxSize=(max(24, int(w * 0.48)), max(24, int(h * 0.35))),
        )
        return int(len(eyes))

    def _align_face_roi(self, gray_frame, box: tuple[int, int, int, int]):
        """Apply 2D affine rotation to align detected eyes horizontally."""
        import cv2

        x, y, w, h = box
        fh, fw = gray_frame.shape[:2]
        roi = gray_frame[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)]
        _, eye_cascade = self._load_cascades()

        aligned = False
        angle_deg = 0.0
        cropped = roi
        eyes_detected = 0

        if eye_cascade:
            upper_half = roi[: max(1, int(h * 0.58)), :]
            eyes = eye_cascade.detectMultiScale(
                upper_half,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(max(12, w // 10), max(12, h // 10)),
            )
            eyes_detected = int(len(eyes))
            if len(eyes) >= 2:
                top_two = sorted(eyes, key=lambda e: int(e[2]) * int(e[3]), reverse=True)[:2]
                top_two = sorted(top_two, key=lambda e: int(e[0]))
                e1, e2 = top_two
                c1 = (x + e1[0] + e1[2] / 2.0, y + e1[1] + e1[3] / 2.0)
                c2 = (x + e2[0] + e2[2] / 2.0, y + e2[1] + e2[3] / 2.0)
                dy = c2[1] - c1[1]
                dx = c2[0] - c1[0]
                if abs(dx) > 5:
                    angle = math.degrees(math.atan2(dy, dx))
                    if abs(angle) <= 25.0:
                        center = ((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0)
                        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                        rotated = cv2.warpAffine(
                            gray_frame,
                            rot_matrix,
                            (fw, fh),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        x0, y0 = max(0, x), max(0, y)
                        x1, y1 = min(fw, x + w), min(fh, y + h)
                        candidate = rotated[y0:y1, x0:x1]
                        if candidate.size > 0:
                            cropped = candidate
                            aligned = True
                            angle_deg = round(angle, 2)

        return cropped, aligned, angle_deg, eyes_detected

    def _normalize_roi_to_vector(self, aligned_roi):
        """Resize to 100x100 grayscale, apply CLAHE + affine min-max normalization, flatten."""
        import cv2
        import numpy as np

        resized = cv2.resize(aligned_roi, self.image_size, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(resized).astype(np.float64)
        min_val = float(clahe_img.min())
        max_val = float(clahe_img.max())
        denom = max_val - min_val
        if denom > 1e-6:
            normalized_f64 = (clahe_img - min_val) / denom * 255.0
        else:
            normalized_f64 = clahe_img
        normalized_u8 = np.clip(normalized_f64, 0, 255).astype(np.uint8)
        vector = normalized_f64.reshape(-1)
        return normalized_u8, normalized_f64, vector

    def preprocess_face_matrix(self, data_url: str) -> dict[str, Any]:
        """Detect, align, resize to 100x100 grayscale, normalize brightness, and flatten."""
        import cv2

        frame = self._decode_bgr(decode_data_url(data_url))
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        equalized_for_detect = cv2.equalizeHist(gray_full)

        face_cascade, _ = self._load_cascades()
        faces = face_cascade.detectMultiScale(
            equalized_for_detect,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )
        if len(faces) == 0:
            raise ValueError("No face detected. Position your face clearly in front of the camera.")

        largest = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        x, y, w, h = [int(v) for v in largest]

        aligned_roi, aligned, angle_deg, _ = self._align_face_roi(gray_full, (x, y, w, h))
        normalized_u8, normalized_f64, vector = self._normalize_roi_to_vector(aligned_roi)

        ok, png_buf = cv2.imencode(".png", normalized_u8)
        if not ok:
            raise RuntimeError("Failed to encode preprocessed face matrix.")
        preview_b64 = "data:image/png;base64," + base64.b64encode(png_buf.tobytes()).decode("ascii")

        return {
            "detected": True,
            "box": {"x": x, "y": y, "w": w, "h": h},
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "aligned": aligned,
            "rotation_deg": angle_deg,
            "matrix_shape": [self.image_size[1], self.image_size[0]],
            "vector_dim": int(vector.shape[0]),
            "mean_intensity": round(float(normalized_f64.mean()), 2),
            "std_intensity": round(float(normalized_f64.std()), 2),
            "preview_b64": preview_b64,
        }

    def save_student_samples(self, roll_no: str, sample_data_urls: list[str]) -> dict[str, Any]:
        """Save verified 100x100 grayscale matrices & flattened vectors in /dataset/<roll_no>/."""
        import cv2
        import numpy as np

        if not sample_data_urls:
            raise ValueError("No face samples provided.")

        student_dir = resolve_student_dir(roll_no)
        if student_dir.exists():
            shutil.rmtree(student_dir)
        student_dir.mkdir(parents=True, exist_ok=True)

        vectors: list = []
        saved_count = 0

        for idx, data_url in enumerate(sample_data_urls, start=1):
            raw = decode_data_url(data_url)
            buf = np.frombuffer(raw, dtype=np.uint8)
            mat = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if mat is None:
                continue
            if mat.shape != (self.image_size[1], self.image_size[0]):
                mat = cv2.resize(mat, self.image_size, interpolation=cv2.INTER_AREA)

            mat_f64 = mat.astype(np.float64)
            cv2.imwrite(str(student_dir / f"sample_{idx:02d}.png"), mat)
            np.save(str(student_dir / f"sample_{idx:02d}.npy"), mat_f64)
            vectors.append(mat_f64.reshape(-1))
            saved_count += 1

        if saved_count == 0:
            shutil.rmtree(student_dir, ignore_errors=True)
            raise ValueError("None of the submitted face samples were valid images.")

        stacked = np.vstack(vectors)
        np.save(str(student_dir / "vectors.npy"), stacked)

        return {
            "roll_no": sanitize_roll_no(roll_no),
            "dataset_path": _display_path(student_dir),
            "saved_count": saved_count,
            "matrix_shape": [self.image_size[1], self.image_size[0]],
            "vectors_shape": [int(stacked.shape[0]), int(stacked.shape[1])],
        }

    def delete_student_samples(self, roll_no: str) -> bool:
        """Remove a student's /dataset/<roll_no>/ directory if it exists."""
        try:
            student_dir = resolve_student_dir(roll_no)
        except ValueError:
            return False
        if student_dir.exists():
            shutil.rmtree(student_dir, ignore_errors=True)
            return True
        return False

    def _calibrate_threshold(self, projections, labels: list[str]) -> float:
        """Calibrate Euclidean distance threshold from intra/inter-class Face Space distances."""
        import numpy as np

        unique_labels = sorted(set(labels))
        if len(unique_labels) < 2:
            return float(self.threshold)

        # Compute centroid per student for fast intra- vs inter-class separation estimate
        centroids = {}
        intra_dists: list[float] = []
        for lbl in unique_labels:
            idxs = [i for i, y in enumerate(labels) if y == lbl]
            pts = projections[idxs]
            centroid = pts.mean(axis=0)
            centroids[lbl] = centroid
            dists = np.linalg.norm(pts - centroid, axis=1)
            intra_dists.extend(float(d) for d in dists)

        inter_dists: list[float] = []
        for i, l1 in enumerate(unique_labels):
            for l2 in unique_labels[i + 1 :]:
                inter_dists.append(float(np.linalg.norm(centroids[l1] - centroids[l2])))

        if not inter_dists or not intra_dists:
            return float(self.threshold)

        p95_intra = float(np.percentile(intra_dists, 95))
        min_inter = float(min(inter_dists))
        candidate = (p95_intra + min_inter * 0.65) * 0.55
        # Keep within sensible numerical bounds for 100x100 [0..255] Face Space
        return float(np.clip(candidate, 2400.0, 6200.0))

    def retrain_from_dataset(self) -> dict[str, Any]:
        """Compute Eigenfaces explicitly via Covariance Matrix, Eigenvalues & Eigenvectors."""
        import cv2
        import numpy as np

        vectors: list = []
        labels: list[str] = []
        student_labels: set[str] = set()

        if DATASET_DIR.exists():
            for student_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
                roll_label = student_dir.name
                npy_files = sorted(student_dir.glob("sample_*.npy"))
                if npy_files:
                    for npy_path in npy_files:
                        mat = np.load(str(npy_path)).astype(np.float64)
                        if mat.shape != (self.image_size[1], self.image_size[0]):
                            mat = cv2.resize(mat, self.image_size, interpolation=cv2.INTER_AREA)
                        vectors.append(mat.reshape(-1))
                        labels.append(roll_label)
                        student_labels.add(roll_label)
                else:
                    for img_path in sorted(student_dir.iterdir()):
                        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                            mat = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                            if mat is None:
                                continue
                            if mat.shape != (self.image_size[1], self.image_size[0]):
                                mat = cv2.resize(mat, self.image_size, interpolation=cv2.INTER_AREA)
                            vectors.append(mat.astype(np.float64).reshape(-1))
                            labels.append(roll_label)
                            student_labels.add(roll_label)

        if len(vectors) < 2:
            if self.model_path.exists():
                self.model_path.unlink(missing_ok=True)
            self._cached_model = None
            self._cached_mtime = 0.0
            return {
                "trained": False,
                "n_samples": len(vectors),
                "n_students": len(student_labels),
                "n_components": 0,
                "explained_variance": 0.0,
                "reason": "At least 2 face samples are required to compute PCA.",
            }

        # Step 1: Data matrix X (N x 10000) and Mean Face mu
        X = np.vstack(vectors).astype(np.float64)
        n_samples, n_features = X.shape
        mean_face = np.mean(X, axis=0)

        # Step 2: Mean-centered matrix A = X - mu
        A = X - mean_face

        # Step 3: Dual Covariance Matrix L = (1 / N) * A A^T  (N x N)
        # Mathematically equivalent to C = (1 / N) * A^T A (10000 x 10000)
        L = (A @ A.T) / float(n_samples)

        # Step 4: Symmetric eigendecomposition -> real eigenvalues & eigenvectors
        eigvals_raw, eigvecs_L = np.linalg.eigh(L)
        order = np.argsort(eigvals_raw)[::-1]
        eigvals_sorted = np.maximum(eigvals_raw[order], 0.0)
        eigvecs_L_sorted = eigvecs_L[:, order]

        total_variance = float(np.sum(eigvals_sorted)) or 1.0
        max_k = max(1, min(self.n_components, n_samples - 1, n_features))

        # Step 5: Map eigenvectors of L back to unit-length Eigenfaces of C: u_i = A^T v_i
        eigenfaces_list: list = []
        selected_eigvals: list[float] = []
        for idx in range(min(max_k, len(eigvals_sorted))):
            lam = float(eigvals_sorted[idx])
            if lam <= 1e-8:
                continue
            u = A.T @ eigvecs_L_sorted[:, idx]
            norm = float(np.linalg.norm(u))
            if norm <= 1e-8:
                continue
            eigenfaces_list.append(u / norm)
            selected_eigvals.append(lam)

        if not eigenfaces_list:
            return {
                "trained": False,
                "n_samples": n_samples,
                "n_students": len(student_labels),
                "n_components": 0,
                "explained_variance": 0.0,
                "reason": "Captured samples had zero variance; re-enroll with clearer lighting.",
            }

        # Eigenfaces basis matrix U_k of shape (10000, k)
        U_k = np.column_stack(eigenfaces_list)
        k_actual = int(U_k.shape[1])

        # Step 6: Project all training faces into Face Space: W = A @ U_k  (N x k)
        projections = A @ U_k
        explained_variance = float(np.sum(selected_eigvals) / total_variance)

        # Step 7: Calibrate Euclidean recognition threshold
        calibrated_threshold = self._calibrate_threshold(projections, labels)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "Covariance Matrix PCA (Turk & Pentland Eigenfaces)",
            "mean_face": mean_face,
            "eigenfaces": U_k,
            "eigenvalues": np.array(selected_eigvals, dtype=np.float64),
            "total_variance": total_variance,
            "projections": projections,
            "labels": labels,
            "image_size": self.image_size,
            "n_components": k_actual,
            "n_students": len(student_labels),
            "threshold": calibrated_threshold,
            "explained_variance": explained_variance,
        }
        with self.model_path.open("wb") as handle:
            pickle.dump(payload, handle)

        # Refresh cache immediately
        self._cached_model = payload
        self._cached_mtime = self.model_path.stat().st_mtime

        return {
            "trained": True,
            "n_samples": int(n_samples),
            "n_students": int(len(student_labels)),
            "n_components": k_actual,
            "explained_variance": round(explained_variance * 100.0, 2),
            "explained_variance_ratio": explained_variance,
            "threshold": round(calibrated_threshold, 2),
            "top_eigenvalues": [round(float(v), 2) for v in selected_eigvals[:8]],
            "model_path": _display_path(self.model_path),
        }

    def _encode_grayscale_png_b64(self, mat_u8) -> str:
        """Encode a 2D uint8 matrix as a base64 PNG data URL."""
        import cv2

        ok, png_buf = cv2.imencode(".png", mat_u8)
        if not ok:
            raise RuntimeError("Failed to encode grayscale PNG.")
        return "data:image/png;base64," + base64.b64encode(png_buf.tobytes()).decode("ascii")

    def get_student_matrix_data(self, roll_no: str) -> dict[str, Any]:
        """Load an enrolled student's standardized 100x100 face matrix for Math Lab."""
        import cv2
        import numpy as np

        student_dir = resolve_student_dir(roll_no)
        if not student_dir.exists():
            raise FileNotFoundError(f"No face dataset found for roll number '{roll_no}'.")

        npy_files = sorted(student_dir.glob("sample_*.npy"))
        png_files = sorted(student_dir.glob("sample_*.png"))

        if npy_files:
            mat_f64 = np.load(str(npy_files[0])).astype(np.float64)
            sample_count = len(npy_files)
        elif png_files:
            raw = cv2.imread(str(png_files[0]), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise FileNotFoundError(f"Could not read sample image for '{roll_no}'.")
            mat_f64 = raw.astype(np.float64)
            sample_count = len(png_files)
        else:
            raise FileNotFoundError(f"No face sample files found inside {student_dir.name}.")

        if mat_f64.shape != (self.image_size[1], self.image_size[0]):
            mat_f64 = cv2.resize(mat_f64, self.image_size, interpolation=cv2.INTER_AREA)

        mat_u8 = np.clip(mat_f64, 0, 255).astype(np.uint8)
        # 10x10 block-averaged pixel intensity grid (each cell averages a 10x10 patch)
        grid_10x10 = mat_f64.reshape(10, 10, 10, 10).mean(axis=(1, 3))
        grid_list = [[int(round(val)) for val in row] for row in grid_10x10]
        full_matrix = [[int(round(val)) for val in row] for row in mat_u8]

        return {
            "roll_no": sanitize_roll_no(roll_no),
            "sample_count": int(sample_count),
            "matrix_shape": [int(mat_u8.shape[0]), int(mat_u8.shape[1])],
            "face_b64": self._encode_grayscale_png_b64(mat_u8),
            "matrix_100x100": full_matrix,
            "sample_grid_10x10": grid_list,
            "stats": {
                "min": round(float(mat_f64.min()), 1),
                "max": round(float(mat_f64.max()), 1),
                "mean": round(float(mat_f64.mean()), 2),
                "std": round(float(mat_f64.std()), 2),
                "frobenius_norm": round(float(np.linalg.norm(mat_f64, "fro")), 1),
                "vector_dim": int(mat_f64.size),
            },
        }

    def get_eigenfaces_visualization(self, top_n: int = 6) -> dict[str, Any]:
        """Return Mean Face, top-N Eigenfaces (eigenvectors), and Eigenvalues for charts."""
        import numpy as np

        model = self._load_model()
        if model is None:
            return {
                "trained": False,
                "reason": "No trained Eigenfaces model yet. Enroll at least one student to compute PCA.",
                "eigenfaces": [],
                "eigenvalues_chart": [],
            }

        h, w = self.image_size[1], self.image_size[0]

        def normalize_to_u8(vec):
            arr = np.asarray(vec, dtype=np.float64).reshape(h, w)
            lo = float(arr.min())
            hi = float(arr.max())
            denom = hi - lo
            if denom > 1e-8:
                scaled = (arr - lo) / denom * 255.0
            else:
                scaled = np.zeros_like(arr)
            return np.clip(scaled, 0, 255).astype(np.uint8)

        # Support both explicit Covariance-Matrix models and legacy sklearn PCA payloads
        if "eigenfaces" in model:
            mean_face_vec = model["mean_face"]
            basis_matrix = model["eigenfaces"]  # shape (10000, k)
            raw_eigvals = np.asarray(model["eigenvalues"], dtype=np.float64)
            total_var = float(model.get("total_variance") or np.sum(raw_eigvals) or 1.0)
            get_eigvec = lambda idx: basis_matrix[:, idx]
            method = model.get("method", "Covariance Matrix PCA (Turk & Pentland Eigenfaces)")
        else:
            pca = model["pca"]
            mean_face_vec = pca.mean_
            raw_eigvals = np.asarray(pca.explained_variance_, dtype=np.float64)
            total_var = float(np.sum(raw_eigvals) / (np.sum(pca.explained_variance_ratio_) or 1.0))
            get_eigvec = lambda idx: pca.components_[idx]
            method = "Scikit-Learn PCA (Eigenfaces)"

        mean_face_b64 = self._encode_grayscale_png_b64(normalize_to_u8(mean_face_vec))

        k_total = len(raw_eigvals)
        chart_count = min(12, k_total)
        gallery_count = min(top_n, k_total)

        eigenvalues_chart: list[dict[str, Any]] = []
        cumulative = 0.0
        for idx in range(chart_count):
            lam = float(raw_eigvals[idx])
            var_pct = (lam / total_var) * 100.0 if total_var > 0 else 0.0
            cumulative += var_pct
            eigenvalues_chart.append(
                {
                    "component": f"PC{idx + 1}",
                    "index": idx + 1,
                    "eigenvalue": round(lam, 1),
                    "variance_pct": round(var_pct, 2),
                    "cumulative_pct": round(min(100.0, cumulative), 2),
                }
            )

        eigenfaces_gallery: list[dict[str, Any]] = []
        for idx in range(gallery_count):
            entry = eigenvalues_chart[idx]
            eigenfaces_gallery.append(
                {
                    **entry,
                    "label": f"Eigenface {idx + 1}",
                    "image_b64": self._encode_grayscale_png_b64(normalize_to_u8(get_eigvec(idx))),
                }
            )

        return {
            "trained": True,
            "method": method,
            "n_components": int(model.get("n_components", k_total)),
            "n_students": int(model.get("n_students", 0)),
            "n_samples": int(len(model.get("labels", []))),
            "total_explained_pct": round(float(model.get("explained_variance", 0.0)) * 100.0, 2),
            "mean_face_b64": mean_face_b64,
            "eigenfaces": eigenfaces_gallery,
            "eigenvalues_chart": eigenvalues_chart,
        }

    def recognize_faces(self, data_url: str) -> dict[str, Any]:
        """Project detected live face(s) into Face Space and match via Euclidean distance."""
        import cv2
        import numpy as np

        model = self._load_model()
        if model is None:
            return {
                "model_trained": False,
                "faces": [],
                "error": "No trained Eigenfaces model yet. Enroll at least one student first.",
            }

        frame = self._decode_bgr(decode_data_url(data_url))
        fh, fw = frame.shape[:2]
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray_full)

        face_cascade, _ = self._load_cascades()
        detected_boxes = face_cascade.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )

        # Support both explicit covariance-matrix models and legacy sklearn PCA models
        if "eigenfaces" in model:
            mean_face = model["mean_face"]
            U_k = model["eigenfaces"]
            project_fn = lambda vec: (vec - mean_face) @ U_k
        else:
            pca = model["pca"]
            project_fn = lambda vec: pca.transform(vec.reshape(1, -1))[0]

        train_projections = model["projections"]
        train_labels = model["labels"]
        threshold = float(model.get("threshold", self.threshold))
        reject_distance = threshold * 2.0

        results: list[dict[str, Any]] = []
        for raw_box in detected_boxes:
            x, y, w, h = [int(v) for v in raw_box]
            aligned_roi, aligned, angle_deg, _ = self._align_face_roi(gray_full, (x, y, w, h))
            eyes_count = self._count_eyes_in_face(gray_full, (x, y, w, h))
            _, _, vector = self._normalize_roi_to_vector(aligned_roi)

            # Project live face vector x into Face Space: w = U_k^T (x - mu)
            weight_vec = project_fn(vector)

            # Euclidean distances d(w, w_j) = ||w - w_j||_2
            distances = np.linalg.norm(train_projections - weight_vec, axis=1)
            best_idx = int(np.argmin(distances))
            min_dist = float(distances[best_idx])
            best_label = str(train_labels[best_idx])

            matched = min_dist <= threshold
            confidence = float(np.clip((1.0 - min_dist / reject_distance) * 100.0, 0.0, 99.9))

            results.append(
                {
                    "box": {"x": x, "y": y, "w": w, "h": h},
                    "roll_no": best_label if matched else None,
                    "candidate_roll_no": best_label,
                    "matched": matched,
                    "distance": round(min_dist, 1),
                    "threshold": round(threshold, 1),
                    "confidence": round(confidence, 1),
                    "aligned": aligned,
                    "rotation_deg": angle_deg,
                    "eyes_detected": eyes_count,
                    "face_space_coords": [round(float(v), 1) for v in weight_vec[:5]],
                }
            )

        # Sort largest face first so primary liveness tracking locks onto closest student
        results.sort(key=lambda r: r["box"]["w"] * r["box"]["h"], reverse=True)

        return {
            "model_trained": True,
            "frame_width": int(fw),
            "frame_height": int(fh),
            "threshold": round(threshold, 1),
            "n_components": int(model.get("n_components", 0)),
            "faces": results,
        }
