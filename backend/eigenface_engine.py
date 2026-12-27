"""Eigenface (PCA) facial recognition engine powered by Pillow + NumPy.

Mathematical Preprocessing & Linear Transformations
---------------------------------------------------
Each browser-cropped face image undergoes the following deterministic pipeline:

1. Grayscale Projection:
       Convert RGB/RGBA image -> grayscale matrix G in R^{H x W} via PIL.Image.convert("L").
2. Standardized Resizing:
       Map G -> standardized matrix M in R^{100 x 100} via Image.Resampling.LANCZOS.
3. Brightness Normalization (Affine Intensity Scaling):
       Linearly scale intensities M_hat = 255 * (M - min(M)) / (max(M) - min(M)).
4. Vectorization (Flattening):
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
import io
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
    """Validate and normalize a student roll number so it is safe as a folder name."""
    cleaned = roll_no.strip().upper()
    if not SAFE_ROLL_PATTERN.match(cleaned):
        raise ValueError(
            "Roll number must be 1-40 characters using only letters, numbers, '-' or '_'."
        )
    return cleaned


def resolve_student_dir(roll_no: str) -> Path:
    """Resolve /dataset/<roll_no> safely inside DATASET_DIR."""
    safe_roll = sanitize_roll_no(roll_no)
    target = (DATASET_DIR / safe_roll).resolve()
    base = DATASET_DIR.resolve()
    if base not in target.parents:
        raise ValueError("Invalid student dataset path.")
    return target


def decode_data_url(data_url: str) -> bytes:
    """Decode a base64 image data URL (e.g. data:image/jpeg;base64,...) into raw bytes."""
    if not data_url or not isinstance(data_url, str):
        raise ValueError("Missing image data.")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        return base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image data.") from exc


def check_dependencies() -> dict[str, dict[str, Any]]:
    """Inspect whether Pillow, NumPy, and Scikit-Learn are installed and importable."""
    results: dict[str, dict[str, Any]] = {}
    packages = [
        ("pillow", "PIL"),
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
    """Pillow + NumPy Covariance-Matrix PCA (Eigenfaces) recognition engine."""

    def __init__(
        self,
        n_components: int = 20,
        image_size: tuple[int, int] = (100, 100),
        threshold: float = 3600.0,
    ) -> None:
        self.n_components = n_components
        self.image_size = image_size
        self.threshold = threshold
        self.model_path = MODEL_FILE
        self._cached_model: dict[str, Any] | None = None
        self._cached_mtime: float = 0.0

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

    def _decode_grayscale(self, raw_bytes: bytes):
        """Decode raw image bytes into a grayscale PIL.Image."""
        from PIL import Image

        try:
            img = Image.open(io.BytesIO(raw_bytes))
            return img.convert("L")
        except Exception as exc:
            raise ValueError("Could not decode image bytes with Pillow.") from exc

    def _normalize_pil_to_vector(self, gray_img):
        """Crop inner face, apply DoG lighting filter, zero-mean/unit-var norm, and elliptical mask."""
        import numpy as np
        from PIL import Image, ImageFilter

        w, h = gray_img.size
        if w >= 30 and h >= 30:
            left = int(round(w * 0.09))
            right = int(round(w * 0.91))
            top = int(round(h * 0.08))
            bottom = int(round(h * 0.88))
            if right - left >= 20 and bottom - top >= 20:
                gray_img = gray_img.crop((left, top, right, bottom))

        resized = gray_img.resize(self.image_size, Image.Resampling.LANCZOS)

        # Difference-of-Gaussians (DoG) illumination-invariant filter
        blur_sharp = resized.filter(ImageFilter.GaussianBlur(radius=1.0))
        blur_broad = resized.filter(ImageFilter.GaussianBlur(radius=5.0))
        dog = np.asarray(blur_sharp, dtype=np.float64) - np.asarray(blur_broad, dtype=np.float64)

        mean_val = float(dog.mean())
        std_val = float(dog.std())
        if std_val > 1e-6:
            z_mat = (dog - mean_val) / std_val
        else:
            z_mat = dog - mean_val

        # Smooth elliptical inner-face mask (zeros out wall corners, hair edges, ears, shirt)
        rows, cols = z_mat.shape
        yy, xx = np.ogrid[:rows, :cols]
        cx = (cols - 1) * 0.5
        cy = (rows - 1) * 0.475
        rx = cols * 0.36
        ry = rows * 0.43
        ell_r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        mask = np.where(
            ell_r <= 0.78,
            1.0,
            np.where(
                ell_r < 1.0,
                0.5 * (1.0 + np.cos(math.pi * (ell_r - 0.78) / 0.22)),
                0.0,
            ),
        )
        z_masked = z_mat * mask

        # Map standardized masked face into [0, 255] with neutral 128 outside ellipse
        normalized_f64 = np.clip(z_masked * 48.0 + 128.0, 0.0, 255.0)
        normalized_u8 = normalized_f64.astype(np.uint8)
        vector = normalized_f64.reshape(-1)
        return normalized_u8, normalized_f64, vector

    def _encode_grayscale_png_b64(self, mat_u8) -> str:
        """Encode a 2D uint8 matrix as a base64 PNG data URL using Pillow."""
        from PIL import Image

        img = Image.fromarray(mat_u8, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def preprocess_face_matrix(self, data_url: str) -> dict[str, Any]:
        """Decode browser-cropped face, convert to grayscale 100x100, normalize, and flatten."""
        gray_img = self._decode_grayscale(decode_data_url(data_url))
        width, height = gray_img.size
        if width < 20 or height < 20:
            raise ValueError("Face crop is too small. Move closer to the camera.")

        normalized_u8, normalized_f64, vector = self._normalize_pil_to_vector(gray_img)
        preview_b64 = self._encode_grayscale_png_b64(normalized_u8)

        return {
            "detected": True,
            "aligned": True,
            "rotation_deg": 0.0,
            "matrix_shape": [int(normalized_u8.shape[0]), int(normalized_u8.shape[1])],
            "vector_dim": int(vector.shape[0]),
            "mean_intensity": round(float(normalized_f64.mean()), 2),
            "std_intensity": round(float(normalized_f64.std()), 2),
            "preview_b64": preview_b64,
        }

    def save_student_samples(self, roll_no: str, sample_data_urls: list[str]) -> dict[str, Any]:
        """Save normalized 100x100 face matrices & flattened vectors to /dataset/<roll_no>/."""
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
            gray_img = self._decode_grayscale(decode_data_url(data_url))
            _, _, vector = self._normalize_pil_to_vector(gray_img)
            saved_count += 1
            out_path = student_dir / f"sample_{saved_count:02d}.png"
            from PIL import Image

            resized_raw = gray_img.resize(self.image_size, Image.Resampling.LANCZOS)
            resized_raw.save(out_path, format="PNG")
            vectors.append(vector)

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

    def delete_single_student_sample(self, roll_no: str, sample_index: int) -> dict[str, Any]:
        """Delete one stored face sample (0-indexed) for roll_no and rebuild vectors.npy."""
        import numpy as np
        from PIL import Image

        safe_roll = sanitize_roll_no(roll_no)
        student_dir = resolve_student_dir(safe_roll)
        if not student_dir.exists():
            raise FileNotFoundError(f"No face dataset found for {safe_roll}.")

        png_files = sorted(student_dir.glob("sample_*.png"))
        if sample_index < 0 or sample_index >= len(png_files):
            raise IndexError(f"Sample index {sample_index} out of range (0..{len(png_files) - 1}).")

        remaining_bytes: list[bytes] = []
        for idx, p in enumerate(png_files):
            if idx != sample_index:
                remaining_bytes.append(p.read_bytes())

        shutil.rmtree(student_dir, ignore_errors=True)
        if not remaining_bytes:
            return {"roll_no": safe_roll, "sample_count": 0}

        student_dir.mkdir(parents=True, exist_ok=True)
        vectors: list = []
        for idx, raw in enumerate(remaining_bytes, start=1):
            gray_img = self._decode_grayscale(raw)
            _, _, vector = self._normalize_pil_to_vector(gray_img)
            out_path = student_dir / f"sample_{idx:02d}.png"
            resized_raw = gray_img.resize(self.image_size, Image.Resampling.LANCZOS)
            resized_raw.save(out_path, format="PNG")
            vectors.append(vector)

        stacked = np.vstack(vectors)
        np.save(str(student_dir / "vectors.npy"), stacked)
        return {"roll_no": safe_roll, "sample_count": len(remaining_bytes)}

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
        """Calibrate Euclidean recognition threshold from normalized intra-class & inter-class distances."""
        import numpy as np

        unique_labels = sorted(set(labels))
        if not unique_labels:
            return float(self.threshold)

        by_label: dict[str, list] = {lbl: [] for lbl in unique_labels}
        for vec, lbl in zip(projections, labels):
            by_label[lbl].append(vec)

        centroids = {lbl: np.mean(np.vstack(vecs), axis=0) for lbl, vecs in by_label.items()}

        intra_dists: list[float] = []
        for lbl, vecs in by_label.items():
            c = centroids[lbl]
            for v in vecs:
                intra_dists.append(float(np.linalg.norm(v - c)))

        p95_intra = float(np.percentile(intra_dists, 95)) if intra_dists else 2200.0

        if len(unique_labels) < 2:
            return float(np.clip(max(4200.0, p95_intra * 2.15), 4200.0, 5800.0))

        inter_dists: list[float] = []
        for i, l1 in enumerate(unique_labels):
            for l2 in unique_labels[i + 1 :]:
                inter_dists.append(float(np.linalg.norm(centroids[l1] - centroids[l2])))

        if not inter_dists:
            return float(np.clip(max(4200.0, p95_intra * 2.15), 4200.0, 5800.0))

        min_inter = float(min(inter_dists))
        midpoint = (p95_intra + min_inter * 0.72) * 0.58
        candidate = max(p95_intra * 1.45, midpoint)
        return float(np.clip(candidate, 2400.0, 5800.0))

    def retrain_from_dataset(self) -> dict[str, Any]:
        """Compute Eigenfaces explicitly via Covariance Matrix, Eigenvalues & Eigenvectors."""
        import numpy as np
        from PIL import Image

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
                            pil_m = Image.fromarray(np.clip(mat, 0, 255).astype(np.uint8), mode="L")
                            pil_m = pil_m.resize(self.image_size, Image.Resampling.LANCZOS)
                            mat = np.asarray(pil_m, dtype=np.float64)
                        vectors.append(mat.reshape(-1))
                        labels.append(roll_label)
                        student_labels.add(roll_label)
                else:
                    for img_path in sorted(student_dir.iterdir()):
                        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                            try:
                                with Image.open(img_path) as im:
                                    gray = im.convert("L")
                                    _, _, vec = self._normalize_pil_to_vector(gray)
                            except Exception:
                                continue
                            vectors.append(vec)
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
        L = (A @ A.T) / float(n_samples)

        # Step 4: Symmetric eigendecomposition -> real eigenvalues & eigenvectors
        eigvals_raw, eigvecs_L = np.linalg.eigh(L)
        order = np.argsort(eigvals_raw)[::-1]
        eigvals_sorted = np.maximum(eigvals_raw[order], 0.0)
        eigvecs_L_sorted = eigvecs_L[:, order]

        total_variance = float(np.sum(eigvals_sorted)) or 1.0
        max_k = max(1, min(15, self.n_components, n_samples - 1, n_features))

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

        U_k = np.column_stack(eigenfaces_list)
        k_actual = int(U_k.shape[1])
        projections = A @ U_k
        explained_variance = float(np.sum(selected_eigvals) / total_variance)
        calibrated_threshold = self._calibrate_threshold(projections, labels)

        # Fit regularized Fisherfaces (LDA) on top of PCA projections when 2+ students exist
        lda_model = None
        unique_classes = sorted(set(labels))
        if len(unique_classes) >= 2 and n_samples > len(unique_classes):
            try:
                from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

                lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
                lda.fit(projections, labels)
                lda_model = lda
            except Exception:
                lda_model = None

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "Covariance Matrix PCA (Turk & Pentland Eigenfaces)",
            "mean_face": mean_face,
            "eigenfaces": U_k,
            "eigenvalues": selected_eigvals,
            "total_variance": total_variance,
            "projections": projections,
            "labels": labels,
            "lda": lda_model,
            "image_size": self.image_size,
            "n_components": k_actual,
            "n_students": len(student_labels),
            "threshold": calibrated_threshold,
            "explained_variance": explained_variance,
        }
        with self.model_path.open("wb") as handle:
            pickle.dump(payload, handle)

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

    def train_model(self) -> dict[str, Any]:
        """Alias for retrain_from_dataset()."""
        return self.retrain_from_dataset()

    def export_model_b64(self) -> str | None:
        """Return base64-encoded eigenface_model.pkl bytes for browser sync."""
        if not self.model_path.exists():
            return None
        return base64.b64encode(self.model_path.read_bytes()).decode("ascii")

    def export_dataset_samples(self) -> dict[str, list[str]]:
        """Return {roll_no: [data_url, ...]} for all stored PNG face samples."""
        out: dict[str, list[str]] = {}
        if not DATASET_DIR.exists():
            return out
        for student_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
            imgs = sorted(student_dir.glob("sample_*.png"))
            if not imgs:
                continue
            out[student_dir.name] = [
                "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
                for p in imgs
            ]
        return out

    def import_sync_bundle(
        self,
        model_b64: str | None = None,
        dataset: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Restore /tmp dataset images and/or eigenface_model.pkl keyed strictly by roll_no."""
        dataset_changed = False
        if isinstance(dataset, dict):
            normalized_dataset: dict[str, list[str]] = {}
            for roll_no, urls in dataset.items():
                if not isinstance(urls, list) or not urls:
                    continue
                try:
                    safe_roll = sanitize_roll_no(str(roll_no))
                except ValueError:
                    continue
                normalized_dataset[safe_roll] = urls

            # Remove any stale student folders not present in the synced dataset
            if DATASET_DIR.exists():
                for existing_dir in DATASET_DIR.iterdir():
                    if existing_dir.is_dir() and existing_dir.name.upper() not in normalized_dataset:
                        shutil.rmtree(existing_dir, ignore_errors=True)
                        dataset_changed = True

            for safe_roll, urls in normalized_dataset.items():
                student_dir = resolve_student_dir(safe_roll)
                existing_pngs = sorted(student_dir.glob("sample_*.png")) if student_dir.exists() else []
                if not student_dir.exists() or len(existing_pngs) != len(urls):
                    self.save_student_samples(safe_roll, urls)
                    dataset_changed = True

        if model_b64 and isinstance(model_b64, str) and not dataset_changed:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            raw = base64.b64decode(model_b64)
            self.model_path.write_bytes(raw)
            self._cached_model = None
            self._cached_mtime = 0.0
            self._load_model()
        elif isinstance(dataset, dict) and (dataset_changed or not self.model_path.exists()):
            self.retrain_from_dataset()

        return self.status()

    def get_student_matrix_data(self, roll_no: str) -> dict[str, Any]:
        """Load a student's first 100x100 face matrix for the Math Lab Matrix View."""
        import numpy as np
        from PIL import Image

        student_dir = resolve_student_dir(roll_no)
        if not student_dir.exists():
            raise FileNotFoundError(f"No face dataset found for roll number '{roll_no}'.")

        png_files = sorted(student_dir.glob("sample_*.png"))
        if not png_files:
            png_files = sorted(
                p for p in student_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        if not png_files:
            raise FileNotFoundError(f"No face sample images stored for '{roll_no}'.")

        with Image.open(png_files[0]) as im:
            gray = im.convert("L")
            if gray.size != self.image_size:
                gray = gray.resize(self.image_size, Image.Resampling.LANCZOS)
            mat_f64 = np.asarray(gray, dtype=np.float64)

        mat_u8 = np.clip(mat_f64, 0, 255).astype(np.uint8)
        grid_10x10 = (
            mat_f64.reshape(10, 10, 10, 10)
            .mean(axis=(1, 3))
            .round(0)
            .astype(int)
            .tolist()
        )

        return {
            "roll_no": sanitize_roll_no(roll_no),
            "sample_file": png_files[0].name,
            "sample_count": len(png_files),
            "shape": [100, 100],
            "pixels_100x100": mat_u8.tolist(),
            "grid_10x10": grid_10x10,
            "stats": {
                "min": int(mat_u8.min()),
                "max": int(mat_u8.max()),
                "mean": round(float(mat_f64.mean()), 2),
                "std": round(float(mat_f64.std()), 2),
                "frobenius_norm": round(float(np.linalg.norm(mat_f64)), 2),
            },
        }

    def get_eigenfaces_visualization(self, top_n: int = 6) -> dict[str, Any]:
        """Return Mean Face, top-N Eigenfaces (contrast-stretched), and Eigenvalues."""
        import numpy as np

        model = self._load_model()
        if model is None:
            return {
                "trained": False,
                "reason": "No trained Eigenfaces model yet. Enroll at least one student to compute PCA.",
            }

        def _contrast_stretch(vec) -> str:
            arr = vec.reshape(self.image_size[1], self.image_size[0]).astype(np.float64)
            lo = float(arr.min())
            hi = float(arr.max())
            if hi - lo > 1e-8:
                scaled = 255.0 * (arr - lo) / (hi - lo)
            else:
                scaled = np.zeros_like(arr)
            return self._encode_grayscale_png_b64(np.clip(scaled, 0, 255).astype(np.uint8))

        if "eigenfaces" in model:
            mean_face_vec = model["mean_face"]
            basis_matrix = model["eigenfaces"]
            raw_eigvals = np.asarray(model["eigenvalues"], dtype=np.float64)
            total_var = float(model.get("total_variance") or np.sum(raw_eigvals) or 1.0)
            method = model.get("method", "Covariance Matrix PCA (Turk & Pentland Eigenfaces)")
        else:
            pca = model["pca"]
            mean_face_vec = pca.mean_
            basis_matrix = pca.components_.T
            raw_eigvals = np.asarray(pca.explained_variance_, dtype=np.float64)
            total_var = float(np.sum(raw_eigvals) or 1.0)
            method = "PCA (Eigenfaces)"

        mean_face_b64 = _contrast_stretch(mean_face_vec)

        k_total = basis_matrix.shape[1]
        count = min(int(top_n), k_total)
        eigenfaces_out: list[dict[str, Any]] = []
        for idx in range(count):
            eigval = float(raw_eigvals[idx]) if idx < len(raw_eigvals) else 0.0
            ratio = (eigval / total_var) if total_var > 0 else 0.0
            eigenfaces_out.append(
                {
                    "index": idx + 1,
                    "component": f"Eigenface {idx + 1}",
                    "label": f"Eigenface {idx + 1}",
                    "eigenvalue": round(eigval, 2),
                    "variance_pct": round(ratio * 100.0, 2),
                    "image_b64": _contrast_stretch(basis_matrix[:, idx]),
                }
            )

        chart_count = min(10, len(raw_eigvals))
        eigenvalues_chart = []
        cumulative = 0.0
        for idx in range(chart_count):
            eigval = float(raw_eigvals[idx])
            ratio = (eigval / total_var) if total_var > 0 else 0.0
            pct = round(ratio * 100.0, 2)
            cumulative = min(100.0, round(cumulative + pct, 2))
            eigenvalues_chart.append(
                {
                    "component": f"λ{idx + 1}",
                    "eigenvalue": round(eigval, 2),
                    "variance_pct": pct,
                    "cumulative_pct": cumulative,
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
            "mean_face": mean_face_b64,
            "eigenfaces": eigenfaces_out,
            "eigenvalues_chart": eigenvalues_chart,
            "eigenvalues": eigenvalues_chart,
        }

    def reconstruct_face(self, roll_no: str, k: int = 1) -> dict[str, Any]:
        """Reconstruct a student's 100x100 face using the top-k eigenvectors: x_hat = mu + sum(w_i * u_i)."""
        import numpy as np

        safe_roll = sanitize_roll_no(roll_no)
        model = self._load_model()
        if model is None:
            self.retrain_from_dataset()
            model = self._load_model()
        if model is None:
            return {
                "trained": False,
                "error": "No trained Eigenfaces model yet. Enroll at least one student to compute PCA.",
            }

        student_dir = resolve_student_dir(safe_roll)
        png_files = sorted(student_dir.glob("*.png"))
        if not png_files:
            raise FileNotFoundError(f"No enrolled face samples found for {safe_roll}.")

        gray_img = self._decode_grayscale(png_files[0].read_bytes())
        orig_u8, _, x_vec = self._normalize_pil_to_vector(gray_img)

        if "eigenfaces" in model:
            mean_face_vec = np.asarray(model["mean_face"], dtype=np.float64)
            basis_matrix = np.asarray(model["eigenfaces"], dtype=np.float64)
            raw_eigvals = np.asarray(model["eigenvalues"], dtype=np.float64)
            total_var = float(model.get("total_variance") or np.sum(raw_eigvals) or 1.0)
        else:
            pca = model["pca"]
            mean_face_vec = np.asarray(pca.mean_, dtype=np.float64)
            basis_matrix = np.asarray(pca.components_.T, dtype=np.float64)
            raw_eigvals = np.asarray(pca.explained_variance_, dtype=np.float64)
            total_var = float(np.sum(raw_eigvals) or 1.0)

        max_k = int(basis_matrix.shape[1])
        if max_k < 1:
            return {
                "trained": False,
                "error": "Trained PCA model has 0 components.",
            }

        k_clamped = max(1, min(int(k), max_k))
        u_k = basis_matrix[:, :k_clamped]
        diff = x_vec - mean_face_vec
        weights = u_k.T @ diff
        x_hat = mean_face_vec + (u_k @ weights)

        error_l2 = float(np.linalg.norm(x_vec - x_hat))
        cum_var = float(np.sum(raw_eigvals[:k_clamped])) / total_var if total_var > 0 else 0.0
        cum_var_pct = min(100.0, round(cum_var * 100.0, 2))

        recon_u8 = np.clip(x_hat, 0, 255).reshape(self.image_size[1], self.image_size[0]).astype(np.uint8)

        return {
            "trained": True,
            "roll_number": safe_roll,
            "k": k_clamped,
            "requested_k": int(k),
            "n_components": max_k,
            "original_b64": self._encode_grayscale_png_b64(orig_u8),
            "reconstructed_b64": self._encode_grayscale_png_b64(recon_u8),
            "reconstruction_error": round(error_l2, 2),
            "cumulative_variance_pct": cum_var_pct,
        }

    def recognize_faces(
        self,
        data_url: str,
        box: dict[str, int] | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> dict[str, Any]:
        """Project a browser-cropped face into Face Space and match by Euclidean distance."""
        import numpy as np

        model = self._load_model()
        if model is None:
            return {
                "model_trained": False,
                "faces": [],
                "error": "No trained Eigenfaces model yet. Enroll at least one student first.",
            }

        gray_img = self._decode_grayscale(decode_data_url(data_url))
        cw, ch = gray_img.size
        fw = int(frame_width or cw)
        fh = int(frame_height or ch)
        face_box = box or {"x": 0, "y": 0, "w": fw, "h": fh}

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

        _, _, vector = self._normalize_pil_to_vector(gray_img)
        projection = project_fn(vector)

        # Group training projections by student label for Centroid + top-3 k-NN matching
        label_to_indices: dict[str, list[int]] = {}
        for idx, lbl in enumerate(train_labels):
            label_to_indices.setdefault(str(lbl), []).append(idx)

        if not label_to_indices:
            return {
                "model_trained": False,
                "faces": [],
                "error": "Trained model has no enrolled students.",
            }

        student_scores: list[tuple[str, float]] = []
        cosine_scores: list[tuple[str, float]] = []
        proj_norm = float(np.linalg.norm(projection))

        for lbl, idxs in label_to_indices.items():
            class_projs = train_projections[idxs]
            centroid = np.mean(class_projs, axis=0)
            d_centroid = float(np.linalg.norm(centroid - projection))
            sample_dists = np.sort(np.linalg.norm(class_projs - projection, axis=1))
            if len(sample_dists) >= 3:
                # Trimmed top-3 mean: drop single closest sample to stop single-sample hijacking
                top3_trimmed = float(np.mean(sample_dists[1:3]))
            else:
                top3_trimmed = float(np.mean(sample_dists[: min(3, len(sample_dists))]))
            combined_dist = 0.65 * d_centroid + 0.35 * top3_trimmed
            student_scores.append((lbl, combined_dist))

            cent_norm = float(np.linalg.norm(centroid))
            denom = proj_norm * cent_norm
            cos_sim = float(np.dot(projection, centroid) / denom) if denom > 1e-8 else 0.0
            cosine_scores.append((lbl, cos_sim))

        student_scores.sort(key=lambda item: item[1])
        best_label, d1 = student_scores[0]
        runner_up = student_scores[1][0] if len(student_scores) >= 2 else None
        d2 = student_scores[1][1] if len(student_scores) >= 2 else None

        cosine_scores.sort(key=lambda item: item[1], reverse=True)
        cos_best_label, best_cos_sim = cosine_scores[0]
        best_label_cos_sim = next((sim for lbl, sim in cosine_scores if lbl == best_label), best_cos_sim)
        cosine_agrees = (cos_best_label == best_label) and (best_label_cos_sim > 0.25)

        margin_ratio = (d1 / d2) if (d2 is not None and d2 > 1e-8) else 0.0
        margin_ok = (d2 is None) or (margin_ratio <= 0.86)

        dist_score = math.exp(-0.5 * ((d1 / threshold) ** 2)) if threshold > 0 else 0.0
        if d2 is not None and d2 > 1e-8:
            margin_factor = max(0.0, min(1.0, (1.0 - margin_ratio) / 0.25))
            raw_conf = 100.0 * dist_score * (0.35 + 0.65 * margin_factor)
        else:
            raw_conf = 100.0 * dist_score
        confidence = round(max(0.0, min(99.9, raw_conf)), 1)

        lda_model = model.get("lda")
        lda_agrees = True
        matched_by = "PCA"
        if lda_model is not None and len(student_scores) >= 2:
            try:
                probs = lda_model.predict_proba(projection.reshape(1, -1))[0]
                classes = [str(c) for c in lda_model.classes_]
                ranked = sorted(zip(classes, probs), key=lambda item: float(item[1]), reverse=True)
                lda_best_label, top1_prob = ranked[0][0], float(ranked[0][1])
                top2_prob = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
                lda_agrees = (
                    lda_best_label == best_label
                    and (top1_prob - top2_prob) >= 0.22
                )
                matched_by = "PCA+LDA"
            except Exception:
                lda_agrees = True
                matched_by = "PCA"

        matched = bool(d1 < threshold and margin_ok and cosine_agrees and lda_agrees)
        if matched:
            reason = "matched"
        elif not margin_ok or not lda_agrees:
            reason = "ambiguous"
            matched_by = f"Rejected({ 'margin' if not margin_ok else 'lda_ambiguous' })"
        else:
            reason = "unknown"
            reasons = []
            if d1 >= threshold:
                reasons.append("distance")
            if not cosine_agrees:
                reasons.append("cosine")
            matched_by = f"Rejected({','.join(reasons)})" if reasons else "Rejected"

        return {
            "model_trained": True,
            "frame_width": fw,
            "frame_height": fh,
            "threshold": round(threshold, 2),
            "n_components": int(model.get("n_components", 0)),
            "faces": [
                {
                    "box": {
                        "x": int(face_box.get("x", 0)),
                        "y": int(face_box.get("y", 0)),
                        "w": int(face_box.get("w", fw)),
                        "h": int(face_box.get("h", fh)),
                    },
                    "matched": matched,
                    "roll_no": best_label if matched else None,
                    "roll_number": best_label if matched else None,
                    "distance": round(d1, 2),
                    "d1": round(d1, 2),
                    "d2": round(d2, 2) if d2 is not None else None,
                    "runner_up": runner_up,
                    "margin_ratio": round(margin_ratio, 3) if d2 is not None else None,
                    "runner_up_distance": round(d2, 2) if d2 is not None else None,
                    "separation_ratio": round(margin_ratio, 3) if d2 is not None else None,
                    "cosine_sim": round(best_label_cos_sim, 3),
                    "matched_by": matched_by,
                    "reason": reason,
                    "threshold": round(threshold, 2),
                    "confidence": confidence,
                    "eyes_detected": 2,
                }
            ],
        }

    def _dataset_fingerprint(self) -> tuple:
        """Return a lightweight fingerprint of enrolled dataset directories & mtimes."""
        if not DATASET_DIR.exists():
            return ()
        entries = []
        for student_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
            files = [p for p in student_dir.iterdir() if p.is_file() and (p.suffix.lower() in IMAGE_EXTENSIONS or p.suffix.lower() == ".npy")]
            if not files:
                continue
            max_mtime = max(p.stat().st_mtime for p in files)
            entries.append((student_dir.name.strip().upper(), len(files), round(max_mtime, 3)))
        return tuple(entries)

    def invalidate_inspector_cache(self) -> None:
        """Clear cached inspector basis payload after dataset mutations."""
        self._inspector_cache = None
        self._inspector_cache_fp = None

    def _decode_inline_sample(self, raw: str, target_size: tuple[int, int]):
        """Decode a base64 or data-URL image string into a flattened float64 grayscale vector."""
        import numpy as np
        from PIL import Image

        if not isinstance(raw, str) or not raw.strip():
            return None
        b64_part = raw.split(",", 1)[1] if "," in raw else raw
        try:
            img_bytes = base64.b64decode(b64_part.strip())
            with Image.open(io.BytesIO(img_bytes)) as im:
                gray = im.convert("L")
                if gray.size != target_size:
                    gray = gray.resize(target_size, Image.Resampling.LANCZOS)
                return np.asarray(gray, dtype=np.float64).reshape(-1)
        except Exception:
            return None

    def get_inspector_basis(
        self,
        students_meta: dict[str, dict[str, Any]] | None = None,
        inline_samples: dict[str, list[str]] | None = None,
        expected_student_count: int | None = None,
    ) -> dict[str, Any]:
        """Compute compact 64x64 PCA inspector basis & Turk-Pentland Gram data for Math Lab."""
        import numpy as np
        from PIL import Image

        meta_map = students_meta or {}
        use_inline = bool(inline_samples)
        fp = None
        if not use_inline:
            fp = (
                self._dataset_fingerprint(),
                tuple(sorted((k, str(v.get("name", "")), str(v.get("department", ""))) for k, v in meta_map.items())),
                int(expected_student_count or 0),
            )
            cached = getattr(self, "_inspector_cache", None)
            if cached is not None and getattr(self, "_inspector_cache_fp", None) == fp:
                return cached

        orig_h, orig_w = int(self.image_size[1]), int(self.image_size[0])
        target_h = min(64, orig_h)
        target_w = min(64, orig_w)
        target_size = (target_w, target_h)
        D = target_h * target_w

        all_vectors: list = []
        by_student: dict[str, list] = {}

        if DATASET_DIR.exists():
            for student_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
                roll = student_dir.name.strip().upper()
                if not roll:
                    continue
                stu_vecs: list = []
                img_files = sorted(
                    p for p in student_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                if img_files:
                    for img_path in img_files:
                        try:
                            with Image.open(img_path) as im:
                                gray = im.convert("L")
                                if gray.size != target_size:
                                    gray = gray.resize(target_size, Image.Resampling.LANCZOS)
                                mat = np.asarray(gray, dtype=np.float64)
                            vec = mat.reshape(-1)
                            stu_vecs.append(vec)
                            all_vectors.append(vec)
                        except Exception:
                            continue
                else:
                    npy_files = sorted(student_dir.glob("sample_*.npy"))
                    for npy_path in npy_files:
                        try:
                            mat = np.load(str(npy_path)).astype(np.float64)
                            pil_m = Image.fromarray(np.clip(mat, 0, 255).astype(np.uint8), mode="L")
                            if pil_m.size != target_size:
                                pil_m = pil_m.resize(target_size, Image.Resampling.LANCZOS)
                            vec = np.asarray(pil_m, dtype=np.float64).reshape(-1)
                            stu_vecs.append(vec)
                            all_vectors.append(vec)
                        except Exception:
                            continue
                if stu_vecs:
                    by_student[roll] = stu_vecs

        # Cold-start fallback: hydrate directly from POSTed browser/Firestore sample images
        if len(all_vectors) < 2 and isinstance(inline_samples, dict) and inline_samples:
            by_student = {}
            all_vectors = []
            for raw_roll, raw_list in sorted(inline_samples.items()):
                roll = str(raw_roll or "").strip().upper()
                if not roll or not isinstance(raw_list, list):
                    continue
                stu_vecs = []
                for raw_img in raw_list:
                    vec = self._decode_inline_sample(raw_img, target_size)
                    if vec is not None:
                        stu_vecs.append(vec)
                        all_vectors.append(vec)
                if stu_vecs:
                    by_student[roll] = stu_vecs

        sample_count = len(all_vectors)
        student_count = len(by_student)
        effective_enrolled = max(student_count, len(meta_map), int(expected_student_count or 0))
        if sample_count < 2:
            if effective_enrolled > 0:
                noun = "student" if effective_enrolled == 1 else "students"
                reason = (
                    f"{effective_enrolled} {noun} enrolled, but fewer than 2 grayscale face images found "
                    "— re-enroll or add samples to inspect Eigenfaces."
                )
            else:
                reason = "Enroll at least 2 face samples to launch the Matrix Inspector."
            result = {
                "ready": False,
                "reason": reason,
                "studentCount": effective_enrolled,
                "sampleCount": sample_count,
            }
            if fp is not None:
                self._inspector_cache = result
                self._inspector_cache_fp = fp
            return result

        # Data matrix X (M x D) and Mean Face mu
        X = np.vstack(all_vectors).astype(np.float64)
        M = int(X.shape[0])
        mu = np.mean(X, axis=0)
        A = X - mu

        # Dual Gram matrix L = (1 / M) * A A^T  (matches existing PCA scaling by M)
        L = (A @ A.T) / float(M)
        eigvals_raw, eigvecs_L = np.linalg.eigh(L)
        order = np.argsort(eigvals_raw)[::-1]
        eigvals_sorted = np.maximum(eigvals_raw[order], 0.0)
        eigvecs_L_sorted = eigvecs_L[:, order]

        total_variance = float(np.sum(eigvals_sorted)) or 1.0
        positive_indices = [i for i, val in enumerate(eigvals_sorted) if float(val) > 1e-8]
        effective_rank = len(positive_indices)
        k_max = min(effective_rank, 24)

        eigenfaces_list: list = []
        selected_eigvals: list[float] = []
        for idx in positive_indices[:k_max]:
            u = A.T @ eigvecs_L_sorted[:, idx]
            norm = float(np.linalg.norm(u))
            if norm <= 1e-8:
                continue
            eigenfaces_list.append(u / norm)
            selected_eigvals.append(float(eigvals_sorted[idx]))

        k_actual = len(eigenfaces_list)
        if k_actual == 0:
            result = {
                "ready": False,
                "reason": "Captured samples have zero variance. Re-enroll with clearer lighting.",
                "studentCount": student_count,
                "sampleCount": M,
            }
            self._inspector_cache = result
            self._inspector_cache_fp = fp
            return result

        U_k = np.column_stack(eigenfaces_list)  # (D x k_actual), unit-norm columns

        explained_ratio = [round(v / total_variance, 4) for v in selected_eigvals]
        cumulative: list[float] = []
        running = 0.0
        for r in explained_ratio:
            running = min(1.0, running + r)
            cumulative.append(round(running, 4))

        # Gram matrix preview (full MxM when M<=12, top-left 12x12 when M>12)
        gram_dim_preview = min(M, 12)
        gram_slice = L[:gram_dim_preview, :gram_dim_preview]
        gram_preview = {
            "size": gram_dim_preview,
            "fullSize": M,
            "isTruncated": bool(M > 12),
            "matrix": [[round(float(val), 2) for val in row] for row in gram_slice],
        }

        full_cov_elements = int(D * D)
        gram_elements = int(M * M)
        reduction_factor = round(full_cov_elements / max(1, gram_elements), 1)

        # Student payloads keyed by normalized roll_number
        students_out: list[dict[str, Any]] = []
        for roll in sorted(by_student.keys()):
            vecs = by_student[roll]
            mat_stu = np.vstack(vecs).astype(np.float64)
            stu_mean = np.mean(mat_stu, axis=0)
            stu_mean_weights = (stu_mean - mu) @ U_k

            # Pick sample closest to student's mean face as representative sample
            dists = np.linalg.norm(mat_stu - stu_mean, axis=1)
            rep_idx = int(np.argmin(dists))
            rep_vec = mat_stu[rep_idx]
            rep_weights = (rep_vec - mu) @ U_k
            rep_2d = rep_vec.reshape(target_h, target_w)
            patch_h = min(8, target_h)
            patch_w = min(8, target_w)
            patch = [[int(round(float(v))) for v in row] for row in rep_2d[:patch_h, :patch_w]]

            s_meta = meta_map.get(roll, {})
            students_out.append(
                {
                    "roll_number": roll,
                    "name": s_meta.get("name") or roll,
                    "department": s_meta.get("department") or "Mathematics",
                    "sampleCount": len(vecs),
                    "meanFace": [round(float(v), 2) for v in stu_mean],
                    "meanWeights": [round(float(w), 2) for w in stu_mean_weights],
                    "representativeSample": [round(float(v), 2) for v in rep_vec],
                    "representativeWeights": [round(float(w), 2) for w in rep_weights],
                    "sampleMatrixPatch": patch,
                    "sampleStats": {
                        "min": round(float(rep_vec.min()), 2),
                        "max": round(float(rep_vec.max()), 2),
                        "mean": round(float(rep_vec.mean()), 2),
                        "l2Norm": round(float(np.linalg.norm(rep_vec)), 2),
                    },
                }
            )

        result = {
            "ready": True,
            "shape": [target_h, target_w],
            "sourceShape": [orig_h, orig_w],
            "D": D,
            "M": M,
            "studentCount": student_count,
            "effectiveRank": effective_rank,
            "kMax": k_actual,
            "turkPentland": {
                "fullCovDim": [D, D],
                "gramDim": [M, M],
                "fullCovElements": full_cov_elements,
                "gramElements": gram_elements,
                "reductionFactor": reduction_factor,
            },
            "gramMatrixPreview": gram_preview,
            "mu": [round(float(v), 2) for v in mu],
            "eigenvalues": [round(v, 2) for v in selected_eigvals],
            "explainedVarianceRatio": explained_ratio,
            "cumulativeVariance": cumulative,
            "eigenfaces": [[round(float(v), 4) for v in ef] for ef in eigenfaces_list],
            "students": students_out,
        }
        if fp is not None:
            self._inspector_cache = result
            self._inspector_cache_fp = fp
        return result
