"""Face detection and explicit PCA (Eigenfaces) recognition engine.

Uses OpenCV Haar Cascades for face detection/preprocessing, NumPy for explicit
matrix algebra (mean centering, covariance matrix, eigendecomposition, subspace
projection, reconstruction, and safe `.npz` model persistence), and
scikit-learn for Euclidean/Cosine distance computation.

Mathematical pipeline (Turk & Pentland Eigenfaces)
--------------------------------------------------
1. Flatten each 100x100 grayscale face image into row vector x_i in R^D (D=10000).
2. Stack N faces into the data matrix:               X in R^{N x D}
3. Compute the mean face vector:                     mu = (1 / N) * sum_i x_i
4. Mean-center the data matrix:                      A = X - mu  (in R^{N x D})
5. Build the surrogate covariance matrix (Gram):     L = (1 / (N - 1)) * A A^T  (in R^{N x N})
   (Same non-zero eigenvalues as the full D x D covariance matrix C = (1/(N-1)) A^T A.)
6. Compute eigenvalues & eigenvectors of L:          L v_j = lambda_j v_j
   Sort descending by lambda_j, then map back to image space to form Eigenfaces:
                                                     u_j = A^T v_j / ||A^T v_j||_2
7. Keep top k orthonormal Eigenfaces in matrix V_k in R^{k x D}.
8. Project faces into the lower-dimensional subspace:
                                                     w = (x - mu) V_k^T  (in R^k)
9. Reconstruct from k Eigenfaces:                    x_hat = mu + w V_k  (in R^D)
10. Match against enrolled projections using Euclidean distance ||w - w_i||_2
    (or Cosine distance) with a threshold to reject unknown faces.
"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/tmp") if os.environ.get("VERCEL") else (BASE_DIR / "data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
DATASET_DIR = DATA_ROOT / "dataset"
MODEL_PATH = DATA_ROOT / "eigenfaces_model.npz"

IMAGE_SIZE: Tuple[int, int] = (100, 100)  # (width, height) -> 100x100 matrix
DEFAULT_THRESHOLD: float = 650.0  # Scaled L2 threshold: ||w - w_c||_2 / sqrt(k)
DEFAULT_COSINE_SIM_THRESHOLD: float = 0.55  # Minimum cosine similarity for a match
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class FaceEngine:
    """Encapsulates OpenCV face detection and explicit PCA (Eigenfaces) recognition."""

    def __init__(self, dataset_dir: Path = DATASET_DIR, model_path: Path = MODEL_PATH) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.model_path = Path(model_path)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade at {cascade_path}")

        # In-memory model matrices (populated by train() or load_model())
        self.mean_face: Optional[np.ndarray] = None  # (D,)
        self.components: Optional[np.ndarray] = None  # V_k: (k, D)
        self.explained_variance: Optional[np.ndarray] = None  # eigenvalues lambda_1..lambda_k: (k,)
        self.explained_variance_ratio: Optional[np.ndarray] = None  # lambda_j / total_variance: (k,)
        self.total_variance: float = 0.0
        self.singular_values: Optional[np.ndarray] = None  # sigma_j: (k,)
        self.projections: Optional[np.ndarray] = None  # W: (N, k)
        self.sample_roll_nos: List[str] = []
        self.sample_files: List[str] = []
        self.classes: List[str] = []
        self.threshold: float = DEFAULT_THRESHOLD

        if self.model_path.exists():
            try:
                self.load_model()
            except Exception:
                self.clear_model_state()

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        return (
            self.mean_face is not None
            and self.components is not None
            and self.projections is not None
            and len(self.sample_roll_nos) > 0
        )

    def clear_model_state(self) -> None:
        self.mean_face = None
        self.components = None
        self.explained_variance = None
        self.explained_variance_ratio = None
        self.total_variance = 0.0
        self.singular_values = None
        self.projections = None
        self.sample_roll_nos = []
        self.sample_files = []
        self.classes = []

    def student_folder(self, roll_no: str) -> Path:
        safe = self.sanitize_roll_no(roll_no)
        return self.dataset_dir / safe

    @staticmethod
    def sanitize_roll_no(roll_no: str) -> str:
        """Keep only safe path characters for student folder names."""
        cleaned = "".join(ch for ch in roll_no.strip() if ch.isalnum() or ch in ("-", "_"))
        if not cleaned:
            raise ValueError("Roll number must contain letters or numbers.")
        return cleaned

    # ------------------------------------------------------------------
    # Image encoding / decoding & Haar Cascade detection
    # ------------------------------------------------------------------

    @staticmethod
    def decode_image_bytes(data: bytes) -> np.ndarray:
        """Decode raw image bytes into a BGR OpenCV image."""
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image data.")
        return img

    @staticmethod
    def decode_base64_image(data_url: str) -> np.ndarray:
        """Strip data URL prefix, decode base64 safely, and return a valid BGR image."""
        if not data_url or not isinstance(data_url, str):
            raise ValueError("Empty image payload.")
        cleaned = re.sub(r"^data:image/[^;]+;base64,", "", data_url.strip(), flags=re.IGNORECASE)
        if "," in cleaned:
            cleaned = cleaned.split(",", 1)[1]
        cleaned = "".join(cleaned.split())
        # Restore missing base64 padding if needed
        pad = len(cleaned) % 4
        if pad:
            cleaned += "=" * (4 - pad)
        raw = base64.b64decode(cleaned)
        if not raw:
            raise ValueError("Decoded base64 image is empty.")
        return FaceEngine.decode_image_bytes(raw)

    @staticmethod
    def encode_image_base64(img: np.ndarray, ext: str = ".png") -> str:
        """Encode an OpenCV image (gray or BGR) as a base64 data URL."""
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            raise ValueError("Failed to encode image.")
        mime = "image/jpeg" if ext.lower() in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def vector_to_image(vec: np.ndarray, normalize_for_display: bool = False) -> np.ndarray:
        """Reshape a flattened D-vector back to a uint8 100x100 grayscale matrix."""
        img = vec.reshape((IMAGE_SIZE[1], IMAGE_SIZE[0])).astype(np.float64)
        if normalize_for_display:
            min_v, max_v = float(img.min()), float(img.max())
            if max_v - min_v > 1e-8:
                img = (img - min_v) / (max_v - min_v) * 255.0
            else:
                img = np.zeros_like(img)
        else:
            img = np.clip(img, 0, 255)
        return img.astype(np.uint8)

    @staticmethod
    def apply_clahe(gray_img: np.ndarray) -> np.ndarray:
        """Apply CLAHE lighting normalization (clipLimit=2.0, tileGridSize=(8, 8))."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray_img)

    @classmethod
    def normalize_face_image(cls, face_gray: np.ndarray) -> np.ndarray:
        """Resize a grayscale face crop to 100x100 and apply CLAHE lighting normalization."""
        if (face_gray.shape[1], face_gray.shape[0]) != IMAGE_SIZE:
            resized = cv2.resize(face_gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        else:
            resized = face_gray
        return cls.apply_clahe(resized)

    def detect_faces(self, bgr_img: np.ndarray, largest_only: bool = False) -> List[Tuple[int, int, int, int]]:
        """Detect frontal faces with Haar Cascade and return bounding boxes (x, y, w, h).

        Uses sensitive parameters (scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        so students seated further from the camera are still detected reliably.
        """
        if bgr_img is None or bgr_img.size == 0:
            return []
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        det_gray = self.apply_clahe(gray)
        faces = self.detector.detectMultiScale(
            det_gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(40, 40),
        )
        if len(faces) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        if largest_only:
            return [max(boxes, key=lambda f: f[2] * f[3])]
        # Sort left-to-right for stable multi-face ordering
        boxes.sort(key=lambda b: (b[0], b[1]))
        return boxes

    @classmethod
    def preprocess_face_crop(cls, gray_img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        """Cleanly crop a face ROI, resize to 100x100, and apply CLAHE normalization."""
        x, y, w, h = box
        img_h, img_w = gray_img.shape[:2]
        pad_x = int(w * 0.04)
        pad_y = int(h * 0.04)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        roi = gray_img[y1:y2, x1:x2]
        return cls.normalize_face_image(roi)

    def save_face_from_image(
        self,
        roll_no: str,
        bgr_img: np.ndarray,
        allow_full_image_fallback: bool = False,
    ) -> Dict[str, Any]:
        """Detect the largest face, apply 100x100 CLAHE pipeline, and save PNG."""
        folder = self.student_folder(roll_no)
        folder.mkdir(parents=True, exist_ok=True)

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        boxes = self.detect_faces(bgr_img, largest_only=True)
        used_fallback = False

        if boxes:
            face_img = self.preprocess_face_crop(gray, boxes[0])
        elif allow_full_image_fallback:
            face_img = self.normalize_face_image(gray)
            used_fallback = True
        else:
            return {"saved": False, "reason": "No face detected in image."}

        existing_indices = []
        for p in folder.iterdir():
            if p.suffix.lower() in ALLOWED_EXTENSIONS and p.stem.startswith("face_"):
                try:
                    existing_indices.append(int(p.stem.split("_", 1)[1]))
                except ValueError:
                    pass
        next_idx = max(existing_indices, default=0) + 1
        out_path = folder / f"face_{next_idx:03d}.png"
        cv2.imwrite(str(out_path), face_img)

        return {
            "saved": True,
            "filename": out_path.name,
            "used_fallback": used_fallback,
            "matrix_shape": list(face_img.shape),
            "preview": self.encode_image_base64(face_img),
        }

    def list_student_images(self, roll_no: str) -> List[Path]:
        folder = self.student_folder(roll_no)
        if not folder.exists():
            return []
        return [
            p for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    def count_student_images(self, roll_no: str) -> int:
        return len(self.list_student_images(roll_no))

    # ------------------------------------------------------------------
    # Dataset Loading & Explicit Covariance-Based PCA (Eigenfaces)
    # ------------------------------------------------------------------

    def load_dataset_matrix(self) -> Tuple[np.ndarray, List[str], List[str]]:
        """Flatten every saved 100x100 grayscale image and stack into matrix X (N x D)."""
        vectors: List[np.ndarray] = []
        labels: List[str] = []
        files: List[str] = []

        if not self.dataset_dir.exists():
            return np.empty((0, IMAGE_SIZE[0] * IMAGE_SIZE[1]), dtype=np.float64), [], []

        for student_dir in sorted(self.dataset_dir.iterdir()):
            if not student_dir.is_dir():
                continue
            roll_no = student_dir.name
            for img_path in sorted(student_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if (img.shape[1], img.shape[0]) != IMAGE_SIZE:
                    img = self.normalize_face_image(img)
                vectors.append(img.astype(np.float64).flatten())
                labels.append(roll_no)
                files.append(f"{roll_no}/{img_path.name}")

        if not vectors:
            return np.empty((0, IMAGE_SIZE[0] * IMAGE_SIZE[1]), dtype=np.float64), [], []
        return np.vstack(vectors), labels, files

    def train(self, n_components: Optional[int] = None, threshold: float = DEFAULT_THRESHOLD) -> Dict[str, Any]:
        """Compute mean face, surrogate covariance matrix, eigenvalues, Eigenfaces, and projections."""
        t0 = time.perf_counter()
        X, labels, files = self.load_dataset_matrix()
        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError(
                "At least 2 face images are required to train PCA (Eigenfaces). "
                "Enroll students and capture face snapshots first."
            )

        # Step 1: Mean face vector mu = (1/N) * sum(x_i)
        mean_face = np.mean(X, axis=0)  # (D,)

        # Step 2: Mean-centered data matrix A = X - mu
        A = X - mean_face[np.newaxis, :]  # (N, D)

        # Step 3: Surrogate covariance matrix L = (1 / (N - 1)) * A @ A^T  (N x N)
        # Mathematically shares all non-zero eigenvalues with full covariance C = (1/(N-1)) A^T @ A (D x D).
        denom = float(n_samples - 1)
        cov_surrogate = (A @ A.T) / denom  # (N, N)

        # Step 4: Eigendecomposition of symmetric covariance matrix L
        eigvals, eigvecs = np.linalg.eigh(cov_surrogate)

        # Sort eigenvalues & eigenvectors descending
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        total_var = float(np.sum(eigvals))
        if total_var <= 1e-12:
            raise ValueError("All face images appear identical (zero variance). Capture varied photos.")

        # Step 5: Map eigenvectors of L into full D-dimensional image space -> Eigenfaces
        # u_j = A^T @ v_j, normalized to unit length ||u_j||_2 = 1
        max_components = min(n_samples - 1, n_features)
        if n_components is None or int(n_components) <= 0:
            target_k = min(max_components, 25)
        else:
            target_k = max(1, min(int(n_components), max_components))

        eigenfaces_list: List[np.ndarray] = []
        kept_vals: List[float] = []
        for idx in range(n_samples):
            if len(eigenfaces_list) >= target_k:
                break
            lam = float(eigvals[idx])
            if lam <= 1e-10:
                continue
            v_j = eigvecs[:, idx]  # (N,)
            u_j = A.T @ v_j  # (D,)
            norm = float(np.linalg.norm(u_j))
            if norm <= 1e-10:
                continue
            eigenfaces_list.append(u_j / norm)
            kept_vals.append(lam)

        if not eigenfaces_list:
            raise ValueError("Could not extract valid Eigenfaces from the dataset.")

        V_k = np.vstack(eigenfaces_list).astype(np.float64)  # (k, D)
        kept_eigvals = np.array(kept_vals, dtype=np.float64)  # (k,)
        k = int(V_k.shape[0])

        ratios = kept_eigvals / total_var
        singular_vals = np.sqrt(np.maximum(0.0, kept_eigvals * denom))

        # Step 6: Project every centered training face into the k-dimensional eigenspace
        projections = A @ V_k.T  # (N, k)

        self.mean_face = mean_face.astype(np.float64)
        self.components = V_k
        self.explained_variance = kept_eigvals
        self.explained_variance_ratio = ratios
        self.total_variance = total_var
        self.singular_values = singular_vals
        self.projections = projections.astype(np.float64)
        self.sample_roll_nos = list(labels)
        self.sample_files = list(files)
        self.classes = sorted(set(labels))
        self.threshold = float(threshold)

        self.save_model()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        variance_retained = float(np.sum(ratios) * 100.0)

        top_eigenvalues = [
            {
                "index": i + 1,
                "label": f"λ{i + 1}",
                "value": round(float(kept_eigvals[i]), 2),
                "variance_pct": round(float(ratios[i] * 100.0), 2),
            }
            for i in range(min(8, k))
        ]

        return {
            "num_samples": n_samples,
            "num_features": n_features,
            "num_students": len(self.classes),
            "n_components": k,
            "max_components": max_components,
            "variance_retained": round(variance_retained, 2),
            "threshold": round(self.threshold, 2),
            "training_time_ms": round(elapsed_ms, 2),
            "top_eigenvalues": top_eigenvalues,
            "shapes": {
                "image_matrix": [IMAGE_SIZE[1], IMAGE_SIZE[0]],
                "data_matrix_X": [n_samples, n_features],
                "mean_vector_mu": [n_features],
                "centered_matrix_A": [n_samples, n_features],
                "surrogate_covariance_L": [n_samples, n_samples],
                "full_covariance_C": [n_features, n_features],
                "eigenfaces_Vk": [k, n_features],
                "projections_W": [n_samples, k],
            },
        }

    def save_model(self) -> None:
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(self.model_path),
            mean_face=self.mean_face,
            components=self.components,
            explained_variance=self.explained_variance,
            explained_variance_ratio=self.explained_variance_ratio,
            total_variance=np.array([self.total_variance], dtype=np.float64),
            singular_values=self.singular_values,
            projections=self.projections,
            sample_roll_nos=np.array(self.sample_roll_nos, dtype=str),
            sample_files=np.array(self.sample_files, dtype=str),
            classes=np.array(self.classes, dtype=str),
            threshold=np.array([self.threshold], dtype=np.float64),
        )

    def load_model(self) -> None:
        data = np.load(str(self.model_path), allow_pickle=False)
        self.mean_face = data["mean_face"].astype(np.float64)
        self.components = data["components"].astype(np.float64)
        self.explained_variance = data["explained_variance"].astype(np.float64)
        self.explained_variance_ratio = data["explained_variance_ratio"].astype(np.float64)
        if "total_variance" in data:
            self.total_variance = float(data["total_variance"][0])
        else:
            self.total_variance = float(np.sum(self.explained_variance))
        self.singular_values = data["singular_values"].astype(np.float64)
        self.projections = data["projections"].astype(np.float64)
        self.sample_roll_nos = [str(x) for x in data["sample_roll_nos"].tolist()]
        self.sample_files = [str(x) for x in data["sample_files"].tolist()]
        self.classes = [str(x) for x in data["classes"].tolist()]
        self.threshold = float(data["threshold"][0])

    def set_threshold(self, threshold: float) -> float:
        self.threshold = max(0.05, float(threshold))
        if self.is_trained:
            self.save_model()
        return self.threshold

    def get_top_eigenvalues(self, limit: int = 8) -> List[Dict[str, Any]]:
        if not self.is_trained:
            return []
        count = min(limit, int(self.explained_variance.shape[0]))
        return [
            {
                "index": i + 1,
                "label": f"λ{i + 1}",
                "value": round(float(self.explained_variance[i]), 2),
                "variance_pct": round(float(self.explained_variance_ratio[i] * 100.0), 2),
            }
            for i in range(count)
        ]

    # ------------------------------------------------------------------
    # Recognition & Math Breakdown
    # ------------------------------------------------------------------

    @staticmethod
    def _distance_to_confidence(distance: float, threshold: float, metric: str) -> float:
        """Convert similarity/distance to an intuitive 0-100% confidence score."""
        if metric == "cosine":
            # distance is cosine distance (1 - cos_sim)
            sim = max(0.0, min(1.0, 1.0 - distance))
            return round(sim * 100.0, 2)
        if threshold <= 0:
            return 0.0
        ratio = distance / (threshold * 1.6)
        score = max(0.0, min(100.0, (1.0 - ratio) * 100.0))
        return round(score, 2)

    def recognize_image(
        self,
        bgr_img: np.ndarray,
        metric: str = "cosine",
        student_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Detect and recognize ALL faces in a frame using automatic internal thresholds."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet. Click Train Model first.")

        metric_key = "euclidean" if metric.lower() == "euclidean" else "cosine"
        if metric_key == "cosine":
            active_threshold = DEFAULT_COSINE_SIM_THRESHOLD  # min similarity
        else:
            active_threshold = float(self.threshold)  # max scaled L2 distance

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        # Multi-face detection: keep EVERY detected face in the frame
        boxes = self.detect_faces(bgr_img, largest_only=False)
        annotated = bgr_img.copy()
        results: List[Dict[str, Any]] = []
        detections: List[Dict[str, Any]] = []

        n_samples = len(self.sample_roll_nos)
        n_features = int(self.mean_face.shape[0])
        k_components = int(self.components.shape[0])
        k_scale = float(np.sqrt(max(1, k_components)))
        top_eigs = self.get_top_eigenvalues(limit=8)
        mean_face_preview = self.encode_image_base64(
            self.vector_to_image(self.mean_face, normalize_for_display=False)
        )

        # Build per-student mean projection (centroid) matrix
        unique_rolls = sorted(set(self.sample_roll_nos))
        centroids = []
        for roll in unique_rolls:
            idxs = [i for i, r in enumerate(self.sample_roll_nos) if r == roll]
            centroids.append(np.mean(self.projections[idxs], axis=0))
        centroid_matrix = np.vstack(centroids)  # (C, k)

        if not boxes:
            return {
                "status": "no_face",
                "message": "No face detected — move closer and face the camera directly",
                "best_match": None,
                "box": None,
                "score": None,
                "similarity": None,
                "faces_detected": 0,
                "metric": metric_key,
                "threshold": round(active_threshold, 4),
                "top_eigenvalues": top_eigs,
                "detections": [],
                "results": [],
                "annotated_image": self.encode_image_base64(annotated, ext=".jpg"),
            }

        for box in boxes:
            x, y, w, h = box
            face_img = self.preprocess_face_crop(gray, box)  # 100x100 CLAHE grayscale matrix
            x_vec = face_img.astype(np.float64).flatten()  # (10000,)
            centered = x_vec - self.mean_face

            # Project into lower-dimensional eigenspace: w = (x - mu) @ V_k^T
            proj = centered @ self.components.T  # (k,)

            # Reconstruct Eigenface approximation: x_hat = mu + w @ V_k
            reconstructed_vec = self.mean_face + proj @ self.components
            recon_error = float(np.linalg.norm(x_vec - reconstructed_vec))
            recon_mse = float(np.mean((x_vec - reconstructed_vec) ** 2))
            recon_img = self.vector_to_image(reconstructed_vec, normalize_for_display=False)

            # Compare against per-student centroids using scikit-learn
            proj_2d = proj.reshape(1, -1)
            raw_l2_dists = euclidean_distances(centroid_matrix, proj_2d).ravel()
            scaled_l2_dists = raw_l2_dists / k_scale
            cos_dists = np.clip(cosine_distances(centroid_matrix, proj_2d).ravel(), 0.0, 2.0)
            cos_sims = 1.0 - cos_dists

            ranked_entries = []
            for idx, roll in enumerate(unique_rolls):
                c_sim = float(cos_sims[idx])
                c_dist = float(cos_dists[idx])
                raw_d = float(raw_l2_dists[idx])
                scaled_d = float(scaled_l2_dists[idx])
                ranked_entries.append((roll, {
                    "cosine_similarity": c_sim,
                    "cosine_distance": c_dist,
                    "euclidean_distance": raw_d,
                    "scaled_l2_distance": scaled_d,
                    "distance": c_dist if metric_key == "cosine" else scaled_d,
                }))

            if metric_key == "cosine":
                ranked = sorted(ranked_entries, key=lambda kv: kv[1]["cosine_similarity"], reverse=True)
                best_roll, best_stats = ranked[0]
                matched = best_stats["cosine_similarity"] >= active_threshold
                primary_score = round(best_stats["cosine_similarity"], 4)
            else:
                ranked = sorted(ranked_entries, key=lambda kv: kv[1]["scaled_l2_distance"])
                best_roll, best_stats = ranked[0]
                matched = best_stats["scaled_l2_distance"] <= active_threshold
                primary_score = round(best_stats["scaled_l2_distance"], 2)

            confidence = self._distance_to_confidence(best_stats["distance"], active_threshold, metric_key)
            student_info = (student_lookup or {}).get(best_roll) if matched else None
            display_name = (
                student_info["name"] if (matched and student_info) else (best_roll if matched else "Unknown")
            )
            face_status = "recognized" if matched else "unknown"
            label_text = (
                f"{display_name} ({primary_score:.2f})" if matched else f"Unknown ({primary_score:.2f})"
            )
            box_color = (22, 163, 74) if matched else (220, 38, 38)  # BGR

            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
            label_y = max(24, y - 10)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            cv2.rectangle(annotated, (x, label_y - th - 8), (x + tw + 10, label_y + 4), box_color, -1)
            cv2.putText(
                annotated,
                label_text,
                (x + 5, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            top_candidates = []
            for r_roll, stats in ranked[:3]:
                info = (student_lookup or {}).get(r_roll)
                top_candidates.append({
                    "roll_no": r_roll,
                    "name": info["name"] if info else r_roll,
                    "distance": round(stats["distance"], 4),
                    "euclidean_distance": round(stats["euclidean_distance"], 2),
                    "scaled_l2_distance": round(stats["scaled_l2_distance"], 2),
                    "cosine_similarity": round(stats["cosine_similarity"], 4),
                    "confidence": self._distance_to_confidence(stats["distance"], active_threshold, metric_key),
                })

            detections.append({
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "name": display_name if matched else "Unknown",
                "roll_number": best_roll if matched else None,
                "status": face_status,
                "distance": round(best_stats["distance"], 4),
            })

            results.append({
                "status": face_status,
                "box": {"x": x, "y": y, "w": w, "h": h},
                "matched": bool(matched),
                "roll_no": best_roll if matched else None,
                "best_match": display_name if matched else None,
                "student": student_info if matched else None,
                "score": primary_score,
                "distance": round(best_stats["distance"], 4),
                "euclidean_distance": round(best_stats["euclidean_distance"], 2),
                "scaled_l2_distance": round(best_stats["scaled_l2_distance"], 2),
                "cosine_similarity": round(best_stats["cosine_similarity"], 4),
                "confidence": confidence,
                "metric": metric_key,
                "threshold": round(active_threshold, 4),
                "reconstruction_l2_error": round(recon_error, 2),
                "reconstruction_mse": round(recon_mse, 2),
                "input_face_preview": self.encode_image_base64(face_img),
                "mean_face_preview": mean_face_preview,
                "reconstructed_face_preview": self.encode_image_base64(recon_img),
                "weights_preview": [round(float(v), 2) for v in proj[:8]],
                "matrix_dims": {
                    "image_matrix": [int(face_img.shape[0]), int(face_img.shape[1])],
                    "flattened_vector": [1, n_features],
                    "data_matrix_X": [n_samples, n_features],
                    "surrogate_covariance_L": [n_samples, n_samples],
                    "full_covariance_C": [n_features, n_features],
                    "eigenfaces_Vk": [k_components, n_features],
                    "projection_vector_w": [1, k_components],
                },
                "top_candidates": top_candidates,
            })

        recognized_names = [r["best_match"] for r in results if r["matched"] and r["best_match"]]
        primary = results[0]
        if recognized_names:
            status = "recognized"
            unique_names = list(dict.fromkeys(recognized_names))
            if len(results) == 1:
                message = f"Recognized: {unique_names[0]} (score: {primary['score']:.2f})"
            else:
                message = f"Recognized {len(recognized_names)} of {len(results)} face(s): {', '.join(unique_names)}"
        else:
            status = "unknown"
            message = (
                f"Unknown face (score: {primary['score']:.2f})"
                if len(results) == 1
                else f"Detected {len(results)} unknown face(s)"
            )

        return {
            "status": status,
            "message": message,
            "best_match": recognized_names[0] if recognized_names else None,
            "box": primary["box"],
            "score": primary["score"],
            "similarity": primary["cosine_similarity"],
            "faces_detected": len(results),
            "metric": metric_key,
            "threshold": round(active_threshold, 4),
            "top_eigenvalues": top_eigs,
            "detections": detections,
            "results": results,
            "annotated_image": self.encode_image_base64(annotated, ext=".jpg"),
        }

    # ------------------------------------------------------------------
    # Math Lab Visualizations
    # ------------------------------------------------------------------

    def get_math_summary(self, max_eigenfaces: int = 12) -> Dict[str, Any]:
        """Return mean face, Eigenfaces, eigenvalues, variance ratios, and 2D PCA projections."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet. Click Train Model first.")

        k_total = int(self.components.shape[0])
        num_eig = min(k_total, max_eigenfaces)

        mean_img = self.vector_to_image(self.mean_face, normalize_for_display=False)
        eigenfaces = [
            {
                "index": i + 1,
                "label": f"u{i + 1}",
                "explained_variance": round(float(self.explained_variance[i]), 2),
                "variance_ratio_pct": round(float(self.explained_variance_ratio[i] * 100.0), 2),
                "singular_value": round(float(self.singular_values[i]), 2),
                "image": self.encode_image_base64(
                    self.vector_to_image(self.components[i], normalize_for_display=True)
                ),
            }
            for i in range(num_eig)
        ]

        ratios = [round(float(r * 100.0), 3) for r in self.explained_variance_ratio]
        cumulative = []
        running = 0.0
        for r in ratios:
            running += r
            cumulative.append(round(min(100.0, running), 3))

        points = []
        for idx, roll in enumerate(self.sample_roll_nos):
            pc1 = float(self.projections[idx, 0])
            pc2 = float(self.projections[idx, 1]) if k_total >= 2 else 0.0
            points.append({
                "roll_no": roll,
                "file": self.sample_files[idx],
                "pc1": round(pc1, 2),
                "pc2": round(pc2, 2),
            })

        n_samples = len(self.sample_roll_nos)
        n_features = int(self.mean_face.shape[0])
        return {
            "num_samples": n_samples,
            "num_features": n_features,
            "image_size": list(IMAGE_SIZE),
            "covariance_shape": [n_samples, n_samples],
            "full_covariance_shape": [n_features, n_features],
            "n_components": k_total,
            "num_classes": len(self.classes),
            "classes": self.classes,
            "threshold": round(self.threshold, 2),
            "total_variance_pct": round(float(np.sum(self.explained_variance_ratio) * 100.0), 2),
            "top_eigenvalues": self.get_top_eigenvalues(limit=8),
            "mean_face_image": self.encode_image_base64(mean_img),
            "eigenfaces": eigenfaces,
            "variance_ratio_pct": ratios,
            "cumulative_variance_pct": cumulative,
            "singular_values": [round(float(s), 2) for s in self.singular_values],
            "projection_points": points,
            "sample_files": self.sample_files,
        }

    def reconstruct_sample(self, sample_file: str, k_components: int) -> Dict[str, Any]:
        """Reconstruct a dataset face image using only the first ``k_components`` Eigenfaces."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet.")

        target = (self.dataset_dir / sample_file).resolve()
        if not str(target).startswith(str(self.dataset_dir.resolve())) or not target.is_file():
            raise ValueError("Sample image not found.")

        img = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Failed to read sample image.")
        if (img.shape[1], img.shape[0]) != IMAGE_SIZE:
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

        max_k = int(self.components.shape[0])
        k = max(1, min(int(k_components), max_k))

        x_vec = img.astype(np.float64).flatten()
        centered = x_vec - self.mean_face
        comps_k = self.components[:k]
        weights = centered @ comps_k.T
        recon_vec = self.mean_face + weights @ comps_k
        recon_img = self.vector_to_image(recon_vec, normalize_for_display=False)

        l2_err = float(np.linalg.norm(x_vec - recon_vec))
        mse = float(np.mean((x_vec - recon_vec) ** 2))
        x_norm = float(np.linalg.norm(x_vec)) or 1.0
        rel_err_pct = (l2_err / x_norm) * 100.0
        var_pct = float(np.sum(self.explained_variance_ratio[:k]) * 100.0)

        return {
            "sample_file": sample_file,
            "k": k,
            "max_k": max_k,
            "variance_retained_pct": round(var_pct, 2),
            "mse": round(mse, 2),
            "l2_error": round(l2_err, 2),
            "relative_error_pct": round(rel_err_pct, 2),
            "original_image": self.encode_image_base64(img),
            "reconstructed_image": self.encode_image_base64(recon_img),
            "mean_face_image": self.encode_image_base64(self.vector_to_image(self.mean_face)),
            "weights_preview": [round(float(w), 2) for w in weights[:10]],
        }
