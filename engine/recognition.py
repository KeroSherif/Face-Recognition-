"""Face recognition engine: loads known face embeddings and matches queries."""

from pathlib import Path

import numpy as np
from deepface import DeepFace


class FaceRecognitionEngine:
    """Manages known-face embeddings and performs identity matching."""

    MODEL_NAME = "VGG-Face"
    DETECTOR   = "opencv"

    def __init__(self, known_faces_dir: Path):
        self.known_dir = known_faces_dir
        self.known_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings: dict[str, np.ndarray] = {}

    # ── public API ───────────────────────────────────────────────────

    def load_embeddings(self, force: bool = False):
        """Compute and cache embeddings for every image in known_faces_dir."""
        if self.embeddings and not force:
            return

        self.embeddings = {}
        for img_path in self._image_files():
            try:
                reps = DeepFace.represent(
                    img_path=str(img_path),
                    model_name=self.MODEL_NAME,
                    detector_backend=self.DETECTOR,
                    enforce_detection=False,
                )
                if reps:
                    emb = np.array(reps[0]["embedding"], dtype=np.float32)
                    self.embeddings[img_path.stem] = emb
            except Exception:
                continue

    def match(self, face_bgr: np.ndarray, threshold: float = 0.36) -> str:
        """Return the name of the best-matching known face, or 'Unknown'."""
        if not self.embeddings:
            return "Unknown"

        try:
            reps = DeepFace.represent(
                img_path=face_bgr,
                model_name=self.MODEL_NAME,
                detector_backend=self.DETECTOR,
                enforce_detection=False,
            )
            if not reps:
                return "Unknown"

            query = np.array(reps[0]["embedding"], dtype=np.float32)
            best_name = "Unknown"
            best_dist = 10.0

            for name, emb in self.embeddings.items():
                dist = self._cosine_distance(query, emb)
                if dist < best_dist:
                    best_dist = dist
                    best_name = name

            return best_name if best_dist <= threshold else "Unknown"
        except Exception:
            return "Unknown"

    def known_count(self) -> int:
        """Return number of image files in the known-faces directory."""
        return len(list(self._image_files()))

    # ── internals ────────────────────────────────────────────────────

    def _image_files(self):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            yield from self.known_dir.glob(ext)

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return 1.0 - float(np.dot(a, b) / denom)
