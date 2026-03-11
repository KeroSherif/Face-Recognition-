"""Face detection and attribute analysis (age, gender, emotion)."""

import time
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

from engine.recognition import FaceRecognitionEngine
from gui.theme import CV_OVERLAY_COLOR

# Additional sci-fi colours (BGR)
_CYAN    = (255, 229, 0)      # bright cyan
_CYAN_DIM = (180, 140, 0)     # dimmer cyan for subtle elements
_WHITE   = (245, 237, 232)    # off-white for text


class FaceAnalyzer:
    """Detects faces with Haar Cascade and analyses attributes via DeepFace."""

    def __init__(self, cascade_path: Path, engine: FaceRecognitionEngine):
        self.cascade = cv2.CascadeClassifier(str(cascade_path))
        self.engine = engine

    # ── main entry point ─────────────────────────────────────────────

    def analyze(
        self,
        small_frame: np.ndarray,
        frame_index: int,
        *,
        show_recognition: bool = True,
        show_age: bool = True,
        show_gender: bool = True,
        show_emotion: bool = True,
        recognize_every: int = 8,
        threshold: float = 0.36,
    ) -> list[tuple[int, int, int, int, list[str]]]:
        """Return a list of (x, y, w, h, label_lines) for each detected face."""
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40),
        )

        actions = []
        if show_age:
            actions.append("age")
        if show_gender:
            actions.append("gender")
        if show_emotion:
            actions.append("emotion")

        annotations: list[tuple[int, int, int, int, list[str]]] = []

        for (x, y, w, h) in faces:
            roi = small_frame[y: y + h, x: x + w]
            lines: list[str] = []

            if show_recognition and (frame_index % recognize_every == 0):
                lines.append(self.engine.match(roi, threshold))

            if actions:
                try:
                    result = DeepFace.analyze(
                        img_path=roi,
                        actions=actions,
                        detector_backend="opencv",
                        enforce_detection=False,
                    )
                    if isinstance(result, list):
                        result = result[0]
                    if show_gender and "gender" in result:
                        lines.append(max(result["gender"], key=result["gender"].get))
                    if show_age and "age" in result:
                        lines.append(f"Age: {result['age']}")
                    if show_emotion and "dominant_emotion" in result:
                        lines.append(result["dominant_emotion"])
                except Exception:
                    pass

            annotations.append((x, y, w, h, lines))

        return annotations

    # ── drawing ──────────────────────────────────────────────────────

    @staticmethod
    def draw(frame: np.ndarray, annotations, scale: float):
        """Draw sci-fi style bounding boxes with corners, scan line, and labels."""
        inv = 1.0 / scale
        h_frame, w_frame = frame.shape[:2]

        # Scan-line position cycles through each face box
        scan_t = time.perf_counter() % 1.5  # 1.5 s cycle
        scan_ratio = scan_t / 1.5

        for (x, y, w, h, lines) in annotations:
            x1 = int(x * inv)
            y1 = int(y * inv)
            w1 = int(w * inv)
            h1 = int(h * inv)
            x2, y2 = x1 + w1, y1 + h1

            # Clamp to frame bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w_frame - 1, x2)
            y2 = min(h_frame - 1, y2)

            corner_len = max(12, min(w1, h1) // 4)
            thickness = 2

            # ── Corner brackets ──
            # Top-left
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), _CYAN, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), _CYAN, thickness, cv2.LINE_AA)
            # Top-right
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), _CYAN, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), _CYAN, thickness, cv2.LINE_AA)
            # Bottom-left
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), _CYAN, thickness, cv2.LINE_AA)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), _CYAN, thickness, cv2.LINE_AA)
            # Bottom-right
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), _CYAN, thickness, cv2.LINE_AA)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), _CYAN, thickness, cv2.LINE_AA)

            # ── Thin connecting edges (dim) ──
            cv2.rectangle(frame, (x1, y1), (x2, y2), _CYAN_DIM, 1, cv2.LINE_AA)

            # ── Scan line (horizontal sweep top→bottom) ──
            scan_y = int(y1 + (y2 - y1) * scan_ratio)
            scan_y = max(y1, min(y2, scan_y))
            overlay = frame.copy()
            cv2.line(overlay, (x1, scan_y), (x2, scan_y), _CYAN, 1, cv2.LINE_AA)
            # Subtle glow band (3px)
            for dy in (-1, 1):
                sy = scan_y + dy
                if y1 <= sy <= y2:
                    cv2.line(overlay, (x1, sy), (x2, sy), _CYAN_DIM, 1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            # ── Small crosshair at center ──
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            ch_size = 6
            cv2.line(frame, (cx - ch_size, cy), (cx + ch_size, cy), _CYAN_DIM, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - ch_size), (cx, cy + ch_size), _CYAN_DIM, 1, cv2.LINE_AA)

            # ── Label background + text ──
            if lines:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                line_h = 22
                max_tw = 0
                for text in lines:
                    (tw, _), _ = cv2.getTextSize(text, font, font_scale, 1)
                    max_tw = max(max_tw, tw)

                label_w = max_tw + 16
                label_h = len(lines) * line_h + 8
                lx = x1
                ly = y1 - label_h - 4
                if ly < 0:
                    ly = y2 + 4

                # Semi-transparent dark background
                overlay2 = frame.copy()
                cv2.rectangle(overlay2, (lx, ly), (lx + label_w, ly + label_h),
                              (12, 18, 8), cv2.FILLED)
                cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

                # Accent bar on the left
                cv2.line(frame, (lx, ly), (lx, ly + label_h), _CYAN, 2, cv2.LINE_AA)

                # Text lines
                text_y = ly + line_h
                for text in lines:
                    cv2.putText(frame, text, (lx + 8, text_y),
                                font, font_scale, _WHITE, 1, cv2.LINE_AA)
                    text_y += line_h
