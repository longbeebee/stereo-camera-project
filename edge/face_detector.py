from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


Box = tuple[int, int, int, int]
Landmarks = list[tuple[int, int]]


class FaceDetector:
    def __init__(
        self,
        backend: str = "haar",
        min_face_size: int = 80,
        model_path: str | None = None,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        input_size: tuple[int, int] = (320, 320),
    ):
        self.backend = backend
        self.min_face_size = int(min_face_size)
        self.input_size = input_size

        if backend == "haar":
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(cascade_path)
            if self.detector.empty():
                raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")
        elif backend == "yunet":
            if not hasattr(cv2, "FaceDetectorYN"):
                raise RuntimeError("This OpenCV build does not include cv2.FaceDetectorYN")
            if model_path is None:
                raise ValueError("YuNet backend requires face_detection.model_path")
            model = Path(model_path)
            if not model.exists():
                raise FileNotFoundError(f"YuNet model not found: {model_path}")
            self.detector = cv2.FaceDetectorYN.create(
                str(model),
                "",
                self.input_size,
                float(score_threshold),
                float(nms_threshold),
                int(top_k),
            )
        else:
            raise ValueError(f"Unsupported face detection backend: {backend}")

    def detect_largest_detail(self, frame: np.ndarray | None) -> dict:
        if frame is None or frame.size == 0:
            return {"box": None, "confidence": None, "landmarks": []}

        if self.backend == "yunet":
            return self._detect_largest_yunet_detail(frame)

        box = self._detect_largest_haar(frame)
        return {"box": box, "confidence": None, "landmarks": []}

    def detect_largest(self, frame: np.ndarray | None) -> Box | None:
        return self.detect_largest_detail(frame)["box"]

    def _detect_largest_haar(self, frame: np.ndarray) -> Box | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
        return int(x), int(y), int(w), int(h)

    def _detect_largest_yunet_detail(self, frame: np.ndarray) -> dict:
        frame_height, frame_width = frame.shape[:2]
        input_width, input_height = self.input_size
        resized = cv2.resize(frame, (input_width, input_height))
        self.detector.setInputSize((input_width, input_height))

        _, faces = self.detector.detect(resized)
        if faces is None or len(faces) == 0:
            return {"box": None, "confidence": None, "landmarks": []}

        scale_x = frame_width / input_width
        scale_y = frame_height / input_height
        largest = max(faces, key=lambda item: float(item[2]) * float(item[3]))
        x, y, w, h = largest[:4]
        x = int(round(x * scale_x))
        y = int(round(y * scale_y))
        w = int(round(w * scale_x))
        h = int(round(h * scale_y))

        if w < self.min_face_size or h < self.min_face_size:
            return {"box": None, "confidence": None, "landmarks": []}

        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        w = max(1, min(w, frame_width - x))
        h = max(1, min(h, frame_height - y))

        landmarks = []
        for idx in range(4, 14, 2):
            landmarks.append((
                int(round(float(largest[idx]) * scale_x)),
                int(round(float(largest[idx + 1]) * scale_y)),
            ))

        return {
            "box": (x, y, w, h),
            "confidence": float(largest[14]),
            "landmarks": landmarks,
        }
