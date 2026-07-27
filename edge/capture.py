from __future__ import annotations

import cv2
import numpy as np

from edge.utils import now_ms


class VideoSource:
    def __init__(self, source, width: int, height: int, fps: int):
        self.source = source
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video source: {source!r}")

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        success, frame = self.capture.read()
        if not success or frame is None:
            return False, None, now_ms()
        return True, frame, now_ms()

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
