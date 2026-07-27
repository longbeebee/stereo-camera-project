from __future__ import annotations

import cv2
import numpy as np


def create_fake_ir(rgb_frame: np.ndarray) -> np.ndarray:
    if rgb_frame is None or rgb_frame.size == 0:
        raise ValueError("rgb_frame must be a non-empty image")

    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
