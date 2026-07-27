from __future__ import annotations

import cv2
import numpy as np

from edge.face_detector import Box
from edge.utils import clamp


def crop_roi(frame: np.ndarray, box: Box | None) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    if box is None:
        return frame

    x, y, w, h = box
    height, width = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x1 >= x2 or y1 >= y2:
        return np.empty((0, 0, 3), dtype=frame.dtype)
    return frame[y1:y2, x1:x2]


def calc_sharpness(frame: np.ndarray, box: Box | None) -> float:
    roi = crop_roi(frame, box)
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def calc_brightness(frame: np.ndarray, box: Box | None) -> float:
    roi = crop_roi(frame, box)
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def calc_brightness_score(brightness: float, min_brightness: float, max_brightness: float) -> float:
    if brightness <= 0:
        return 0.0
    if min_brightness <= brightness <= max_brightness:
        return 1.0
    if brightness < min_brightness:
        return clamp(brightness / max(min_brightness, 1.0))
    return clamp((255.0 - brightness) / max(255.0 - max_brightness, 1.0))


def calc_face_size_score(box: Box | None, frame_shape, target_ratio: float) -> float:
    if box is None:
        return 0.0
    _, _, w, h = box
    frame_height, frame_width = frame_shape[:2]
    frame_area = max(frame_width * frame_height, 1)
    ratio = (w * h) / frame_area
    return clamp(ratio / max(target_ratio, 1e-6))


def calc_rgb_quality(frame: np.ndarray, box: Box | None, config: dict) -> dict:
    if box is None:
        return {
            "sharpness": 0.0,
            "brightness": 0.0,
            "face_size_score": 0.0,
            "sharpness_score": 0.0,
            "brightness_score": 0.0,
            "rgb_quality": 0.0,
        }

    sharpness = calc_sharpness(frame, box)
    brightness = calc_brightness(frame, box)
    sharpness_score = clamp(sharpness / max(float(config.get("sharpness_reference", 150.0)), 1.0))
    brightness_score = calc_brightness_score(
        brightness,
        float(config.get("min_brightness", 50)),
        float(config.get("max_brightness", 210)),
    )
    face_size_score = calc_face_size_score(
        box,
        frame.shape,
        float(config.get("target_face_area_ratio", 0.05)),
    )
    rgb_quality = (0.40 * sharpness_score) + (0.35 * brightness_score) + (0.25 * face_size_score)

    return {
        "sharpness": sharpness,
        "brightness": brightness,
        "face_size_score": face_size_score,
        "sharpness_score": sharpness_score,
        "brightness_score": brightness_score,
        "rgb_quality": clamp(rgb_quality),
    }
