from __future__ import annotations

import math

import cv2
import numpy as np

from edge.face_detector import Box
from edge.quality import calc_brightness, calc_brightness_score, crop_roi
from edge.utils import clamp


def _center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + (w / 2.0), y + (h / 2.0)


def calc_box_alignment_score(rgb_box: Box | None, ir_box: Box | None, max_distance_px: float) -> float:
    if rgb_box is None or ir_box is None:
        return 0.0
    rgb_center = _center(rgb_box)
    ir_center = _center(ir_box)
    distance = math.dist(rgb_center, ir_center)
    return clamp(1.0 - (distance / max(max_distance_px, 1.0)))


def calc_ir_texture_score(ir_frame: np.ndarray, ir_box: Box | None, texture_reference: float) -> float:
    roi = crop_roi(ir_frame, ir_box)
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    texture = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return clamp(texture / max(texture_reference, 1.0))


def calc_ir_liveness(ir_frame: np.ndarray, rgb_box: Box | None, ir_box: Box | None, config: dict) -> dict:
    if ir_box is None:
        return {
            "alignment_score": 0.0,
            "texture_score": 0.0,
            "brightness_score": 0.0,
            "ir_liveness": 0.0,
        }

    alignment_score = calc_box_alignment_score(
        rgb_box,
        ir_box,
        float(config.get("max_alignment_distance_px", 120.0)),
    )
    texture_score = calc_ir_texture_score(
        ir_frame,
        ir_box,
        float(config.get("texture_reference", 35.0)),
    )
    brightness = calc_brightness(ir_frame, ir_box)
    brightness_score = calc_brightness_score(
        brightness,
        float(config.get("min_brightness", 40)),
        float(config.get("max_brightness", 220)),
    )
    ir_liveness = (0.45 * alignment_score) + (0.35 * texture_score) + (0.20 * brightness_score)

    return {
        "alignment_score": alignment_score,
        "texture_score": texture_score,
        "brightness_score": brightness_score,
        "ir_liveness": clamp(ir_liveness),
    }
