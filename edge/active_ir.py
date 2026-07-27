from __future__ import annotations

import cv2
import numpy as np

from edge.face_detector import Box
from edge.liveness import calc_box_alignment_score, calc_ir_texture_score
from edge.quality import calc_brightness, calc_brightness_score, crop_roi
from edge.utils import clamp


def make_fake_active_ir_pair(rgb_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simulate LED-off and LED-on IR frames from RGB for laptop development."""
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    ir_on_gray = cv2.GaussianBlur(enhanced, (3, 3), 0)
    ir_off_gray = cv2.convertScaleAbs(ir_on_gray, alpha=0.55, beta=-8)
    return cv2.cvtColor(ir_off_gray, cv2.COLOR_GRAY2BGR), cv2.cvtColor(ir_on_gray, cv2.COLOR_GRAY2BGR)


def calc_ir_delta_score(
    ir_off_frame: np.ndarray,
    ir_on_frame: np.ndarray,
    box: Box | None,
    min_delta: float,
    target_delta: float,
) -> tuple[float, float]:
    if box is None:
        return 0.0, 0.0

    off_roi = crop_roi(ir_off_frame, box)
    on_roi = crop_roi(ir_on_frame, box)
    if off_roi.size == 0 or on_roi.size == 0:
        return 0.0, 0.0

    off_gray = cv2.cvtColor(off_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    on_gray = cv2.cvtColor(on_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    delta = np.maximum(on_gray - off_gray, 0.0)
    mean_delta = float(delta.mean())
    score = clamp((mean_delta - min_delta) / max(target_delta - min_delta, 1.0))
    return mean_delta, score


def calc_active_ir_liveness(
    ir_off_frame: np.ndarray,
    ir_on_frame: np.ndarray,
    rgb_box: Box | None,
    ir_box: Box | None,
    config: dict,
) -> dict:
    roi_box = ir_box or rgb_box
    if roi_box is None:
        return {
            "alignment_score": 0.0,
            "texture_score": 0.0,
            "brightness_score": 0.0,
            "delta_ir": 0.0,
            "delta_score": 0.0,
            "ir_liveness": 0.0,
        }

    if ir_box is None and config.get("allow_rgb_roi_fallback", True):
        alignment_score = float(config.get("rgb_roi_fallback_alignment_score", 0.85))
    else:
        alignment_score = calc_box_alignment_score(
            rgb_box,
            ir_box,
            float(config.get("max_alignment_distance_px", 120.0)),
        )

    texture_score = calc_ir_texture_score(
        ir_on_frame,
        roi_box,
        float(config.get("texture_reference", 35.0)),
    )
    brightness = calc_brightness(ir_on_frame, roi_box)
    brightness_score = calc_brightness_score(
        brightness,
        float(config.get("min_brightness", 40)),
        float(config.get("max_brightness", 220)),
    )
    delta_ir, delta_score = calc_ir_delta_score(
        ir_off_frame,
        ir_on_frame,
        roi_box,
        float(config.get("min_delta", 8.0)),
        float(config.get("target_delta", 35.0)),
    )

    ir_liveness = (
        0.35 * delta_score
        + 0.25 * alignment_score
        + 0.20 * texture_score
        + 0.20 * brightness_score
    )

    return {
        "alignment_score": alignment_score,
        "texture_score": texture_score,
        "brightness_score": brightness_score,
        "delta_ir": delta_ir,
        "delta_score": delta_score,
        "ir_liveness": clamp(ir_liveness),
    }
