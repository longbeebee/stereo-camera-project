from __future__ import annotations

from typing import Any


def validate_face_detection(detection: dict[str, Any], frame_shape, config: dict) -> dict[str, Any]:
    """Validate that a detection contains a complete, usable frontal face."""
    box = detection.get("box")
    if box is None:
        return {
            "valid": False,
            "reasons": ["face_not_detected"],
            "box_area_ratio": 0.0,
            "edge_margin_ratio": 0.0,
            "landmark_count": 0,
        }

    frame_height, frame_width = frame_shape[:2]
    x, y, width, height = box
    frame_area = max(frame_width * frame_height, 1)
    box_area_ratio = (width * height) / frame_area
    edge_margin_ratio = min(
        x / max(frame_width, 1),
        y / max(frame_height, 1),
        (frame_width - (x + width)) / max(frame_width, 1),
        (frame_height - (y + height)) / max(frame_height, 1),
    )
    reasons: list[str] = []

    confidence = detection.get("confidence")
    minimum_confidence = float(config.get("min_confidence", 0.80))
    if confidence is not None and confidence < minimum_confidence:
        reasons.append("face_confidence_too_low")

    minimum_area = float(config.get("min_box_area_ratio", 0.03))
    maximum_area = float(config.get("max_box_area_ratio", 0.60))
    if box_area_ratio < minimum_area:
        reasons.append("face_too_small")
    if box_area_ratio > maximum_area:
        reasons.append("face_too_large")

    minimum_edge_margin = float(config.get("min_edge_margin_ratio", 0.02))
    if edge_margin_ratio < minimum_edge_margin:
        reasons.append("face_box_touches_image_edge")

    landmarks = detection.get("landmarks") or []
    required_landmarks = int(config.get("required_landmarks", 5))
    if len(landmarks) < required_landmarks:
        reasons.append("required_landmarks_missing")
    else:
        # YuNet order: right eye, left eye, nose, right mouth corner, left mouth corner.
        right_eye, left_eye, nose, right_mouth, left_mouth = landmarks[:5]
        inset = float(config.get("landmark_inset_ratio", 0.02))
        min_x = x + width * inset
        max_x = x + width * (1.0 - inset)
        min_y = y + height * inset
        max_y = y + height * (1.0 - inset)
        if any(not (min_x <= px <= max_x and min_y <= py <= max_y) for px, py in landmarks[:5]):
            reasons.append("landmark_near_or_outside_face_box")

        eye_y = (right_eye[1] + left_eye[1]) / 2.0
        mouth_y = (right_mouth[1] + left_mouth[1]) / 2.0
        eye_separation = abs(left_eye[0] - right_eye[0]) / max(width, 1)
        mouth_separation = abs(left_mouth[0] - right_mouth[0]) / max(width, 1)
        nose_x_ratio = (nose[0] - x) / max(width, 1)
        nose_y_ratio = (nose[1] - y) / max(height, 1)

        if eye_y >= nose[1] or nose[1] >= mouth_y:
            reasons.append("invalid_eye_nose_mouth_order")
        if eye_separation < float(config.get("min_eye_separation_ratio", 0.16)):
            reasons.append("eyes_not_fully_visible")
        if mouth_separation < float(config.get("min_mouth_separation_ratio", 0.10)):
            reasons.append("mouth_not_fully_visible")
        if not 0.20 <= nose_x_ratio <= 0.80 or not 0.25 <= nose_y_ratio <= 0.78:
            reasons.append("nose_not_centered_in_face_box")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "box_area_ratio": box_area_ratio,
        "edge_margin_ratio": edge_margin_ratio,
        "landmark_count": len(landmarks),
        "confidence_threshold": minimum_confidence,
        "minimum_box_area_ratio": minimum_area,
        "maximum_box_area_ratio": maximum_area,
        "minimum_edge_margin_ratio": minimum_edge_margin,
    }
