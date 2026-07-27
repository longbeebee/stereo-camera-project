from __future__ import annotations

import cv2
import numpy as np

from edge.face_detector import Box


LANDMARK_COLORS = [
    (46, 204, 255),
    (46, 204, 255),
    (255, 89, 222),
    (255, 185, 64),
    (255, 185, 64),
]
LANDMARK_LABELS = ["L", "R", "N", "M", "M"]


def _draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(text_height + 10, y)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y - text_height - baseline - 8),
        (x + text_width + 14, y + baseline + 4),
        (18, 18, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(
        frame,
        (x, y - text_height - baseline - 8),
        (x + text_width + 14, y + baseline + 4),
        color,
        1,
    )
    cv2.putText(frame, text, (x + 7, y - 4), font, scale, color, thickness, cv2.LINE_AA)


def draw_face_box(frame: np.ndarray, box: Box | None, label: str, color: tuple[int, int, int]) -> None:
    if box is None:
        return
    x, y, w, h = box
    x2 = x + w
    y2 = y + h
    corner = max(18, min(w, h) // 4)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), color, 1)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

    shadow = (0, 0, 0)
    for draw_color, thickness in ((shadow, 5), (color, 3)):
        cv2.line(frame, (x, y), (x + corner, y), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + corner), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2 - corner, y), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2, y + corner), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (x + corner, y2), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (x, y2 - corner), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2 - corner, y2), draw_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - corner), draw_color, thickness, cv2.LINE_AA)

    _draw_label(frame, label, (x, y - 10), color)


def draw_landmarks(frame: np.ndarray, landmarks: list[tuple[int, int]]) -> None:
    for index, point in enumerate(landmarks):
        color = LANDMARK_COLORS[index] if index < len(LANDMARK_COLORS) else (255, 255, 255)
        label = LANDMARK_LABELS[index] if index < len(LANDMARK_LABELS) else ""
        cv2.circle(frame, point, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 6, color, 1, cv2.LINE_AA)
        cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)
        if label:
            cv2.putText(
                frame,
                label,
                (point[0] + 7, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (point[0] + 7, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )


def _put_line(frame: np.ndarray, text: str, y: int, color: tuple[int, int, int] = (255, 255, 255)) -> None:
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def build_preview(
    rgb_frame: np.ndarray,
    ir_frame: np.ndarray,
    rgb_box: Box | None,
    ir_box: Box | None,
    scores: dict,
    rgb_landmarks: list[tuple[int, int]] | None = None,
    detector_backend: str | None = None,
    face_confidence: float | None = None,
) -> np.ndarray:
    rgb = rgb_frame.copy()
    ir = ir_frame.copy()
    if rgb.shape[:2] != ir.shape[:2]:
        ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]))

    draw_face_box(rgb, rgb_box, "RGB face", (0, 255, 0))
    draw_landmarks(rgb, rgb_landmarks or [])
    draw_face_box(ir, ir_box, "IR face", (0, 255, 255))

    decision = scores.get("decision", "UNKNOWN")
    color = {"PASS": (0, 220, 0), "RETRY": (0, 200, 255), "REJECT": (0, 0, 255)}.get(decision, (255, 255, 255))

    detector_label = f"RGB / {detector_backend}" if detector_backend else "RGB"
    _put_line(rgb, detector_label, 24)
    _put_line(rgb, f"Quality: {scores.get('rgb_quality', 0.0):.2f}", 48)
    if face_confidence is not None:
        _put_line(rgb, f"Face conf: {face_confidence:.2f}", 72)
    _put_line(ir, "IR LED on", 24)
    _put_line(ir, f"Liveness: {scores.get('ir_liveness', 0.0):.2f}", 48)
    _put_line(ir, f"Delta: {scores.get('delta_ir', 0.0):.1f}", 72)

    combined = np.hstack([rgb, ir])
    _put_line(combined, f"Decision: {decision}  Final: {scores.get('final_score', 0.0):.2f}", 82, color)
    return combined
