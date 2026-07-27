"""
Temporary Tkinter viewer for two Android/IP cameras.

Run:
    python scripts/dual_ip_camera_tkinter.py
    python scripts/dual_ip_camera_tkinter.py --left http://192.168.1.21:8080/video --right http://192.168.1.22:8080/video --target-fps 6
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np


DEFAULT_LEFT = os.getenv("DUAL_CAMERA_LEFT_SOURCE", os.getenv("CAMERA_SOURCE", "0"))
DEFAULT_RIGHT = os.getenv("DUAL_CAMERA_RIGHT_SOURCE", "1")
DISPLAY_W = 560
DISPLAY_H = 420
HEAT_W = 420
HEAT_H = 420
ROTATION_OPTIONS = ("90 CW", "None", "90 CCW", "180")
HEATMAP_MODES = ("Full frame SGBM", "Center crop SGBM", "Face ROI SGBM")
SGBM_PRESETS = {
    "Fast": {"width": 320, "max_disp": 128, "block": 5, "fps": 1.0},
    "Balanced": {"width": 360, "max_disp": 192, "block": 9, "fps": 1.0},
    "Quality": {"width": 480, "max_disp": 256, "block": 9, "fps": 0.5},
}
CENTER_CROP_FRACTIONS = (0.18, 0.06, 0.82, 0.96)
DEFAULT_TARGET_FPS = 6.0
DEFAULT_SGBM_FPS = 1.0
DEFAULT_SGBM_WIDTH = 360
DEFAULT_SAVE_ROOT = Path("tmp") / "dual_ip_camera_dataset"
ROOT = Path(__file__).resolve().parents[1]
HISTORY_FRAMES = 30
SMOKE_OUT_ROOT = ROOT / "logs" / "stereo_trials" / "tkinter_dataset_smoke"
FACE_MODEL_PATH = ROOT / "models" / "face_landmarker.task"
_FACE_LANDMARKER = None
_FACE_LANDMARKER_ERROR = None


@dataclass
class FrameSnapshot:
    frame: np.ndarray
    received_wall: float
    received_perf: float
    seq: int
    source: str


def parse_source(value: str) -> int | str:
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return value


def fit_frame(frame: np.ndarray, width: int = DISPLAY_W, height: int = DISPLAY_H) -> np.ndarray:
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / w, height / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def draw_alignment_guide(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    x0, y0 = int(w * 0.30), int(h * 0.16)
    x1, y1 = int(w * 0.70), int(h * 0.88)
    cx, cy = w // 2, h // 2
    cv2.rectangle(out, (x0, y0), (x1, y1), (70, 190, 255), 2)
    cv2.line(out, (cx - 18, cy), (cx + 18, cy), (70, 190, 255), 1)
    cv2.line(out, (cx, cy - 18), (cx, cy + 18), (70, 190, 255), 1)
    cv2.putText(out, "center face", (x0, max(24, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 190, 255), 2)
    return out


def rotate_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "90 CW":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "90 CCW":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def frame_to_photo(frame_bgr: np.ndarray) -> tk.PhotoImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    ok, encoded = cv2.imencode(".ppm", rgb)
    if not ok:
        raise RuntimeError("Cannot encode frame for Tkinter")
    return tk.PhotoImage(data=encoded.tobytes(), format="PPM")


def make_blank(text: str) -> np.ndarray:
    img = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
    cv2.putText(img, text, (28, DISPLAY_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (170, 170, 170), 2)
    return img


def make_blank_sized(text: str, width: int, height: int) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(img, text, (24, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (170, 170, 170), 2)
    return img


def robust_minmax(data: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> tuple[float, float]:
    valid = data[np.isfinite(data)]
    if valid.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(valid, [p_low, p_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(valid.min()), float(valid.max())
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def colorize_disparity(disp: np.ndarray) -> np.ndarray:
    lo, hi = robust_minmax(disp)
    norm = np.clip((disp - lo) / (hi - lo), 0, 1)
    norm[~np.isfinite(norm)] = 0
    u8 = (norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    color[~np.isfinite(disp)] = (0, 0, 0)
    return color


def resize_for_sgbm(left: np.ndarray, right: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    width = max(160, int(width))
    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = left.shape[:2]
    scale = width / max(w, 1)
    height = max(1, int(h * scale))
    left_small = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
    right_small = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
    return left_small, right_small


def clip_roi(roi: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = roi
    x0 = max(0, min(width - 1, int(x0)))
    y0 = max(0, min(height - 1, int(y0)))
    x1 = max(x0 + 1, min(width, int(x1)))
    y1 = max(y0 + 1, min(height, int(y1)))
    return x0, y0, x1, y1


def center_crop_roi(width: int, height: int) -> tuple[int, int, int, int]:
    fx0, fy0, fx1, fy1 = CENTER_CROP_FRACTIONS
    return clip_roi((int(width * fx0), int(height * fy0), int(width * fx1), int(height * fy1)), width, height)


def union_rois(rois: list[tuple[int, int, int, int]], width: int, height: int) -> tuple[int, int, int, int]:
    x0 = min(roi[0] for roi in rois)
    y0 = min(roi[1] for roi in rois)
    x1 = max(roi[2] for roi in rois)
    y1 = max(roi[3] for roi in rois)
    return clip_roi((x0, y0, x1, y1), width, height)


def _get_face_landmarker():
    global _FACE_LANDMARKER, _FACE_LANDMARKER_ERROR
    if _FACE_LANDMARKER is not None:
        return _FACE_LANDMARKER
    if _FACE_LANDMARKER_ERROR is not None:
        raise RuntimeError(_FACE_LANDMARKER_ERROR)
    if not FACE_MODEL_PATH.exists():
        _FACE_LANDMARKER_ERROR = f"missing {FACE_MODEL_PATH}"
        raise RuntimeError(_FACE_LANDMARKER_ERROR)
    try:
        import mediapipe as mp

        base_options = mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL_PATH))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
        )
        _FACE_LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        return _FACE_LANDMARKER
    except Exception as exc:
        _FACE_LANDMARKER_ERROR = str(exc)
        raise RuntimeError(_FACE_LANDMARKER_ERROR) from exc


def detect_face_roi(img_bgr: np.ndarray, expand: float = 0.28) -> tuple[int, int, int, int]:
    pts = detect_face_landmarks(img_bgr)
    h, w = img_bgr.shape[:2]
    x0, x1 = float(np.nanmin(pts[:, 0])), float(np.nanmax(pts[:, 0]))
    y0, y1 = float(np.nanmin(pts[:, 1])), float(np.nanmax(pts[:, 1]))
    pad = max(x1 - x0, y1 - y0) * expand
    return clip_roi((int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)), w, h)


def detect_face_landmarks(img_bgr: np.ndarray) -> np.ndarray:
    import mediapipe as mp

    landmarker = _get_face_landmarker()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        raise RuntimeError("No face detected")
    landmarks = result.face_landmarks[0]
    h, w = img_bgr.shape[:2]
    return np.array([(pt.x * w, pt.y * h) for pt in landmarks], dtype=np.float32)


def mean_abs_y_delta(left_pts: np.ndarray, right_pts: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        keep = mask.reshape(-1).astype(bool)
        left_pts = left_pts[keep]
        right_pts = right_pts[keep]
    if left_pts.size == 0 or right_pts.size == 0:
        return float("nan")
    return float(np.mean(np.abs(left_pts[:, 1] - right_pts[:, 1])))


def rectify_pair_from_face_landmarks(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    ransac_px: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    left_pts = detect_face_landmarks(left_bgr)
    right_pts = detect_face_landmarks(right_bgr)
    before_y = mean_abs_y_delta(left_pts, right_pts)
    fund, inlier_mask = cv2.findFundamentalMat(
        left_pts,
        right_pts,
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=ransac_px,
        confidence=0.995,
    )
    if fund is None or fund.shape != (3, 3):
        raise RuntimeError("Cannot estimate fundamental matrix from face landmarks")
    h, w = left_bgr.shape[:2]
    ok, h1, h2 = cv2.stereoRectifyUncalibrated(left_pts, right_pts, fund, imgSize=(w, h))
    if not ok:
        raise RuntimeError("stereoRectifyUncalibrated failed")
    left_rect = cv2.warpPerspective(left_bgr, h1, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    right_rect = cv2.warpPerspective(right_bgr, h2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    left_warped = cv2.perspectiveTransform(left_pts.reshape(-1, 1, 2), h1).reshape(-1, 2)
    right_warped = cv2.perspectiveTransform(right_pts.reshape(-1, 1, 2), h2).reshape(-1, 2)
    after_y = mean_abs_y_delta(left_warped, right_warped, inlier_mask)
    inliers = int(np.count_nonzero(inlier_mask)) if inlier_mask is not None else 0
    return left_rect, right_rect, {
        "method": "face-landmark-uncalibrated",
        "inliers": inliers,
        "inlier_ratio": float(inliers / max(len(left_pts), 1)),
        "mean_abs_y_delta_before_px": before_y,
        "mean_abs_y_delta_after_px": after_y,
    }


def normalize_gray_for_sgbm(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    return cv2.GaussianBlur(out, (3, 3), 0)


def crop_pair_for_mode(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if left_bgr.shape[:2] != right_bgr.shape[:2]:
        right_bgr = cv2.resize(right_bgr, (left_bgr.shape[1], left_bgr.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = left_bgr.shape[:2]
    meta = {
        "mode_requested": mode,
        "mode_used": mode,
        "roi": None,
        "warning": None,
    }
    if mode == "Full frame SGBM":
        return left_bgr, right_bgr, meta

    fallback_mode = "Center crop SGBM"
    if mode == "Face ROI SGBM":
        try:
            left_roi = detect_face_roi(left_bgr)
            right_roi = detect_face_roi(right_bgr)
            roi = union_rois([left_roi, right_roi], w, h)
            x0, y0, x1, y1 = roi
            meta.update(
                {
                    "mode_used": mode,
                    "roi": list(roi),
                    "left_face_roi": list(left_roi),
                    "right_face_roi": list(right_roi),
                }
            )
            return left_bgr[y0:y1, x0:x1].copy(), right_bgr[y0:y1, x0:x1].copy(), meta
        except Exception as exc:
            meta["warning"] = f"face ROI failed, fallback: {fallback_mode} ({exc})"
            meta["mode_used"] = fallback_mode

    roi = center_crop_roi(w, h)
    x0, y0, x1, y1 = roi
    meta["roi"] = list(roi)
    return left_bgr[y0:y1, x0:x1].copy(), right_bgr[y0:y1, x0:x1].copy(), meta


def draw_heatmap_overlay(heat: np.ndarray, lines: list[str]) -> np.ndarray:
    out = heat.copy()
    line_h = 20
    box_h = min(out.shape[0], 10 + line_h * len(lines))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    for idx, line in enumerate(lines):
        y = 18 + idx * line_h
        if y >= out.shape[0] - 4:
            break
        cv2.putText(out, line[:72], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compute_sgbm_heatmap(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    width: int,
    max_disp: int,
    block_size: int,
    mode: str,
    dt_ms: float | None = None,
    stabilize: bool = True,
    rectify_landmarks: bool = False,
) -> tuple[np.ndarray, dict]:
    pre_meta: dict = {"rectification": None, "preprocess_warning": None}
    if rectify_landmarks:
        try:
            left_bgr, right_bgr, rect_meta = rectify_pair_from_face_landmarks(left_bgr, right_bgr)
            pre_meta["rectification"] = rect_meta
        except Exception as exc:
            pre_meta["preprocess_warning"] = f"face rectify failed, using raw pair ({exc})"
    left_bgr, right_bgr, mode_meta = crop_pair_for_mode(left_bgr, right_bgr, mode)
    left_small, right_small = resize_for_sgbm(left_bgr, right_bgr, width)
    gray_l = cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY)
    if stabilize:
        gray_l = normalize_gray_for_sgbm(gray_l)
        gray_r = normalize_gray_for_sgbm(gray_r)
    num_disp = max(16, int(np.ceil(max_disp / 16.0) * 16))
    max_allowed_disp = max(16, ((gray_l.shape[1] - 1) // 16) * 16)
    num_disp = min(num_disp, max_allowed_disp)
    block_size = max(3, int(block_size) | 1)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=80,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0
    disp[disp <= 0] = np.nan
    heat = colorize_disparity(disp)
    finite = np.isfinite(disp)
    meta = {
        **pre_meta,
        **mode_meta,
        "valid_ratio": float(finite.mean()) if finite.size else 0.0,
        "p05": float(np.nanpercentile(disp, 5)) if np.any(finite) else None,
        "p95": float(np.nanpercentile(disp, 95)) if np.any(finite) else None,
        "num_disp": num_disp,
        "size": list(disp.shape),
        "width": int(width),
        "max_disp": int(max_disp),
        "block_size": int(block_size),
        "dt_ms": round(float(dt_ms), 2) if dt_ms is not None else None,
        "stabilize": bool(stabilize),
        "rectify_landmarks": bool(rectify_landmarks),
    }
    warning = meta.get("warning") or meta.get("preprocess_warning")
    lines = [
        f"{meta['mode_used']} | valid={meta['valid_ratio']:.2f} | dt={meta['dt_ms'] if meta['dt_ms'] is not None else '-'}ms",
        f"width={width} max_disp={max_disp} block={block_size} norm={int(stabilize)} rect={int(rectify_landmarks)}",
        "disparity only, not metric depth",
    ]
    if warning:
        lines.append(str(warning))
    return draw_heatmap_overlay(heat, lines), meta


def safe_name(value: str, fallback: str = "unlabeled") -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    value = value.strip("._-")
    return value or fallback


def var_float(var: tk.Variable, default: float) -> float:
    try:
        return float(var.get())
    except (tk.TclError, TypeError, ValueError):
        return default


def var_int(var: tk.Variable, default: int) -> int:
    try:
        return int(float(var.get()))
    except (tk.TclError, TypeError, ValueError):
        return default


class CameraWorker:
    def __init__(self, name: str, source_getter):
        self.name = name
        self.source_getter = source_getter
        self.frame: np.ndarray | None = None
        self.frame_received_wall = 0.0
        self.frame_received_perf = 0.0
        self.frame_seq = 0
        self.source_text = ""
        self.history: deque[FrameSnapshot] = deque(maxlen=HISTORY_FRAMES)
        self.error = "stopped"
        self.fps = 0.0
        self.running = False
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.error = "starting"
        self.thread = threading.Thread(target=self._loop, daemon=True, name=f"tk-{self.name}-camera")
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None
        self._release()
        with self.lock:
            self.frame = None
            self.frame_received_wall = 0.0
            self.frame_received_perf = 0.0
            self.frame_seq = 0
            self.history.clear()
            self.error = "stopped"
            self.fps = 0.0

    def snapshot(self) -> FrameSnapshot | None:
        with self.lock:
            if self.frame is None:
                return None
            return FrameSnapshot(
                frame=self.frame.copy(),
                received_wall=self.frame_received_wall,
                received_perf=self.frame_received_perf,
                seq=self.frame_seq,
                source=self.source_text,
            )

    def history_snapshots(self) -> list[FrameSnapshot]:
        with self.lock:
            return list(self.history)

    def status(self) -> str:
        with self.lock:
            return f"{self.error} | {self.fps:.1f} FPS"

    def _loop(self):
        source_text = self.source_getter()
        source = parse_source(source_text)
        with self.lock:
            self.source_text = source_text
        self._cap = cv2.VideoCapture(source)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if not self._cap.isOpened():
            with self.lock:
                self.error = f"cannot open: {source}"
            self.running = False
            self._release()
            return

        frames = 0
        start = time.time()
        while self.running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self.lock:
                    self.error = "read failed"
                time.sleep(0.2)
                continue

            received_wall = time.time()
            received_perf = time.perf_counter()
            with self.lock:
                self.frame = frame
                self.frame_received_wall = received_wall
                self.frame_received_perf = received_perf
                self.frame_seq += 1
                self.history.append(
                    FrameSnapshot(
                        frame=frame.copy(),
                        received_wall=received_wall,
                        received_perf=received_perf,
                        seq=self.frame_seq,
                        source=self.source_text,
                    )
                )
                self.error = "ok"

            frames += 1
            now = time.time()
            if now - start >= 1.0:
                with self.lock:
                    self.fps = frames / (now - start)
                frames = 0
                start = now

        self._release()

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class DualIpCameraApp:
    def __init__(
        self,
        root: tk.Tk,
        left: str,
        right: str,
        target_fps: float,
        options: argparse.Namespace | None = None,
    ):
        self.root = root
        self.root.title("Dual IP Camera Tkinter Demo")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.options = options

        self.left_url = tk.StringVar(value=left)
        self.right_url = tk.StringVar(value=right)
        self.left_rotation = tk.StringVar(value="90 CW")
        self.right_rotation = tk.StringVar(value="90 CW")
        self.target_fps = tk.DoubleVar(value=target_fps)
        self.label = tk.StringVar(value=getattr(options, "label", "real_face_normal"))
        self.subject_id = tk.StringVar(value=getattr(options, "subject", "anon_001"))
        self.baseline_mm = tk.StringVar(value=str(getattr(options, "baseline_mm", "100")))
        self.distance_mm = tk.StringVar(value=str(getattr(options, "distance_mm", "500")))
        self.notes = tk.StringVar(value=getattr(options, "notes", ""))
        self.max_dt_ms = tk.DoubleVar(value=float(getattr(options, "max_dt_ms", 80.0)))
        self.burst_count = tk.IntVar(value=int(getattr(options, "burst", 10)))
        self.burst_interval_ms = tk.IntVar(value=int(getattr(options, "interval_ms", 500)))
        self.only_dt_ok = tk.BooleanVar(value=not bool(getattr(options, "auto_save_allow_bad_dt", False)))
        self.heatmap_mode = tk.StringVar(value=getattr(options, "heatmap_mode", "Center crop SGBM"))
        self.sgbm_preset = tk.StringVar(value=getattr(options, "sgbm_preset", "Fast"))
        self.sgbm_stabilize = tk.BooleanVar(value=not bool(getattr(options, "no_stabilize", False)))
        self.rectify_landmarks = tk.BooleanVar(value=bool(getattr(options, "rectify_landmarks", False)))
        self.sgbm_realtime_fps = tk.DoubleVar(value=float(getattr(options, "sgbm_fps", DEFAULT_SGBM_FPS)))
        self.sgbm_width = tk.IntVar(value=int(getattr(options, "sgbm_width", DEFAULT_SGBM_WIDTH)))
        self.sgbm_max_disp = tk.IntVar(value=int(getattr(options, "sgbm_max_disp", 128)))
        self.sgbm_block_size = tk.IntVar(value=int(getattr(options, "sgbm_block_size", 5)))
        self.left_status = tk.StringVar(value="stopped")
        self.right_status = tk.StringVar(value="stopped")
        self.pair_status = tk.StringVar(value="Latest dt: -")
        self.sgbm_status = tk.StringVar(value="SGBM heatmap: stopped")
        self.message = tk.StringVar(value="Nhap URL, bam Start, bam Capture Pair de luu 2 anh left/right.")

        self.left_worker = CameraWorker("left", self.left_url.get)
        self.right_worker = CameraWorker("right", self.right_url.get)

        self._left_photo: tk.PhotoImage | None = None
        self._right_photo: tk.PhotoImage | None = None
        self._heat_photo: tk.PhotoImage | None = None
        self._heatmap: np.ndarray | None = None
        self._heat_meta: dict | None = None
        self._heat_lock = threading.Lock()
        self._prev_heat_for_smoothing: np.ndarray | None = None
        self._sgbm_running = False
        self._sgbm_thread: threading.Thread | None = None
        self._save_index = 0
        self._auto_remaining = 0
        self._auto_running = False
        self._auto_close_when_done = bool(getattr(options, "auto_close", False))
        self._cache_realtime_settings()
        self._bind_setting_caches()

        self._build_ui()
        self._tick()
        self._schedule_automation()

    def _cache_realtime_settings(self):
        self._left_rotation_cache = self.left_rotation.get()
        self._right_rotation_cache = self.right_rotation.get()
        self._heatmap_mode_cache = self.heatmap_mode.get()
        self._sgbm_width_cache = var_int(self.sgbm_width, DEFAULT_SGBM_WIDTH)
        self._sgbm_max_disp_cache = var_int(self.sgbm_max_disp, 128)
        self._sgbm_block_size_cache = var_int(self.sgbm_block_size, 5)
        self._sgbm_fps_cache = var_float(self.sgbm_realtime_fps, DEFAULT_SGBM_FPS)
        self._sgbm_stabilize_cache = bool(self.sgbm_stabilize.get())
        self._rectify_landmarks_cache = bool(self.rectify_landmarks.get())

    def _bind_setting_caches(self):
        def refresh(*_args):
            self._cache_realtime_settings()

        for var in (
            self.left_rotation,
            self.right_rotation,
            self.heatmap_mode,
            self.sgbm_width,
            self.sgbm_max_disp,
            self.sgbm_block_size,
            self.sgbm_realtime_fps,
            self.sgbm_stabilize,
            self.rectify_landmarks,
        ):
            var.trace_add("write", refresh)

    def _apply_sgbm_preset(self, *_args):
        preset = SGBM_PRESETS.get(self.sgbm_preset.get())
        if not preset:
            return
        self.sgbm_width.set(int(preset["width"]))
        self.sgbm_max_disp.set(int(preset["max_disp"]))
        self.sgbm_block_size.set(int(preset["block"]))
        self.sgbm_realtime_fps.set(float(preset["fps"]))
        self.message.set(
            f"Preset {self.sgbm_preset.get()}: "
            f"width={preset['width']} max_disp={preset['max_disp']} block={preset['block']}"
        )

    def _schedule_automation(self):
        if self.options is None:
            return
        if getattr(self.options, "autostart", True):
            self.root.after(300, self.start)
        if getattr(self.options, "start_heatmap", True):
            self.root.after(1200, self.start_realtime_sgbm)
        auto_count = int(getattr(self.options, "auto_save_count", 0) or 0)
        if auto_count > 0:
            self.burst_count.set(auto_count)
            delay = max(500, int(getattr(self.options, "auto_save_delay_ms", 3000)))
            self.root.after(delay, self.auto_save)
        timeout = int(getattr(self.options, "auto_timeout_ms", 0) or 0)
        if timeout > 0:
            self.root.after(timeout, self._auto_timeout_close)

    def _auto_timeout_close(self):
        if self._auto_close_when_done or getattr(self.options, "auto_close", False):
            self.message.set("Auto timeout, dong viewer.")
            self.close()

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=1)
        self.root.rowconfigure(1, weight=1)

        controls = ttk.Frame(self.root, padding=10)
        controls.grid(row=0, column=0, columnspan=3, sticky="ew")
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)
        controls.columnconfigure(7, weight=1)

        ttk.Label(controls, text="Left").grid(row=0, column=0, padx=(0, 6), sticky="w")
        ttk.Entry(controls, textvariable=self.left_url).grid(row=0, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="Right").grid(row=0, column=2, padx=(0, 6), sticky="w")
        ttk.Entry(controls, textvariable=self.right_url).grid(row=0, column=3, sticky="ew", padx=(0, 10))
        ttk.Button(controls, text="Start", command=self.start).grid(row=0, column=4, padx=2)
        ttk.Button(controls, text="Stop", command=self.stop).grid(row=0, column=5, padx=2)
        ttk.Button(controls, text="Capture Pair", command=self.save_pair).grid(row=0, column=6, padx=2)
        ttk.Button(controls, text="Auto Save", command=self.auto_save).grid(row=0, column=7, padx=2)
        ttk.Label(controls, text="Left rotate").grid(row=1, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Combobox(
            controls,
            textvariable=self.left_rotation,
            values=ROTATION_OPTIONS,
            width=10,
            state="readonly",
        ).grid(row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Right rotate").grid(row=1, column=2, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Combobox(
            controls,
            textvariable=self.right_rotation,
            values=ROTATION_OPTIONS,
            width=10,
            state="readonly",
        ).grid(row=1, column=3, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Target FPS").grid(row=1, column=4, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Spinbox(
            controls,
            from_=1,
            to=30,
            increment=1,
            textvariable=self.target_fps,
            width=6,
        ).grid(row=1, column=5, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Max dt ms").grid(row=1, column=6, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Spinbox(
            controls,
            from_=10,
            to=500,
            increment=10,
            textvariable=self.max_dt_ms,
            width=6,
        ).grid(row=1, column=7, sticky="w", pady=(8, 0))

        ttk.Label(controls, text="Label").grid(row=2, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Entry(controls, textvariable=self.label, width=22).grid(row=2, column=1, sticky="ew", pady=(8, 0), padx=(0, 10))
        ttk.Label(controls, text="Subject").grid(row=2, column=2, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Entry(controls, textvariable=self.subject_id, width=12).grid(row=2, column=3, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="B/Z mm").grid(row=2, column=4, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Entry(controls, textvariable=self.baseline_mm, width=6).grid(row=2, column=5, sticky="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.distance_mm, width=6).grid(row=2, column=6, sticky="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.notes).grid(row=2, column=7, sticky="ew", pady=(8, 0))
        ttk.Label(controls, text="Burst").grid(row=3, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Spinbox(
            controls,
            from_=1,
            to=500,
            increment=1,
            textvariable=self.burst_count,
            width=8,
        ).grid(row=3, column=1, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Interval ms").grid(row=3, column=2, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Spinbox(
            controls,
            from_=100,
            to=5000,
            increment=100,
            textvariable=self.burst_interval_ms,
            width=8,
        ).grid(row=3, column=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(
            controls,
            text="Auto only dt_ok",
            variable=self.only_dt_ok,
        ).grid(row=3, column=4, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Button(controls, text="Run SGBM", command=self.run_sgbm_latest).grid(row=3, column=6, padx=2, pady=(8, 0))
        ttk.Button(controls, text="Open Data", command=self.open_dataset_folder).grid(row=3, column=7, sticky="w", padx=2, pady=(8, 0))
        ttk.Button(controls, text="Open Preview", command=self.open_latest_preview).grid(row=4, column=7, sticky="w", padx=2, pady=(8, 0))
        ttk.Button(controls, text="Start Heatmap", command=self.start_realtime_sgbm).grid(row=4, column=0, sticky="w", padx=(0, 6), pady=(8, 0))
        ttk.Button(controls, text="Stop Heatmap", command=self.stop_realtime_sgbm).grid(row=4, column=1, sticky="w", pady=(8, 0))
        ttk.Button(controls, text="Save Heatmap", command=self.save_current_heatmap).grid(row=4, column=2, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Heat FPS").grid(row=4, column=3, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Spinbox(
            controls,
            from_=0.2,
            to=10,
            increment=0.2,
            textvariable=self.sgbm_realtime_fps,
            width=6,
        ).grid(row=4, column=4, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="W/Disp/Block").grid(row=4, column=5, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Entry(controls, textvariable=self.sgbm_width, width=6).grid(row=4, column=6, sticky="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.sgbm_max_disp, width=6).grid(row=5, column=6, sticky="w", pady=(4, 0))
        ttk.Entry(controls, textvariable=self.sgbm_block_size, width=6).grid(row=5, column=7, sticky="w", pady=(4, 0))
        ttk.Label(controls, text="Heat mode").grid(row=5, column=0, padx=(0, 6), pady=(4, 0), sticky="w")
        ttk.Combobox(
            controls,
            textvariable=self.heatmap_mode,
            values=HEATMAP_MODES,
            width=18,
            state="readonly",
        ).grid(row=5, column=1, sticky="w", pady=(4, 0))
        ttk.Label(controls, text="Preset").grid(row=5, column=2, padx=(0, 6), pady=(4, 0), sticky="w")
        preset_combo = ttk.Combobox(
            controls,
            textvariable=self.sgbm_preset,
            values=tuple(SGBM_PRESETS.keys()),
            width=10,
            state="readonly",
        )
        preset_combo.grid(row=5, column=3, sticky="w", pady=(4, 0))
        preset_combo.bind("<<ComboboxSelected>>", self._apply_sgbm_preset)
        ttk.Checkbutton(
            controls,
            text="Normalize/smooth",
            variable=self.sgbm_stabilize,
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Face rectify",
            variable=self.rectify_landmarks,
        ).grid(row=6, column=2, columnspan=2, sticky="w", pady=(4, 0))

        self.left_label = ttk.Label(self.root)
        self.left_label.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=8)
        self.right_label = ttk.Label(self.root)
        self.right_label.grid(row=1, column=1, sticky="nsew", padx=(5, 10), pady=8)
        self.heat_label = ttk.Label(self.root)
        self.heat_label.grid(row=1, column=2, sticky="nsew", padx=(5, 10), pady=8)

        status = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        status.grid(row=2, column=0, columnspan=3, sticky="ew")
        status.columnconfigure(1, weight=1)
        status.columnconfigure(3, weight=1)
        ttk.Label(status, text="Left:").grid(row=0, column=0, sticky="w")
        ttk.Label(status, textvariable=self.left_status).grid(row=0, column=1, sticky="w")
        ttk.Label(status, text="Right:").grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Label(status, textvariable=self.right_status).grid(row=0, column=3, sticky="w")
        ttk.Label(status, textvariable=self.pair_status).grid(row=0, column=4, sticky="w", padx=(12, 0))
        ttk.Label(status, textvariable=self.sgbm_status).grid(row=0, column=5, sticky="w", padx=(12, 0))
        ttk.Label(status, textvariable=self.message).grid(row=1, column=0, columnspan=6, sticky="w", pady=(6, 0))
        warning = (
            "Heatmap realtime = disparity only, not metric depth. Canh mat vao center guide cua ca 2 cam. "
            "Full-frame bi nen/ghe/tran anh huong, khac face-only RAFT/HITNet."
        )
        ttk.Label(status, text=warning).grid(row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))

    def start(self):
        self.stop()
        self.left_worker.start()
        self.right_worker.start()
        self.message.set("Dang mo 2 luong camera...")

    def stop(self):
        self._auto_running = False
        self._auto_remaining = 0
        self.stop_realtime_sgbm()
        self.left_worker.stop()
        self.right_worker.stop()

    def save_pair(self):
        left, right = self._best_pair_from_history()
        metadata = self._save_pair_from_snapshots(left, right)
        if metadata is None:
            return
        status = "OK" if metadata["dt_ok"] else "LECH"
        self.message.set(
            f"Da luu {metadata['id']} ({status}, dt={metadata['dt_ms']:.1f}ms) "
            f"vao {Path(metadata['left']).parent}"
        )

    def auto_save(self):
        if self._auto_running:
            self._auto_running = False
            self._auto_remaining = 0
            self.message.set("Da dung auto capture.")
            return
        self._auto_remaining = max(1, var_int(self.burst_count, 10))
        self._auto_running = True
        self.message.set(f"Auto capture bat dau: {self._auto_remaining} pair.")
        self._auto_capture_step()

    def _auto_capture_step(self):
        if not self._auto_running or self._auto_remaining <= 0:
            self._auto_running = False
            self._auto_remaining = 0
            return

        left, right = self._best_pair_from_history()
        metadata = self._save_pair_from_snapshots(
            left,
            right,
            quiet=True,
            require_dt_ok=bool(self.only_dt_ok.get()),
        )
        if metadata is not None:
            if metadata.get("skipped"):
                self.message.set(
                    f"Auto skip pair lech dt={metadata['dt_ms']:.1f}ms, "
                    f"con {self._auto_remaining}."
                )
                interval = max(100, var_int(self.burst_interval_ms, 500))
                self.root.after(interval, self._auto_capture_step)
                return
            self._auto_remaining -= 1
            status = "OK" if metadata["dt_ok"] else "LECH"
            self.message.set(
                f"Auto saved {metadata['id']} ({status}, dt={metadata['dt_ms']:.1f}ms), "
                f"con {self._auto_remaining}."
            )
        else:
            self.message.set(f"Auto capture dang doi du frame, con {self._auto_remaining}.")

        if self._auto_remaining <= 0:
            self._auto_running = False
            self.message.set("Auto capture xong.")
            if self._auto_close_when_done:
                self.root.after(800, self.close)
            return
        interval = max(100, var_int(self.burst_interval_ms, 500))
        self.root.after(interval, self._auto_capture_step)

    def run_sgbm_latest(self):
        self.message.set("Dang chay SGBM cho pair moi nhat...")
        settings = {
            "width": self._sgbm_width_cache,
            "max_disp": self._sgbm_max_disp_cache,
            "block_size": self._sgbm_block_size_cache,
            "mode": self._heatmap_mode_cache,
            "stabilize": self._sgbm_stabilize_cache,
            "rectify_landmarks": self._rectify_landmarks_cache,
        }
        thread = threading.Thread(
            target=self._run_sgbm_latest_worker,
            args=(settings,),
            daemon=True,
            name="tk-run-sgbm",
        )
        thread.start()

    def start_realtime_sgbm(self):
        if self._sgbm_running:
            return
        self._sgbm_running = True
        self.sgbm_status.set("SGBM heatmap: starting")
        self._sgbm_thread = threading.Thread(target=self._sgbm_loop, daemon=True, name="tk-realtime-sgbm")
        self._sgbm_thread.start()

    def stop_realtime_sgbm(self):
        self._sgbm_running = False
        if self._sgbm_thread is not None and self._sgbm_thread is not threading.current_thread():
            self._sgbm_thread.join(timeout=2.0)
        self._sgbm_thread = None
        self._prev_heat_for_smoothing = None
        self.sgbm_status.set("SGBM heatmap: stopped")

    def _sgbm_loop(self):
        frames = 0
        fps_start = time.time()
        while self._sgbm_running:
            started = time.time()
            left, right = self._best_pair_from_history()
            if left is None or right is None:
                self.root.after(0, lambda: self.sgbm_status.set("SGBM heatmap: waiting for frames"))
                time.sleep(0.2)
                continue

            try:
                left_frame = rotate_frame(left.frame, self._left_rotation_cache)
                right_frame = rotate_frame(right.frame, self._right_rotation_cache)
                dt_ms = self._pair_dt_ms(left, right) or 0.0
                heat, meta = compute_sgbm_heatmap(
                    left_frame,
                    right_frame,
                    self._sgbm_width_cache,
                    self._sgbm_max_disp_cache,
                    self._sgbm_block_size_cache,
                    self._heatmap_mode_cache,
                    dt_ms,
                    self._sgbm_stabilize_cache,
                    self._rectify_landmarks_cache,
                )
                with self._heat_lock:
                    if (
                        self._sgbm_stabilize_cache
                        and self._prev_heat_for_smoothing is not None
                        and self._prev_heat_for_smoothing.shape == heat.shape
                    ):
                        heat = cv2.addWeighted(heat, 0.55, self._prev_heat_for_smoothing, 0.45, 0)
                    self._prev_heat_for_smoothing = heat.copy()
                    self._heatmap = heat
                    self._heat_meta = meta
                frames += 1
                now = time.time()
                if now - fps_start >= 1.0:
                    heat_fps = frames / max(now - fps_start, 1e-6)
                    frames = 0
                    fps_start = now
                    self.root.after(
                        0,
                        lambda m=meta, f=heat_fps: self.sgbm_status.set(
                            f"SGBM heatmap: {f:.1f} FPS {m['mode_used']} valid={m['valid_ratio']:.2f} dt={m['dt_ms']:.1f}ms"
                        ),
                    )
                warning = meta.get("warning") or meta.get("preprocess_warning")
                if warning:
                    self.root.after(0, lambda w=warning: self.message.set(str(w)))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self.sgbm_status.set(f"SGBM heatmap error: {e}"))
                time.sleep(0.5)

            target_fps = max(0.2, min(10.0, self._sgbm_fps_cache))
            elapsed = time.time() - started
            time.sleep(max(0.0, (1.0 / target_fps) - elapsed))

    def save_current_heatmap(self):
        with self._heat_lock:
            heat = None if self._heatmap is None else self._heatmap.copy()
            meta = dict(self._heat_meta or {})
        if heat is None:
            self.message.set("Chua co heatmap de luu. Bam Start Heatmap truoc.")
            return
        out_dir = ROOT / "tmp" / "dual_ip_camera_heatmaps"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        img_path = out_dir / f"sgbm_heatmap_{ts}.png"
        meta_path = out_dir / f"sgbm_heatmap_{ts}.json"
        cv2.imwrite(str(img_path), heat)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self.message.set(f"Da luu heatmap: {img_path}")

    def open_dataset_folder(self):
        path = ROOT / DEFAULT_SAVE_ROOT
        path.mkdir(parents=True, exist_ok=True)
        self._open_path(path)

    def open_latest_preview(self):
        previews = list(SMOKE_OUT_ROOT.glob("**/preview.png"))
        if not previews:
            self.message.set("Chua co preview.png. Hay Save Pair roi Run SGBM truoc.")
            return
        latest = max(previews, key=lambda p: p.stat().st_mtime)
        self._open_path(latest)
        self.message.set(f"Mo preview moi nhat: {latest}")

    def _open_path(self, path: Path):
        try:
            os.startfile(str(path))
        except Exception as exc:
            self.message.set(f"Khong mo duoc {path}: {exc}")

    def _run_sgbm_latest_worker(self, settings: dict):
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "stereo_dataset_smoke.py"),
            "--latest",
            "--backend",
            "sgbm",
            "--max-disp",
            str(settings["max_disp"]),
            "--block-size",
            str(settings["block_size"]),
            "--sgbm-width",
            str(settings["width"]),
        ]
        mode = settings.get("mode", "Full frame SGBM")
        if mode == "Center crop SGBM":
            cmd.append("--center-crop")
        elif mode == "Face ROI SGBM":
            cmd.append("--with-face")
        if settings.get("rectify_landmarks"):
            cmd.append("--rectify-landmarks")
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
        except Exception as exc:
            self.root.after(0, lambda: self.message.set(f"SGBM loi: {exc}"))
            return

        tail = (proc.stdout or "").strip().splitlines()[-3:]
        detail = " | ".join(tail) if tail else "no output"
        if proc.returncode == 0:
            self.root.after(0, lambda: self.message.set(f"SGBM xong: {detail}"))
        else:
            self.root.after(0, lambda: self.message.set(f"SGBM fail rc={proc.returncode}: {detail}"))

    def _pair_dt_ms(self, left: FrameSnapshot | None, right: FrameSnapshot | None) -> float | None:
        if left is None or right is None:
            return None
        return abs(left.received_perf - right.received_perf) * 1000.0

    def _best_pair_from_history(self) -> tuple[FrameSnapshot | None, FrameSnapshot | None]:
        left_items = self.left_worker.history_snapshots()
        right_items = self.right_worker.history_snapshots()
        if not left_items or not right_items:
            return self.left_worker.snapshot(), self.right_worker.snapshot()

        best_left = left_items[-1]
        best_right = right_items[-1]
        best_dt = abs(best_left.received_perf - best_right.received_perf)
        for left in left_items:
            for right in right_items:
                dt = abs(left.received_perf - right.received_perf)
                if dt < best_dt:
                    best_left = left
                    best_right = right
                    best_dt = dt
        return best_left, best_right

    def _save_pair_from_snapshots(
        self,
        left: FrameSnapshot | None,
        right: FrameSnapshot | None,
        quiet: bool = False,
        require_dt_ok: bool = False,
    ) -> dict | None:
        if left is None or right is None:
            if not quiet:
                self.message.set("Chua co du frame trai/phai de luu.")
            return
        dt_ms = self._pair_dt_ms(left, right) or 0.0
        max_dt_ms = var_float(self.max_dt_ms, 80.0)
        dt_ok = dt_ms <= max_dt_ms
        if require_dt_ok and not dt_ok:
            return {
                "skipped": True,
                "dt_ms": round(dt_ms, 2),
                "dt_ok": False,
                "max_dt_ms": max_dt_ms,
            }

        left_frame = rotate_frame(left.frame, self.left_rotation.get())
        right_frame = rotate_frame(right.frame, self.right_rotation.get())
        label = safe_name(self.label.get())
        out_root = DEFAULT_SAVE_ROOT
        out_dir = out_root / label
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_index += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sample_id = f"{ts}_{self._save_index:04d}"
        left_path = out_dir / f"{sample_id}_left.jpg"
        right_path = out_dir / f"{sample_id}_right.jpg"
        meta_path = out_dir / f"{sample_id}.json"
        cv2.imwrite(str(left_path), left_frame)
        cv2.imwrite(str(right_path), right_frame)

        metadata = {
            "id": sample_id,
            "label": label,
            "subject_id": self.subject_id.get().strip() or "unknown",
            "left": str(left_path),
            "right": str(right_path),
            "left_source": left.source,
            "right_source": right.source,
            "left_seq": left.seq,
            "right_seq": right.seq,
            "left_received_wall": left.received_wall,
            "right_received_wall": right.received_wall,
            "dt_ms": round(dt_ms, 2),
            "dt_ok": dt_ok,
            "max_dt_ms": max_dt_ms,
            "sync_strategy": "closest_timestamp_from_recent_buffer",
            "history_frames_per_camera": HISTORY_FRAMES,
            "left_rotation": self.left_rotation.get(),
            "right_rotation": self.right_rotation.get(),
            "baseline_mm": self.baseline_mm.get().strip(),
            "distance_mm": self.distance_mm.get().strip(),
            "target_display_fps": var_float(self.target_fps, DEFAULT_TARGET_FPS),
            "left_shape": list(left_frame.shape),
            "right_shape": list(right_frame.shape),
            "notes": self.notes.get().strip(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        jsonl_path = out_root / "metadata.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metadata, ensure_ascii=False) + "\n")

        return metadata

    def _tick(self):
        target_fps = max(1.0, min(30.0, var_float(self.target_fps, DEFAULT_TARGET_FPS)))
        left = self.left_worker.snapshot()
        right = self.right_worker.snapshot()
        if left is not None:
            left_frame = rotate_frame(left.frame, self.left_rotation.get())
        else:
            left_frame = None
        if right is not None:
            right_frame = rotate_frame(right.frame, self.right_rotation.get())
        else:
            right_frame = None
        left_img = fit_frame(left_frame) if left_frame is not None else make_blank("LEFT: waiting")
        right_img = fit_frame(right_frame) if right_frame is not None else make_blank("RIGHT: waiting")
        if left_frame is not None:
            left_img = draw_alignment_guide(left_img)
        if right_frame is not None:
            right_img = draw_alignment_guide(right_img)
        with self._heat_lock:
            heat_frame = None if self._heatmap is None else self._heatmap.copy()
        heat_img = fit_frame(heat_frame, HEAT_W, HEAT_H) if heat_frame is not None else make_blank_sized(
            "SGBM heatmap waiting", HEAT_W, HEAT_H
        )

        self._left_photo = frame_to_photo(left_img)
        self._right_photo = frame_to_photo(right_img)
        self._heat_photo = frame_to_photo(heat_img)
        self.left_label.configure(image=self._left_photo)
        self.right_label.configure(image=self._right_photo)
        self.heat_label.configure(image=self._heat_photo)
        self.left_status.set(self.left_worker.status())
        self.right_status.set(self.right_worker.status())
        dt_ms = self._pair_dt_ms(left, right)
        if dt_ms is None:
            self.pair_status.set("Latest dt: -")
        else:
            max_dt_ms = var_float(self.max_dt_ms, 80.0)
            status = "OK" if dt_ms <= max_dt_ms else "LECH"
            self.pair_status.set(f"Latest dt: {dt_ms:.1f}ms {status}")

        self.root.after(int(1000 / target_fps), self._tick)

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Temporary Tkinter viewer for two IP cameras")
    parser.add_argument("--left", default=DEFAULT_LEFT, help="Left camera index or URL")
    parser.add_argument("--right", default=DEFAULT_RIGHT, help="Right camera index or URL")
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS, help="Shared display FPS")
    parser.add_argument("--start-heatmap", dest="start_heatmap", action="store_true", default=False, help="Start realtime SGBM heatmap after startup")
    parser.add_argument("--no-start-heatmap", dest="start_heatmap", action="store_false", help="Do not auto-start realtime SGBM")
    parser.add_argument("--sgbm-fps", type=float, default=DEFAULT_SGBM_FPS)
    parser.add_argument("--sgbm-width", type=int, default=DEFAULT_SGBM_WIDTH)
    parser.add_argument("--sgbm-max-disp", type=int, default=128)
    parser.add_argument("--sgbm-block-size", type=int, default=5)
    parser.add_argument("--heatmap-mode", choices=HEATMAP_MODES, default="Center crop SGBM")
    parser.add_argument("--sgbm-preset", choices=tuple(SGBM_PRESETS.keys()), default="Fast")
    parser.add_argument("--no-stabilize", action="store_true", help="Disable realtime CLAHE/blur and heatmap smoothing")
    parser.add_argument("--rectify-landmarks", action="store_true", help="Try uncalibrated face-landmark rectification before SGBM")
    parser.add_argument("--label", default="real_face_normal")
    parser.add_argument("--subject", default="anon_001")
    parser.add_argument("--baseline-mm", default="100")
    parser.add_argument("--distance-mm", default="500")
    parser.add_argument("--notes", default="")
    parser.add_argument("--max-dt-ms", type=float, default=80.0)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--interval-ms", type=int, default=500)
    parser.add_argument("--autostart", dest="autostart", action="store_true", default=True)
    parser.add_argument("--no-autostart", dest="autostart", action="store_false")
    parser.add_argument("--auto-save-count", type=int, default=0)
    parser.add_argument("--auto-save-delay-ms", type=int, default=3000)
    parser.add_argument("--auto-save-allow-bad-dt", action="store_true")
    parser.add_argument("--auto-close", action="store_true")
    parser.add_argument("--auto-timeout-ms", type=int, default=0)
    args = parser.parse_args()

    root = tk.Tk()
    root.minsize(960, 560)
    DualIpCameraApp(root, args.left, args.right, args.target_fps, args)
    root.mainloop()


if __name__ == "__main__":
    main()

