"""
Stereo camera alignment-only Tkinter tool.

Run:
    python scripts/dual_ip_camera_alignment_tkinter.py
    python scripts/dual_ip_camera_alignment_tkinter.py --left http://192.168.1.11:8080/video --right http://192.168.1.16:8081/video
"""
from __future__ import annotations

import argparse
import json
import os
import re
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEFT = os.getenv("DUAL_CAMERA_LEFT_SOURCE", "http://192.168.1.11:8080/video")
DEFAULT_RIGHT = os.getenv("DUAL_CAMERA_RIGHT_SOURCE", "http://192.168.1.16:8081/video")
DEFAULT_SAVE_ROOT = Path("tmp") / "dual_ip_camera_dataset"
FACE_MODEL_PATH = ROOT / "models" / "face_landmarker.task"
DISPLAY_W = 600
DISPLAY_H = 450
HISTORY_FRAMES = 30
ROTATION_OPTIONS = ("90 CW", "None", "90 CCW", "180")

_FACE_LANDMARKER = None
_FACE_LANDMARKER_ERROR = None


@dataclass
class FrameSnapshot:
    frame: np.ndarray
    received_wall: float
    received_perf: float
    seq: int
    source: str


@dataclass
class DisplayFrame:
    image: np.ndarray
    scale: float
    offset_x: int
    offset_y: int
    source_w: int
    source_h: int


def parse_source(value: str) -> int | str:
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return value


def safe_name(value: str, fallback: str = "unlabeled") -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    value = value.strip("._-")
    return value or fallback


def rotate_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "90 CW":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "90 CCW":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def fit_frame(frame: np.ndarray, width: int = DISPLAY_W, height: int = DISPLAY_H) -> DisplayFrame:
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return DisplayFrame(np.zeros((height, width, 3), dtype=np.uint8), 1.0, 0, 0, width, height)
    scale = min(width / w, height / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return DisplayFrame(canvas, scale, x, y, w, h)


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


def detect_face_box(frame_bgr: np.ndarray) -> dict:
    import mediapipe as mp

    landmarker = _get_face_landmarker()
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        raise RuntimeError("No face detected")
    pts = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pad = 0.08 * max(x1 - x0, y1 - y0)
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)
    return {
        "ok": True,
        "x0": float(x0),
        "y0": float(y0),
        "x1": float(x1),
        "y1": float(y1),
        "cx_norm": float(((x0 + x1) * 0.5) / max(w, 1)),
        "cy_norm": float(((y0 + y1) * 0.5) / max(h, 1)),
        "h_norm": float((y1 - y0) / max(h, 1)),
        "w_norm": float((x1 - x0) / max(w, 1)),
    }


def draw_base_guide(display: DisplayFrame, title: str) -> np.ndarray:
    out = display.image.copy()
    h, w = out.shape[:2]
    for frac in (0.20, 0.35, 0.50, 0.65, 0.80):
        y = int(h * frac)
        cv2.line(out, (0, y), (w, y), (70, 95, 95), 1)
        cv2.putText(out, f"{int(frac * 100)}%", (6, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 145, 145), 1)
    for frac in (0.33, 0.50, 0.67):
        x = int(w * frac)
        cv2.line(out, (x, 0), (x, h), (45, 65, 65), 1)
    x0, y0 = int(w * 0.30), int(h * 0.16)
    x1, y1 = int(w * 0.70), int(h * 0.88)
    cx, cy = w // 2, h // 2
    cv2.rectangle(out, (x0, y0), (x1, y1), (70, 190, 255), 2)
    cv2.line(out, (cx - 22, cy), (cx + 22, cy), (70, 190, 255), 2)
    cv2.line(out, (cx, cy - 22), (cx, cy + 22), (70, 190, 255), 2)
    cv2.putText(out, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return out


def draw_face_box(out: np.ndarray, display: DisplayFrame, face: dict | None) -> np.ndarray:
    if not face or not face.get("ok"):
        cv2.putText(out, "face: not detected", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 150, 255), 2)
        return out
    sx, ox, oy = display.scale, display.offset_x, display.offset_y
    x0 = int(face["x0"] * sx + ox)
    y0 = int(face["y0"] * sx + oy)
    x1 = int(face["x1"] * sx + ox)
    y1 = int(face["y1"] * sx + oy)
    cx = int((x0 + x1) * 0.5)
    cy = int((y0 + y1) * 0.5)
    cv2.rectangle(out, (x0, y0), (x1, y1), (50, 230, 120), 2)
    cv2.line(out, (0, cy), (out.shape[1], cy), (50, 230, 120), 1)
    cv2.line(out, (cx, 0), (cx, out.shape[0]), (50, 230, 120), 1)
    cv2.circle(out, (cx, cy), 5, (50, 230, 120), -1)
    return out


def alignment_text(
    left_face: dict | None,
    right_face: dict | None,
    dt_ms: float | None,
    max_dt_ms: float,
) -> tuple[str, str]:
    if dt_ms is None:
        return "ALIGN: waiting for frames", "Doi ca 2 camera co frame moi."
    if dt_ms > max_dt_ms:
        return (
            f"ALIGN WAIT: frame dt={dt_ms:.1f}ms > {max_dt_ms:.0f}ms",
            "Chua capture voi pair nay: 1 camera dang lag/buffer. Doi dt OK roi bam Capture Pair.",
        )
    if not left_face or not left_face.get("ok") or not right_face or not right_face.get("ok"):
        return "ALIGN: chua detect du 2 mat", "Canh mat vao khung giua, nhin thang, giu 2 phone ngang hang."

    dy_pct = (left_face["cy_norm"] - right_face["cy_norm"]) * 100.0
    dx_pct = (left_face["cx_norm"] - right_face["cx_norm"]) * 100.0
    scale_ratio = left_face["h_norm"] / max(right_face["h_norm"], 1e-6)
    y_ok = abs(dy_pct) <= 2.0
    scale_ok = abs(scale_ratio - 1.0) <= 0.10
    center_ok = abs(left_face["cx_norm"] - 0.5) <= 0.12 and abs(right_face["cx_norm"] - 0.5) <= 0.12
    verdict = "GOOD" if y_ok and scale_ok and center_ok else "ADJUST"
    line1 = (
        f"ALIGN {verdict}: dy={dy_pct:+.1f}% dx={dx_pct:+.1f}% "
        f"scale L/R={scale_ratio:.2f} dt={dt_ms:.1f}ms"
    )
    hints = []
    if not y_ok:
        hints.append("chinh cao/thap de 2 duong ngang xanh cat mat cung vi tri")
    if not scale_ok:
        hints.append("dua 2 phone cung khoang cach/goc, face size phai gan bang nhau")
    if not center_ok:
        hints.append("dua mat vao giua ca 2 khung")
    if not hints:
        hints.append("co the Capture Pair de tinh offline")
    return line1, "; ".join(hints)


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
        self.thread = threading.Thread(target=self._loop, daemon=True, name=f"align-{self.name}-camera")
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None
        self._release()
        with self.lock:
            self.frame = None
            self.history.clear()
            self.error = "stopped"
            self.fps = 0.0

    def snapshot(self) -> FrameSnapshot | None:
        with self.lock:
            if self.frame is None:
                return None
            return FrameSnapshot(self.frame.copy(), self.frame_received_wall, self.frame_received_perf, self.frame_seq, self.source_text)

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
                self.history.append(FrameSnapshot(frame.copy(), received_wall, received_perf, self.frame_seq, self.source_text))
                self.error = "ok"
            frames += 1
            now = time.time()
            if now - start >= 1.0:
                with self.lock:
                    self.fps = frames / max(now - start, 1e-6)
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


class AlignmentApp:
    def __init__(self, root: tk.Tk, left: str, right: str, target_fps: float):
        self.root = root
        self.root.title("Stereo Camera Alignment Guide")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.left_url = tk.StringVar(value=left)
        self.right_url = tk.StringVar(value=right)
        self.left_rotation = tk.StringVar(value="90 CW")
        self.right_rotation = tk.StringVar(value="90 CW")
        self.target_fps = tk.DoubleVar(value=target_fps)
        self.label = tk.StringVar(value="real_face_normal")
        self.subject_id = tk.StringVar(value="anon_001")
        self.baseline_mm = tk.StringVar(value="100")
        self.max_dt_ms = tk.DoubleVar(value=80.0)
        self.face_metrics = tk.BooleanVar(value=True)
        self.only_dt_ok = tk.BooleanVar(value=True)
        self.left_status = tk.StringVar(value="stopped")
        self.right_status = tk.StringVar(value="stopped")
        self.pair_status = tk.StringVar(value="Latest dt: -")
        self.align_status = tk.StringVar(value="ALIGN: waiting")
        self.hint_status = tk.StringVar(value="Start camera, canh mat vao khung giua ca 2 ben.")
        self.message = tk.StringVar(value="Tool nay chi de can chinh va Capture Pair, khong tinh depth realtime.")

        self.left_worker = CameraWorker("left", self.left_url.get)
        self.right_worker = CameraWorker("right", self.right_url.get)
        self._left_photo: tk.PhotoImage | None = None
        self._right_photo: tk.PhotoImage | None = None
        self._save_index = 0
        self._last_detect_time = 0.0
        self._left_face: dict | None = None
        self._right_face: dict | None = None

        self._build_ui()
        self.root.after(300, self.start)
        self._tick()

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)

        controls = ttk.Frame(self.root, padding=10)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew")
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        ttk.Label(controls, text="Left").grid(row=0, column=0, padx=(0, 6), sticky="w")
        ttk.Entry(controls, textvariable=self.left_url).grid(row=0, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(controls, text="Right").grid(row=0, column=2, padx=(0, 6), sticky="w")
        ttk.Entry(controls, textvariable=self.right_url).grid(row=0, column=3, sticky="ew", padx=(0, 10))
        ttk.Button(controls, text="Start", command=self.start).grid(row=0, column=4, padx=2)
        ttk.Button(controls, text="Stop", command=self.stop).grid(row=0, column=5, padx=2)
        ttk.Button(controls, text="Capture Pair", command=self.capture_pair).grid(row=0, column=6, padx=2)

        ttk.Label(controls, text="Left rotate").grid(row=1, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Combobox(controls, textvariable=self.left_rotation, values=ROTATION_OPTIONS, width=10, state="readonly").grid(row=1, column=1, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Right rotate").grid(row=1, column=2, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Combobox(controls, textvariable=self.right_rotation, values=ROTATION_OPTIONS, width=10, state="readonly").grid(row=1, column=3, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="FPS").grid(row=1, column=4, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Spinbox(controls, from_=1, to=30, increment=1, textvariable=self.target_fps, width=6).grid(row=1, column=5, sticky="w", pady=(8, 0))
        ttk.Checkbutton(controls, text="Face metrics", variable=self.face_metrics).grid(row=1, column=6, sticky="w", pady=(8, 0))

        ttk.Label(controls, text="Label").grid(row=2, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Entry(controls, textvariable=self.label, width=18).grid(row=2, column=1, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Subject").grid(row=2, column=2, padx=(0, 6), pady=(8, 0), sticky="w")
        ttk.Entry(controls, textvariable=self.subject_id, width=12).grid(row=2, column=3, sticky="w", pady=(8, 0))
        ttk.Label(controls, text="Baseline mm").grid(row=2, column=4, padx=(8, 6), pady=(8, 0), sticky="e")
        ttk.Entry(controls, textvariable=self.baseline_mm, width=8).grid(row=2, column=5, sticky="w", pady=(8, 0))
        ttk.Checkbutton(controls, text="Only save dt_ok", variable=self.only_dt_ok).grid(row=2, column=6, sticky="w", pady=(8, 0))

        self.left_label = ttk.Label(self.root)
        self.left_label.grid(row=1, column=0, sticky="nsew", padx=(10, 5), pady=8)
        self.right_label = ttk.Label(self.root)
        self.right_label.grid(row=1, column=1, sticky="nsew", padx=(5, 10), pady=8)

        status = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        status.grid(row=2, column=0, columnspan=2, sticky="ew")
        status.columnconfigure(1, weight=1)
        status.columnconfigure(3, weight=1)
        ttk.Label(status, text="Left:").grid(row=0, column=0, sticky="w")
        ttk.Label(status, textvariable=self.left_status).grid(row=0, column=1, sticky="w")
        ttk.Label(status, text="Right:").grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Label(status, textvariable=self.right_status).grid(row=0, column=3, sticky="w")
        ttk.Label(status, textvariable=self.pair_status).grid(row=0, column=4, sticky="w", padx=(12, 0))
        ttk.Label(status, textvariable=self.align_status).grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        ttk.Label(status, textvariable=self.hint_status).grid(row=2, column=0, columnspan=5, sticky="w", pady=(4, 0))
        ttk.Label(status, textvariable=self.message).grid(row=3, column=0, columnspan=5, sticky="w", pady=(4, 0))

    def start(self):
        self.stop()
        self.left_worker.start()
        self.right_worker.start()
        self.message.set("Dang mo 2 camera alignment-only...")

    def stop(self):
        self.left_worker.stop()
        self.right_worker.stop()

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

    def capture_pair(self):
        left, right = self._best_pair_from_history()
        if left is None or right is None:
            self.message.set("Chua co du frame trai/phai de capture.")
            return
        dt_ms = self._pair_dt_ms(left, right) or 0.0
        max_dt_ms = float(self.max_dt_ms.get())
        dt_ok = dt_ms <= max_dt_ms
        if self.only_dt_ok.get() and not dt_ok:
            self.message.set(f"Khong luu: dt={dt_ms:.1f}ms > {max_dt_ms:.0f}ms. Doi Latest dt OK roi capture lai.")
            return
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
            "left_shape": list(left_frame.shape),
            "right_shape": list(right_frame.shape),
            "alignment_left_face": self._left_face,
            "alignment_right_face": self._right_face,
            "alignment_status": self.align_status.get(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        with (out_root / "metadata.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        status = "OK" if dt_ok else "LECH"
        self.message.set(f"Captured {sample_id} ({status}, dt={dt_ms:.1f}ms) -> {left_path.parent}")

    def _update_face_metrics(self, left_frame: np.ndarray | None, right_frame: np.ndarray | None):
        if not self.face_metrics.get() or left_frame is None or right_frame is None:
            self._left_face = None
            self._right_face = None
            return
        now = time.time()
        if now - self._last_detect_time < 0.6:
            return
        self._last_detect_time = now
        try:
            self._left_face = detect_face_box(left_frame)
        except Exception as exc:
            self._left_face = {"ok": False, "error": str(exc)}
        try:
            self._right_face = detect_face_box(right_frame)
        except Exception as exc:
            self._right_face = {"ok": False, "error": str(exc)}

    def _tick(self):
        target_fps = max(1.0, min(30.0, float(self.target_fps.get())))
        left = self.left_worker.snapshot()
        right = self.right_worker.snapshot()
        left_frame = rotate_frame(left.frame, self.left_rotation.get()) if left is not None else None
        right_frame = rotate_frame(right.frame, self.right_rotation.get()) if right is not None else None
        self._update_face_metrics(left_frame, right_frame)

        if left_frame is not None:
            left_display = fit_frame(left_frame)
            left_img = draw_base_guide(left_display, "left")
            left_img = draw_face_box(left_img, left_display, self._left_face)
        else:
            left_img = make_blank("LEFT: waiting")
        if right_frame is not None:
            right_display = fit_frame(right_frame)
            right_img = draw_base_guide(right_display, "right")
            right_img = draw_face_box(right_img, right_display, self._right_face)
        else:
            right_img = make_blank("RIGHT: waiting")

        dt_ms = self._pair_dt_ms(left, right)
        max_dt_ms = float(self.max_dt_ms.get())
        align_line, hint_line = alignment_text(self._left_face, self._right_face, dt_ms, max_dt_ms)
        color = (60, 230, 110) if "GOOD" in align_line else (80, 160, 255)
        for img in (left_img, right_img):
            cv2.rectangle(img, (0, img.shape[0] - 36), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
            cv2.putText(img, align_line[:80], (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        self._left_photo = frame_to_photo(left_img)
        self._right_photo = frame_to_photo(right_img)
        self.left_label.configure(image=self._left_photo)
        self.right_label.configure(image=self._right_photo)
        self.left_status.set(self.left_worker.status())
        self.right_status.set(self.right_worker.status())
        if dt_ms is None:
            self.pair_status.set("Latest dt: -")
        else:
            status = "OK" if dt_ms <= float(self.max_dt_ms.get()) else "LECH"
            self.pair_status.set(f"Latest dt: {dt_ms:.1f}ms {status}")
        self.align_status.set(align_line)
        self.hint_status.set(hint_line)
        self.root.after(int(1000 / target_fps), self._tick)

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Alignment-only Tkinter guide for two IP cameras")
    parser.add_argument("--left", default=DEFAULT_LEFT)
    parser.add_argument("--right", default=DEFAULT_RIGHT)
    parser.add_argument("--target-fps", type=float, default=6.0)
    args = parser.parse_args()

    root = tk.Tk()
    root.minsize(1120, 620)
    AlignmentApp(root, args.left, args.right, args.target_fps)
    root.mainloop()


if __name__ == "__main__":
    main()

