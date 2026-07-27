from __future__ import annotations

import argparse
import logging
import time
from typing import Any

import cv2
import requests

from edge.active_ir import calc_active_ir_liveness, make_fake_active_ir_pair
from edge.capture import VideoSource
from edge.face_detector import FaceDetector
from edge.fusion import make_decision
from edge.ir_led import IrLedController
from edge.quality import calc_rgb_quality, crop_roi
from edge.utils import load_config, parse_video_source
from edge.visualization import build_preview


LOGGER = logging.getLogger("edge")


def _sync_score(rgb_timestamp_ms: int, ir_timestamp_ms: int) -> float:
    delta = abs(rgb_timestamp_ms - ir_timestamp_ms)
    return max(0.0, 1.0 - (delta / 250.0))


def _encode_jpeg(frame, quality: int = 85) -> bytes | None:
    success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        return None
    return buffer.tobytes()


def upload_to_cloud(config: dict, rgb_frame, ir_frame, rgb_box, ir_box) -> dict[str, Any] | None:
    cloud_config = config.get("cloud", {})
    if not cloud_config.get("enabled", False):
        return None

    rgb_crop = crop_roi(rgb_frame, rgb_box)
    ir_crop = crop_roi(ir_frame, ir_box)
    rgb_jpeg = _encode_jpeg(rgb_crop)
    ir_jpeg = _encode_jpeg(ir_crop)
    if rgb_jpeg is None or ir_jpeg is None:
        LOGGER.warning("Cloud upload skipped: could not encode crops")
        return None

    files = [
        ("files", ("rgb.jpg", rgb_jpeg, "image/jpeg")),
        ("files", ("ir.jpg", ir_jpeg, "image/jpeg")),
    ]
    data = {"device_id": config.get("device", {}).get("id", "unknown-device")}
    try:
        response = requests.post(
            cloud_config.get("verify_url", "http://127.0.0.1:8000/verify"),
            data=data,
            files=files,
            timeout=float(cloud_config.get("timeout_seconds", 10)),
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        LOGGER.warning("Cloud upload failed: %s", exc)
        return None


def run(config: dict) -> None:
    input_config = config.get("input", {})
    width = int(input_config.get("width", 640))
    height = int(input_config.get("height", 480))
    fps = int(input_config.get("fps", 15))
    use_fake_ir = bool(input_config.get("use_fake_ir", True))
    mirror = bool(input_config.get("mirror", False))

    rgb_source = VideoSource(input_config.get("rgb_source", 0), width, height, fps)
    ir_source = None
    if not use_fake_ir and input_config.get("ir_source") is not None:
        ir_source = VideoSource(input_config.get("ir_source"), width, height, fps)
    ir_led = IrLedController(config.get("ir_led", {}))
    led_settle_seconds = float(config.get("ir_led", {}).get("settle_ms", 60)) / 1000.0

    detector = FaceDetector(
        config.get("face_detection", {}).get("backend", "haar"),
        int(config.get("face_detection", {}).get("min_face_size", 80)),
        config.get("face_detection", {}).get("model_path"),
        float(config.get("face_detection", {}).get("score_threshold", 0.7)),
        float(config.get("face_detection", {}).get("nms_threshold", 0.3)),
        int(config.get("face_detection", {}).get("top_k", 5000)),
        tuple(config.get("face_detection", {}).get("input_size", [320, 320])),
    )

    show_preview = bool(config.get("runtime", {}).get("show_preview", True))
    log_interval_seconds = float(config.get("runtime", {}).get("log_interval_seconds", 1))
    next_log = 0.0

    try:
        while True:
            rgb_ok, rgb_frame, rgb_ts = rgb_source.read()
            if not rgb_ok or rgb_frame is None:
                LOGGER.error("Could not read RGB frame from source")
                break
            if mirror:
                rgb_frame = cv2.flip(rgb_frame, 1)

            if ir_source is None:
                ir_off_frame, ir_on_frame = make_fake_active_ir_pair(rgb_frame)
                ir_ts = rgb_ts
            else:
                ir_led.off()
                if led_settle_seconds > 0:
                    time.sleep(led_settle_seconds)
                ir_off_ok, ir_off_frame, ir_off_ts = ir_source.read()

                ir_led.on()
                if led_settle_seconds > 0:
                    time.sleep(led_settle_seconds)
                ir_on_ok, ir_on_frame, ir_on_ts = ir_source.read()
                ir_led.off()

                if not ir_off_ok or ir_off_frame is None or not ir_on_ok or ir_on_frame is None:
                    LOGGER.error("Could not read active IR off/on frame pair from source")
                    break
                if mirror:
                    ir_off_frame = cv2.flip(ir_off_frame, 1)
                    ir_on_frame = cv2.flip(ir_on_frame, 1)
                ir_ts = ir_on_ts

            rgb_detection = detector.detect_largest_detail(rgb_frame)
            ir_detection = detector.detect_largest_detail(ir_on_frame)
            rgb_box = rgb_detection["box"]
            ir_box = ir_detection["box"]

            rgb_scores = calc_rgb_quality(rgb_frame, rgb_box, config.get("quality", {}))
            ir_scores = calc_active_ir_liveness(
                ir_off_frame,
                ir_on_frame,
                rgb_box,
                ir_box,
                config.get("ir_liveness", {}),
            )
            sync = _sync_score(rgb_ts, ir_ts)
            decision = make_decision(
                rgb_scores["rgb_quality"],
                ir_scores["ir_liveness"],
                sync,
                config.get("fusion", {}),
            )

            scores = {
                **rgb_scores,
                **ir_scores,
                **decision,
                "sync_score": sync,
                "face_confidence": rgb_detection["confidence"],
            }

            if decision["decision"] in {"PASS", "RETRY"}:
                cloud_response = upload_to_cloud(config, rgb_frame, ir_on_frame, rgb_box, ir_box or rgb_box)
                if cloud_response is not None:
                    LOGGER.info("Cloud response: %s", cloud_response)

            current_time = time.time()
            if current_time >= next_log:
                LOGGER.info(
                    "decision=%s final=%.2f rgb=%.2f ir=%.2f delta=%.1f sync=%.2f reason=%s",
                    decision["decision"],
                    decision["final_score"],
                    rgb_scores["rgb_quality"],
                    ir_scores["ir_liveness"],
                    ir_scores["delta_ir"],
                    sync,
                    decision["reason"],
                )
                next_log = current_time + log_interval_seconds

            if show_preview:
                preview = build_preview(
                    rgb_frame,
                    ir_on_frame,
                    rgb_box,
                    ir_box or rgb_box,
                    scores,
                    rgb_detection["landmarks"],
                    detector.backend,
                    rgb_detection["confidence"],
                )
                cv2.imshow("RGB + IR Attendance MVP", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
    finally:
        rgb_source.release()
        if ir_source is not None:
            ir_source.release()
        ir_led.close()
        if show_preview:
            cv2.destroyAllWindows()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RGB + IR attendance edge MVP")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--rgb", default=None, help="Override RGB source")
    parser.add_argument("--ir", default=None, help="Override IR source")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args()
    try:
        config = load_config(args.config)
        if args.rgb is not None:
            config.setdefault("input", {})["rgb_source"] = parse_video_source(args.rgb)
        if args.ir is not None:
            config.setdefault("input", {})["ir_source"] = parse_video_source(args.ir)
            config["input"]["use_fake_ir"] = False
        if args.no_preview:
            config.setdefault("runtime", {})["show_preview"] = False
        run(config)
    except Exception as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
