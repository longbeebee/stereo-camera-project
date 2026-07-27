from __future__ import annotations

import argparse
import logging
import time
import uuid
from collections import deque
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from edge.active_ir import calc_active_ir_liveness
from edge.attendance import AttendanceStore
from edge.depth import calc_depth_liveness, decode_float32_depth, orient_depth_to_rgb
from edge.face_detector import FaceDetector
from edge.face_validation import validate_face_detection
from edge.fusion import make_decision
from edge.identity import LocalIdentityService
from edge.liveness import calc_ir_liveness
from edge.quality import calc_rgb_quality
from edge.utils import clamp, load_config, now_ms


DEFAULT_CONFIG_PATH = "configs/default.yaml"
LOGGER = logging.getLogger("uvicorn.error")


def decode_image(content: bytes) -> np.ndarray | None:
    if not content:
        return None
    encoded = np.frombuffer(content, dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def sync_score(rgb_timestamp_ms: int | None, ir_timestamp_ms: int | None) -> tuple[float, int | None]:
    if rgb_timestamp_ms is None or ir_timestamp_ms is None:
        return 1.0, None
    delta_ms = abs(rgb_timestamp_ms - ir_timestamp_ms)
    return max(0.0, 1.0 - (delta_ms / 250.0)), delta_ms


def _box_payload(box) -> dict[str, int] | None:
    if box is None:
        return None
    x, y, width, height = box
    return {"x": x, "y": y, "width": width, "height": height}


def _round_scores(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in values.items()
    }


def _guidance(decision: str, reason: str, rgb_scores: dict, ir_scores: dict) -> list[str]:
    guidance: list[str] = []
    if rgb_scores.get("rgb_quality", 0.0) < 0.5:
        guidance.append("Keep the face centered, improve lighting, and hold the camera steady.")
    if ir_scores.get("ir_liveness", 0.0) < 0.6:
        guidance.append("Check the IR frame, face alignment, and active IR illumination.")
    if decision == "PASS":
        guidance.append("Capture validation passed; identity verification is the next required step.")
    elif not guidance:
        guidance.append(f"Capture was not accepted: {reason}.")
    return guidance


def _iphone_guidance(decision: str, reason: str, rgb_scores: dict) -> list[str]:
    if reason == "ir_liveness_below_pass_minimum":
        return [
            "Look straight at the TrueDepth camera and keep your complete face visible.",
            "Do not use a face photo, television, monitor, or phone screen.",
        ]
    if reason == "depth_not_provided":
        return ["Enable Send depth in the iPhone app and try again."]
    if reason == "face_depth_coverage_too_low":
        return ["Keep the complete face inside the frame and move to a valid TrueDepth distance."]
    if reason == "face_not_detected":
        return ["Center your complete face in front of the camera and look straight ahead."]
    if rgb_scores.get("rgb_quality", 0.0) < 0.70:
        return ["Improve lighting, hold the camera steady, and keep the face in focus."]
    if decision != "PASS":
        return [f"Capture was not accepted: {reason}."]
    return ["RGB quality and 3D face depth validation passed."]


def _iphone_app_result(
    decision: str,
    secure_gate: dict,
    identity: dict,
    attendance: dict,
) -> dict[str, Any]:
    if attendance.get("status") == "RECORDED":
        display_name = identity.get("displayName") or identity.get("userId") or "user"
        return {
            "status": "SUCCESS",
            "code": "ATTENDANCE_RECORDED",
            "title": "Attendance successful",
            "message": f"Attendance recorded for {display_name}.",
            "userId": identity.get("userId"),
            "displayName": identity.get("displayName"),
            "eventId": attendance.get("eventId"),
            "shouldContinueSending": False,
        }
    if attendance.get("reason") == "cooldown_active":
        display_name = identity.get("displayName") or identity.get("userId") or "user"
        return {
            "status": "SUCCESS",
            "code": "ATTENDANCE_ALREADY_RECORDED",
            "title": "Attendance already recorded",
            "message": f"Attendance for {display_name} was already recorded recently.",
            "userId": identity.get("userId"),
            "displayName": identity.get("displayName"),
            "eventId": attendance.get("eventId"),
            "shouldContinueSending": False,
        }
    if secure_gate.get("status") != "PASSED":
        return {
            "status": "PENDING" if decision == "RETRY" else "FAILED",
            "code": secure_gate.get("reason", "secure_gate_not_passed"),
            "title": "Face verification not ready",
            "message": "Keep your face centered and hold still until TrueDepth verification passes.",
            "userId": None,
            "displayName": None,
            "eventId": None,
            "shouldContinueSending": decision == "RETRY",
        }
    if identity.get("status") in {"UNAVAILABLE", "DISABLED"}:
        return {
            "status": "FAILED",
            "code": identity.get("reason", "identity_unavailable"),
            "title": "Identity verification unavailable",
            "message": "Identity verification is not available on this device.",
            "userId": None,
            "displayName": None,
            "eventId": None,
            "shouldContinueSending": True,
        }
    if not identity.get("matched"):
        return {
            "status": "FAILED",
            "code": identity.get("reason", "identity_not_matched"),
            "title": "Identity not recognized",
            "message": "Your face passed liveness verification but did not match an enrolled user.",
            "userId": identity.get("userId"),
            "displayName": identity.get("displayName"),
            "eventId": None,
            "shouldContinueSending": True,
        }
    return {
        "status": "FAILED",
        "code": attendance.get("reason", "attendance_not_recorded"),
        "title": "Attendance not recorded",
        "message": "Identity matched, but the attendance event could not be recorded.",
        "userId": identity.get("userId"),
        "displayName": identity.get("displayName"),
        "eventId": attendance.get("eventId"),
        "shouldContinueSending": True,
    }


class EdgeFrameProcessor:
    def __init__(self, config: dict, detector: FaceDetector | None = None):
        self.config = config
        face_config = config.get("face_detection", {})
        self.detector = detector or FaceDetector(
            face_config.get("backend", "haar"),
            int(face_config.get("min_face_size", 80)),
            face_config.get("model_path"),
            float(face_config.get("score_threshold", 0.7)),
            float(face_config.get("nms_threshold", 0.3)),
            int(face_config.get("top_k", 5000)),
            tuple(face_config.get("input_size", [320, 320])),
        )

    def process(
        self,
        rgb_frame: np.ndarray,
        ir_on_frame: np.ndarray,
        ir_off_frame: np.ndarray | None = None,
        rgb_timestamp_ms: int | None = None,
        ir_timestamp_ms: int | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        stage_ms: dict[str, float] = {}

        stage_started = time.perf_counter()
        rgb_detection = self.detector.detect_largest_detail(rgb_frame)
        ir_detection = self.detector.detect_largest_detail(ir_on_frame)
        stage_ms["faceDetection"] = (time.perf_counter() - stage_started) * 1000.0

        stage_started = time.perf_counter()
        rgb_scores = calc_rgb_quality(
            rgb_frame,
            rgb_detection["box"],
            self.config.get("quality", {}),
        )
        stage_ms["rgbQuality"] = (time.perf_counter() - stage_started) * 1000.0

        stage_started = time.perf_counter()
        if ir_off_frame is not None:
            ir_scores = calc_active_ir_liveness(
                ir_off_frame,
                ir_on_frame,
                rgb_detection["box"],
                ir_detection["box"],
                self.config.get("ir_liveness", {}),
            )
            liveness_mode = "ACTIVE_IR_OFF_ON"
        else:
            ir_scores = calc_ir_liveness(
                ir_on_frame,
                rgb_detection["box"],
                ir_detection["box"],
                self.config.get("ir_liveness", {}),
            )
            liveness_mode = "STATIC_IR"
        stage_ms["liveness"] = (time.perf_counter() - stage_started) * 1000.0

        sync, timestamp_delta_ms = sync_score(rgb_timestamp_ms, ir_timestamp_ms)
        decision = make_decision(
            rgb_scores["rgb_quality"],
            ir_scores["ir_liveness"],
            sync,
            self.config.get("fusion", {}),
        )
        fusion_config = self.config.get("fusion", {})
        total_ms = (time.perf_counter() - started) * 1000.0

        face_found = rgb_detection["box"] is not None
        ir_face_found = ir_detection["box"] is not None
        response = {
            "processingStatus": "COMPLETED",
            "captureDecision": decision["decision"],
            "reason": decision["reason"],
            "face": {
                "detected": face_found,
                "confidence": rgb_detection["confidence"],
                "box": _box_payload(rgb_detection["box"]),
                "landmarks": [
                    {"x": point[0], "y": point[1]}
                    for point in rgb_detection["landmarks"]
                ],
            },
            "irFace": {
                "detected": ir_face_found,
                "box": _box_payload(ir_detection["box"]),
            },
            "scores": {
                "rgb": _round_scores(rgb_scores),
                "liveness": _round_scores(ir_scores),
                "syncScore": round(sync, 4),
                "finalScore": round(decision["final_score"], 4),
            },
            "thresholds": {
                "pass": float(fusion_config.get("pass_threshold", 0.70)),
                "retry": float(fusion_config.get("retry_threshold", 0.50)),
                "minimumIrLivenessForPass": float(
                    fusion_config.get("min_ir_liveness_for_pass", 0.60)
                ),
                "maximumTimestampDeltaMs": 250,
            },
            "capture": {
                "rgb": {"width": int(rgb_frame.shape[1]), "height": int(rgb_frame.shape[0])},
                "ir": {"width": int(ir_on_frame.shape[1]), "height": int(ir_on_frame.shape[0])},
                "livenessMode": liveness_mode,
                "rgbTimestampMs": rgb_timestamp_ms,
                "irTimestampMs": ir_timestamp_ms,
                "timestampDeltaMs": timestamp_delta_ms,
                "timestampsProvided": timestamp_delta_ms is not None,
            },
            "timingMs": {
                **{key: round(value, 2) for key, value in stage_ms.items()},
                "total": round(total_ms, 2),
            },
            "identity": {
                "status": "NOT_IMPLEMENTED",
                "matched": False,
                "userId": None,
                "score": None,
            },
            "attendance": {
                "status": "NOT_SENT",
                "reason": "identity_verification_not_implemented",
                "cloudResponse": None,
            },
            "guidance": _guidance(decision["decision"], decision["reason"], rgb_scores, ir_scores),
        }
        return response


class IPhoneFrameProcessor:
    def __init__(
        self,
        config: dict,
        detector: FaceDetector | None = None,
        identity_service=None,
        attendance_store: AttendanceStore | None = None,
        device_id: str = "unknown-device",
    ):
        self.config = config
        self.identity_service = identity_service
        self.attendance_store = attendance_store
        self.device_id = device_id
        temporal_config = config.get("temporal_liveness", {})
        self.required_consecutive_passes = int(temporal_config.get("required_consecutive_passes", 5))
        self.failure_tolerance = int(temporal_config.get("failure_tolerance_frames", 1))
        self.pass_streak = 0
        self.fail_streak = 0
        self.stable_live = False
        self.recent_raw_decisions: deque[str] = deque(
            maxlen=int(temporal_config.get("window_frames", 7))
        )
        face_config = config.get("face_detection", {})
        self.detector = detector or FaceDetector(
            face_config.get("backend", "haar"),
            int(face_config.get("min_face_size", 80)),
            face_config.get("model_path"),
            float(face_config.get("score_threshold", 0.7)),
            float(face_config.get("nms_threshold", 0.3)),
            int(face_config.get("top_k", 5000)),
            tuple(face_config.get("input_size", [320, 320])),
        )

    def process(self, rgb_frame: np.ndarray, depth_map: np.ndarray | None) -> dict[str, Any]:
        started = time.perf_counter()
        detection_started = time.perf_counter()
        detection = self.detector.detect_largest_detail(rgb_frame)
        face_validation = validate_face_detection(
            detection,
            rgb_frame.shape,
            self.config.get("face_validation", {}),
        )
        detection_ms = (time.perf_counter() - detection_started) * 1000.0

        quality_started = time.perf_counter()
        rgb_scores = calc_rgb_quality(rgb_frame, detection["box"], self.config.get("quality", {}))
        quality_ms = (time.perf_counter() - quality_started) * 1000.0

        depth_started = time.perf_counter()
        depth_orientation = "not_provided"
        oriented_depth_map = depth_map
        if depth_map is None:
            depth_scores = None
            depth_score = 0.0
        else:
            oriented_depth_map, depth_orientation = orient_depth_to_rgb(
                depth_map,
                rgb_frame.shape,
                self.config.get("depth_liveness", {}),
            )
            depth_scores = calc_depth_liveness(
                oriented_depth_map,
                rgb_frame.shape,
                detection["box"],
                self.config.get("depth_liveness", {}),
            )
            depth_score = depth_scores["depth_liveness"]
        depth_ms = (time.perf_counter() - depth_started) * 1000.0

        fusion_config = self.config.get("fusion", {})
        rgb_pass_threshold = float(fusion_config.get("pass_threshold", 0.70))
        rgb_retry_threshold = float(fusion_config.get("retry_threshold", 0.50))
        rgb_weight = float(fusion_config.get("rgb_quality_weight", 0.45))
        depth_weight = float(fusion_config.get("ir_liveness_weight", 0.40))
        final_score = (
            rgb_scores["rgb_quality"] * rgb_weight + depth_score * depth_weight
        ) / max(rgb_weight + depth_weight, 1e-6)
        decision = {"decision": "REJECT", "reason": "score_rejected", "final_score": clamp(final_score)}
        if depth_map is None:
            decision = {"decision": "RETRY", "reason": "depth_not_provided", "final_score": decision["final_score"]}
        elif not face_validation["valid"]:
            decision = {
                "decision": "RETRY",
                "reason": face_validation["reasons"][0],
                "final_score": decision["final_score"],
            }
        elif depth_scores is not None:
            minimum_depth_ratio = float(self.config.get("depth_liveness", {}).get("min_face_valid_ratio", 0.70))
            if depth_scores["face_valid_ratio"] < minimum_depth_ratio:
                decision = {
                    "decision": "RETRY",
                    "reason": "face_depth_coverage_too_low",
                    "final_score": decision["final_score"],
                }
            elif not depth_scores["liveness_passed"]:
                decision = {
                    "decision": "REJECT",
                    "reason": "ir_liveness_below_pass_minimum",
                    "final_score": decision["final_score"],
                }
            elif rgb_scores["rgb_quality"] >= rgb_pass_threshold:
                decision = {"decision": "PASS", "reason": "score_passed", "final_score": decision["final_score"]}
            elif rgb_scores["rgb_quality"] >= rgb_retry_threshold:
                decision = {"decision": "RETRY", "reason": "score_needs_retry", "final_score": decision["final_score"]}

        raw_decision = decision["decision"]
        raw_reason = decision["reason"]
        self.recent_raw_decisions.append(raw_decision)
        if raw_decision == "PASS":
            self.pass_streak += 1
            self.fail_streak = 0
            if self.pass_streak >= self.required_consecutive_passes:
                self.stable_live = True
            if not self.stable_live:
                decision = {
                    **decision,
                    "decision": "RETRY",
                    "reason": "temporal_liveness_warming_up",
                }
        else:
            self.pass_streak = 0
            self.fail_streak += 1
            grace_allowed = raw_reason not in {
                "depth_not_provided",
                "face_not_detected",
                "face_box_touches_image_edge",
                "required_landmarks_missing",
            }
            if self.stable_live and grace_allowed and self.fail_streak <= self.failure_tolerance:
                decision = {
                    **decision,
                    "decision": "PASS",
                    "reason": "temporal_liveness_grace",
                }
            else:
                self.stable_live = False

        secure_gate = {
            "status": "PASSED" if decision["decision"] == "PASS" else "FAILED",
            "method": "TRUEDEPTH_TEMPORAL_LIVENESS",
            "reason": decision["reason"],
        }
        identity = {
            "status": "SKIPPED",
            "matched": False,
            "userId": None,
            "displayName": None,
            "score": None,
            "reason": "secure_gate_not_passed",
        }
        attendance = {
            "status": "NOT_SENT",
            "reason": "secure_gate_not_passed",
            "cloudResponse": None,
        }
        if decision["decision"] == "PASS":
            if self.identity_service is None:
                identity = {
                    **identity,
                    "status": "DISABLED",
                    "reason": "identity_service_not_configured",
                }
                attendance = {
                    **attendance,
                    "status": "SKIPPED",
                    "reason": "identity_service_not_configured",
                }
            else:
                identity = self.identity_service.match(rgb_frame, detection)
                if identity.get("matched") and self.attendance_store is not None:
                    attendance = self.attendance_store.record_attendance(
                        str(identity["userId"]),
                        self.device_id,
                        float(identity.get("score") or 0.0),
                        float(decision["final_score"]),
                        float(depth_score),
                    )
                    attendance["cloudResponse"] = None
                elif identity.get("matched"):
                    attendance = {
                        "status": "FAILED",
                        "reason": "attendance_store_not_configured",
                        "cloudResponse": None,
                    }
                else:
                    attendance = {
                        "status": "SKIPPED",
                        "reason": identity.get("reason", "identity_not_matched"),
                        "cloudResponse": None,
                    }

        return {
            "processingStatus": "COMPLETED",
            "captureDecision": decision["decision"],
            "reason": decision["reason"],
            "secureGate": secure_gate,
            "appResult": _iphone_app_result(decision["decision"], secure_gate, identity, attendance),
            "face": {
                "detected": detection["box"] is not None and face_validation["valid"],
                "rawDetected": detection["box"] is not None,
                "valid": face_validation["valid"],
                "validationReasons": face_validation["reasons"],
                "validation": _round_scores({
                    key: value
                    for key, value in face_validation.items()
                    if key not in {"valid", "reasons"}
                }),
                "confidence": detection["confidence"],
                "box": _box_payload(detection["box"]),
                "landmarks": [{"x": x, "y": y} for x, y in detection["landmarks"]],
            },
            "scores": {
                "rgb": _round_scores(rgb_scores),
                "depth": _round_scores(depth_scores) if depth_scores is not None else None,
                "finalScore": round(decision["final_score"], 4),
            },
            "depthOrientation": depth_orientation,
            "orientedDepthSize": {
                "width": int(oriented_depth_map.shape[1]) if oriented_depth_map is not None else None,
                "height": int(oriented_depth_map.shape[0]) if oriented_depth_map is not None else None,
            },
            "temporal": {
                "rawDecision": raw_decision,
                "rawReason": raw_reason,
                "stableLive": self.stable_live,
                "passStreak": self.pass_streak,
                "failStreak": self.fail_streak,
                "requiredConsecutivePasses": self.required_consecutive_passes,
                "recentRawDecisions": list(self.recent_raw_decisions),
            },
            "timingMs": {
                "faceDetection": round(detection_ms, 2),
                "rgbQuality": round(quality_ms, 2),
                "depthAnalysis": round(depth_ms, 2),
                "total": round((time.perf_counter() - started) * 1000.0, 2),
            },
            "identity": identity,
            "attendance": attendance,
            "guidance": _iphone_guidance(decision["decision"], decision["reason"], rgb_scores),
        }


def create_app(config_path: str = DEFAULT_CONFIG_PATH) -> FastAPI:
    config = load_config(config_path)
    app = FastAPI(title="Pi 4 RGB + IR Edge API", version="1.0.0")
    app.state.processor = None
    app.state.iphone_processor = None
    attendance_config = config.get("attendance", {})
    app.state.attendance_store = AttendanceStore(
        attendance_config.get("db_path", "data/attendance.sqlite3"),
        int(attendance_config.get("cooldown_seconds", 60)),
    )
    app.state.identity_service = LocalIdentityService(
        config.get("identity", {}),
        app.state.attendance_store,
    )
    app.state.enroll_detector = None
    app.state.started_at_ms = now_ms()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "service": "pi4-edge-camera-api",
            "deviceId": config.get("device", {}).get("id", "unknown-device"),
            "uptimeMs": now_ms() - app.state.started_at_ms,
            "identity": app.state.identity_service.status(),
        }

    def get_enroll_detector() -> FaceDetector:
        if app.state.enroll_detector is None:
            face_config = config.get("face_detection", {})
            app.state.enroll_detector = FaceDetector(
                face_config.get("backend", "haar"),
                int(face_config.get("min_face_size", 80)),
                face_config.get("model_path"),
                float(face_config.get("score_threshold", 0.7)),
                float(face_config.get("nms_threshold", 0.3)),
                int(face_config.get("top_k", 5000)),
                tuple(face_config.get("input_size", [320, 320])),
            )
        return app.state.enroll_detector

    @app.get("/api/v1/users")
    def list_users() -> dict:
        return {"users": app.state.attendance_store.list_users()}

    @app.get("/api/v1/attendance/events")
    def list_attendance_events(limit: int = 50) -> dict:
        resolved_limit = max(1, min(int(limit), 500))
        return {"events": app.state.attendance_store.list_events(resolved_limit)}

    @app.post("/api/v1/users/enroll")
    async def enroll_user(
        user_id: str = Form(...),
        display_name: str = Form(...),
        rgb: UploadFile = File(...),
    ):
        request_started = time.perf_counter()
        rgb_frame = decode_image(await rgb.read())
        if rgb_frame is None:
            return JSONResponse(
                status_code=422,
                content={
                    "processingStatus": "REJECTED_INPUT",
                    "reason": "invalid_or_empty_rgb_image",
                    "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
                },
            )

        detector = get_enroll_detector()
        detection = detector.detect_largest_detail(rgb_frame)
        validation = validate_face_detection(
            detection,
            rgb_frame.shape,
            config.get("face_validation", {}),
        )
        if not validation["valid"]:
            return JSONResponse(
                status_code=422,
                content={
                    "processingStatus": "REJECTED_INPUT",
                    "reason": validation["reasons"][0],
                    "face": {
                        "detected": detection["box"] is not None,
                        "box": _box_payload(detection["box"]),
                        "confidence": detection["confidence"],
                        "validationReasons": validation["reasons"],
                    },
                    "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
                },
            )

        enrollment = app.state.identity_service.enroll(
            user_id.strip(),
            display_name.strip(),
            rgb_frame,
            detection,
        )
        if enrollment["status"] != "ENROLLED":
            return JSONResponse(
                status_code=409,
                content={
                    "processingStatus": "FAILED",
                    **enrollment,
                    "identity": app.state.identity_service.status(),
                    "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
                },
            )
        return {
            "processingStatus": "COMPLETED",
            **enrollment,
            "face": {
                "box": _box_payload(detection["box"]),
                "confidence": detection["confidence"],
            },
            "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
        }

    @app.post("/api/v1/camera/process")
    async def process_camera_frames(
        rgb: UploadFile = File(...),
        ir_on: UploadFile = File(...),
        ir_off: Optional[UploadFile] = File(None),
        request_id: Optional[str] = Form(None),
        rgb_timestamp_ms: Optional[int] = Form(None),
        ir_timestamp_ms: Optional[int] = Form(None),
    ):
        resolved_request_id = request_id or str(uuid.uuid4())
        request_started = time.perf_counter()
        rgb_content = await rgb.read()
        ir_on_content = await ir_on.read()
        ir_off_content = await ir_off.read() if ir_off is not None else None

        rgb_frame = decode_image(rgb_content)
        ir_on_frame = decode_image(ir_on_content)
        ir_off_frame = decode_image(ir_off_content) if ir_off_content is not None else None
        invalid_fields = []
        if rgb_frame is None:
            invalid_fields.append("rgb")
        if ir_on_frame is None:
            invalid_fields.append("ir_on")
        if ir_off is not None and ir_off_frame is None:
            invalid_fields.append("ir_off")
        if invalid_fields:
            return JSONResponse(
                status_code=422,
                content={
                    "requestId": resolved_request_id,
                    "processingStatus": "REJECTED_INPUT",
                    "captureDecision": "REJECT",
                    "reason": "invalid_or_empty_image",
                    "invalidFields": invalid_fields,
                    "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
                },
            )

        try:
            if app.state.processor is None:
                app.state.processor = EdgeFrameProcessor(config)
            result = app.state.processor.process(
                rgb_frame,
                ir_on_frame,
                ir_off_frame,
                rgb_timestamp_ms,
                ir_timestamp_ms,
            )
        except Exception as exc:
            LOGGER.exception("camera_process requestId=%s processing_error", resolved_request_id)
            return JSONResponse(
                status_code=500,
                content={
                    "requestId": resolved_request_id,
                    "processingStatus": "FAILED",
                    "captureDecision": "REJECT",
                    "reason": "edge_processing_error",
                    "error": str(exc),
                    "timingMs": {"total": round((time.perf_counter() - request_started) * 1000.0, 2)},
                },
            )
        result.update({
            "requestId": resolved_request_id,
            "deviceId": config.get("device", {}).get("id", "unknown-device"),
            "serverTimestampMs": now_ms(),
        })
        result["timingMs"]["requestTotal"] = round(
            (time.perf_counter() - request_started) * 1000.0,
            2,
        )
        return result

    @app.post("/iphone-frame")
    async def process_iphone_frame(
        rgb: UploadFile = File(...),
        depth: Optional[UploadFile] = File(None),
        width: Optional[int] = Form(None),
        height: Optional[int] = Form(None),
        depth_format: Optional[str] = Form(None),
        timestamp_ms: Optional[int] = Form(None),
    ):
        request_id = str(uuid.uuid4())
        request_started = time.perf_counter()
        rgb_frame = decode_image(await rgb.read())
        if rgb_frame is None:
            return JSONResponse(
                status_code=422,
                content={
                    "requestId": request_id,
                    "processingStatus": "REJECTED_INPUT",
                    "captureDecision": "REJECT",
                    "reason": "invalid_or_empty_rgb_image",
                },
            )

        depth_map = None
        depth_bytes = 0
        if depth is not None:
            depth_content = await depth.read()
            depth_bytes = len(depth_content)
            if width is None or height is None:
                return JSONResponse(
                    status_code=422,
                    content={
                        "requestId": request_id,
                        "processingStatus": "REJECTED_INPUT",
                        "captureDecision": "REJECT",
                        "reason": "depth_dimensions_required",
                    },
                )
            if depth_format != "float32_meters":
                return JSONResponse(
                    status_code=422,
                    content={
                        "requestId": request_id,
                        "processingStatus": "REJECTED_INPUT",
                        "captureDecision": "REJECT",
                        "reason": "unsupported_depth_format",
                        "supportedDepthFormats": ["float32_meters"],
                    },
                )
            try:
                depth_map = decode_float32_depth(depth_content, width, height)
            except ValueError as exc:
                return JSONResponse(
                    status_code=422,
                    content={
                        "requestId": request_id,
                        "processingStatus": "REJECTED_INPUT",
                        "captureDecision": "REJECT",
                        "reason": "invalid_depth_payload",
                        "error": str(exc),
                    },
                )

        try:
            if app.state.iphone_processor is None:
                app.state.iphone_processor = IPhoneFrameProcessor(
                    config,
                    identity_service=app.state.identity_service,
                    attendance_store=app.state.attendance_store,
                    device_id=config.get("device", {}).get("id", "unknown-device"),
                )
            result = app.state.iphone_processor.process(rgb_frame, depth_map)
        except Exception as exc:
            LOGGER.exception("iphone_frame requestId=%s processing_error", request_id)
            return JSONResponse(
                status_code=500,
                content={
                    "requestId": request_id,
                    "processingStatus": "FAILED",
                    "captureDecision": "REJECT",
                    "reason": "edge_processing_error",
                    "error": str(exc),
                },
            )

        depth_debug = result.get("scores", {}).get("depth") or {}
        LOGGER.info(
            "iphone_frame requestId=%s rgbSize=%sx%s depthSize=%sx%s orientation=%s faceBox=%s depthRoi=%s "
            "valid=%.3f median=%s relief=%.4f std=%.4f liveness=%.3f raw=%s streak=%s decision=%s reason=%s",
            request_id,
            rgb_frame.shape[1],
            rgb_frame.shape[0],
            width,
            height,
            result.get("depthOrientation"),
            result.get("face", {}).get("box"),
            depth_debug.get("mapped_face_roi"),
            float(depth_debug.get("face_valid_ratio", 0.0)),
            depth_debug.get("median_depth_m"),
            float(depth_debug.get("face_relief_m", 0.0)),
            float(depth_debug.get("face_depth_std_m", 0.0)),
            float(depth_debug.get("depth_liveness", 0.0)),
            result.get("temporal", {}).get("rawDecision"),
            result.get("temporal", {}).get("passStreak"),
            result.get("captureDecision"),
            result.get("reason"),
        )

        result.update({
            "requestId": request_id,
            "deviceId": config.get("device", {}).get("id", "unknown-device"),
            "serverTimestampMs": now_ms(),
            "input": {
                "rgb": {
                    "filename": rgb.filename,
                    "contentType": rgb.content_type,
                    "width": int(rgb_frame.shape[1]),
                    "height": int(rgb_frame.shape[0]),
                },
                "depth": {
                    "provided": depth_map is not None,
                    "filename": depth.filename if depth is not None else None,
                    "contentType": depth.content_type if depth is not None else None,
                    "format": depth_format,
                    "width": width,
                    "height": height,
                    "bytes": depth_bytes,
                    "expectedBytes": width * height * 4 if width and height else None,
                },
                "clientTimestampMs": timestamp_ms,
                "receiveDelayMs": max(0, now_ms() - timestamp_ms) if timestamp_ms is not None else None,
            },
        })
        result["timingMs"]["requestTotal"] = round(
            (time.perf_counter() - request_started) * 1000.0,
            2,
        )
        return result

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pi 4 API receiving RGB + IR frames from an iPhone app")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(args.config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
