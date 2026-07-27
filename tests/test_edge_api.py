import cv2
import numpy as np
from fastapi.testclient import TestClient

from edge.attendance import AttendanceStore
from edge.api import EdgeFrameProcessor, IPhoneFrameProcessor, create_app, sync_score


class StubDetector:
    def detect_largest_detail(self, frame):
        return {
            "box": (20, 20, 80, 80),
            "confidence": 0.91,
            "landmarks": [(38, 42), (82, 42), (60, 60), (44, 82), (76, 82)],
        }


class StubIdentityService:
    def __init__(self, matched=True):
        self.matched = matched
        self.calls = 0

    def match(self, frame, detection):
        self.calls += 1
        if not self.matched:
            return {
                "status": "NO_MATCH",
                "matched": False,
                "userId": None,
                "displayName": None,
                "score": 0.2,
                "reason": "identity_score_below_threshold",
            }
        return {
            "status": "MATCHED",
            "matched": True,
            "userId": "SV001",
            "displayName": "Student 001",
            "score": 0.82,
            "reason": "identity_matched",
        }


CONFIG = {
    "quality": {
        "min_brightness": 50,
        "max_brightness": 210,
        "sharpness_reference": 100.0,
        "target_face_area_ratio": 0.05,
    },
    "ir_liveness": {
        "min_brightness": 40,
        "max_brightness": 220,
        "texture_reference": 35.0,
        "max_alignment_distance_px": 120.0,
        "min_delta": 8.0,
        "target_delta": 35.0,
    },
    "fusion": {
        "rgb_quality_weight": 0.45,
        "ir_liveness_weight": 0.40,
        "sync_weight": 0.15,
        "pass_threshold": 0.70,
        "retry_threshold": 0.50,
        "min_ir_liveness_for_pass": 0.60,
    },
}


def real_like_depth(size=160, center=60):
    yy, xx = np.indices((size, size), dtype=np.float32)
    nx = (xx - center) / 40.0
    ny = (yy - center) / 42.0
    curvature = 0.018 * (nx * nx + 0.7 * ny * ny)
    nose = 0.035 * np.exp(-((nx / 0.25) ** 2 + ((ny + 0.08) / 0.30) ** 2))
    return (0.50 + curvature - nose).astype(np.float32)


def test_sync_score_reports_timestamp_delta():
    score, delta = sync_score(1_000, 1_050)
    assert delta == 50
    assert score == 0.8


def test_processor_returns_detailed_active_ir_status():
    rgb = np.full((160, 160, 3), 120, dtype=np.uint8)
    ir_off = np.full((160, 160, 3), 60, dtype=np.uint8)
    ir_on = np.full((160, 160, 3), 110, dtype=np.uint8)
    processor = EdgeFrameProcessor(CONFIG, detector=StubDetector())

    result = processor.process(rgb, ir_on, ir_off, 1_000, 1_020)

    assert result["processingStatus"] == "COMPLETED"
    assert result["capture"]["livenessMode"] == "ACTIVE_IR_OFF_ON"
    assert result["capture"]["timestampDeltaMs"] == 20
    assert result["face"]["detected"] is True
    assert result["scores"]["liveness"]["delta_score"] == 1.0
    assert result["identity"]["status"] == "NOT_IMPLEMENTED"
    assert result["attendance"]["status"] == "NOT_SENT"


def test_processor_marks_static_ir_when_off_frame_is_missing():
    rgb = np.full((160, 160, 3), 120, dtype=np.uint8)
    ir_on = np.full((160, 160, 3), 110, dtype=np.uint8)
    processor = EdgeFrameProcessor(CONFIG, detector=StubDetector())

    result = processor.process(rgb, ir_on)

    assert result["capture"]["livenessMode"] == "STATIC_IR"
    assert result["capture"]["timestampsProvided"] is False


def test_iphone_processor_returns_depth_and_processing_status():
    rgb = np.random.default_rng(7).integers(70, 180, (160, 160, 3), dtype=np.uint8)
    depth = real_like_depth()
    processor = IPhoneFrameProcessor(CONFIG, detector=StubDetector())

    result = None
    for _ in range(5):
        result = processor.process(rgb, depth)

    assert result["processingStatus"] == "COMPLETED"
    assert result["face"]["detected"] is True
    assert result["scores"]["depth"]["face_valid_ratio"] == 1.0
    assert result["scores"]["depth"]["median_depth_m"] is not None
    assert result["captureDecision"] == "PASS"
    assert result["secureGate"]["status"] == "PASSED"
    assert result["temporal"]["stableLive"] is True
    assert result["identity"]["status"] == "DISABLED"
    assert result["attendance"]["status"] == "SKIPPED"
    assert result["appResult"]["status"] == "FAILED"
    assert result["appResult"]["code"] == "identity_service_not_configured"
    assert result["appResult"]["shouldContinueSending"] is True


def test_iphone_processor_rejects_flat_screen_depth():
    rgb = np.full((160, 160, 3), 120, dtype=np.uint8)
    depth = np.full((160, 160), 0.50, dtype=np.float32)
    processor = IPhoneFrameProcessor(CONFIG, detector=StubDetector())

    result = processor.process(rgb, depth)

    assert result["captureDecision"] == "REJECT"
    assert result["reason"] == "ir_liveness_below_pass_minimum"
    assert result["scores"]["depth"]["liveness_passed"] is False


def test_iphone_processor_requests_retry_without_depth():
    rgb = np.full((160, 160, 3), 120, dtype=np.uint8)
    identity = StubIdentityService()
    processor = IPhoneFrameProcessor(CONFIG, detector=StubDetector(), identity_service=identity)

    result = processor.process(rgb, None)

    assert result["captureDecision"] == "RETRY"
    assert result["reason"] == "depth_not_provided"
    assert result["secureGate"]["status"] == "FAILED"
    assert result["identity"]["status"] == "SKIPPED"
    assert result["appResult"]["status"] == "PENDING"
    assert result["appResult"]["shouldContinueSending"] is True
    assert identity.calls == 0


def test_iphone_processor_records_attendance_after_secure_identity_match(tmp_path):
    rgb = np.random.default_rng(11).integers(70, 180, (160, 160, 3), dtype=np.uint8)
    depth = real_like_depth()
    store = AttendanceStore(str(tmp_path / "attendance.sqlite3"), cooldown_seconds=60)
    store.upsert_user("SV001", "Student 001")
    identity = StubIdentityService(matched=True)
    processor = IPhoneFrameProcessor(
        CONFIG,
        detector=StubDetector(),
        identity_service=identity,
        attendance_store=store,
        device_id="pi4-test",
    )

    result = None
    for _ in range(5):
        result = processor.process(rgb, depth)

    assert result["captureDecision"] == "PASS"
    assert result["identity"]["status"] == "MATCHED"
    assert result["attendance"]["status"] == "RECORDED"
    assert result["attendance"]["userId"] == "SV001"
    assert result["appResult"]["status"] == "SUCCESS"
    assert result["appResult"]["code"] == "ATTENDANCE_RECORDED"
    assert result["appResult"]["userId"] == "SV001"
    assert result["appResult"]["shouldContinueSending"] is False
    events = store.list_events()
    assert len(events) == 1
    assert events[0]["userId"] == "SV001"


def test_iphone_processor_skips_attendance_when_identity_does_not_match(tmp_path):
    rgb = np.random.default_rng(13).integers(70, 180, (160, 160, 3), dtype=np.uint8)
    depth = real_like_depth()
    store = AttendanceStore(str(tmp_path / "attendance.sqlite3"), cooldown_seconds=60)
    identity = StubIdentityService(matched=False)
    processor = IPhoneFrameProcessor(
        CONFIG,
        detector=StubDetector(),
        identity_service=identity,
        attendance_store=store,
        device_id="pi4-test",
    )

    result = None
    for _ in range(5):
        result = processor.process(rgb, depth)

    assert result["captureDecision"] == "PASS"
    assert result["identity"]["status"] == "NO_MATCH"
    assert result["attendance"]["status"] == "SKIPPED"
    assert result["appResult"]["status"] == "FAILED"
    assert result["appResult"]["code"] == "identity_score_below_threshold"
    assert result["appResult"]["shouldContinueSending"] is True
    assert store.list_events() == []


def test_iphone_processor_reports_success_when_attendance_is_in_cooldown(tmp_path):
    rgb = np.random.default_rng(17).integers(70, 180, (160, 160, 3), dtype=np.uint8)
    depth = real_like_depth()
    store = AttendanceStore(str(tmp_path / "attendance.sqlite3"), cooldown_seconds=60)
    store.upsert_user("SV001", "Student 001")
    identity = StubIdentityService(matched=True)
    processor = IPhoneFrameProcessor(
        CONFIG,
        detector=StubDetector(),
        identity_service=identity,
        attendance_store=store,
        device_id="pi4-test",
    )

    result = None
    for _ in range(6):
        result = processor.process(rgb, depth)

    assert result["captureDecision"] == "PASS"
    assert result["attendance"]["status"] == "SKIPPED"
    assert result["attendance"]["reason"] == "cooldown_active"
    assert result["appResult"]["status"] == "SUCCESS"
    assert result["appResult"]["code"] == "ATTENDANCE_ALREADY_RECORDED"
    assert result["appResult"]["shouldContinueSending"] is False
    assert len(store.list_events()) == 1


def test_iphone_endpoint_rejects_invalid_depth_byte_count():
    app = create_app()
    client = TestClient(app)
    ok, encoded = cv2.imencode(".jpg", np.full((32, 32, 3), 120, dtype=np.uint8))
    assert ok

    response = client.post(
        "/iphone-frame",
        files={
            "rgb": ("frame.jpg", encoded.tobytes(), "image/jpeg"),
            "depth": ("depth.bin", b"\x00" * 8, "application/octet-stream"),
        },
        data={"width": "2", "height": "2", "depth_format": "float32_meters"},
    )

    assert response.status_code == 422
    assert response.json()["reason"] == "invalid_depth_payload"
