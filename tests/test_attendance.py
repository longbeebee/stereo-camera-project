import numpy as np

from edge.attendance import AttendanceStore


def test_attendance_store_records_and_lists_events(tmp_path):
    store = AttendanceStore(str(tmp_path / "attendance.sqlite3"), cooldown_seconds=60)
    store.upsert_user("SV001", "Student 001")
    store.add_embedding("SV001", np.ones(4, dtype=np.float32), "test-model")

    users = store.list_users()
    assert users[0]["userId"] == "SV001"
    assert users[0]["embeddingCount"] == 1

    result = store.record_attendance(
        "SV001",
        "pi4-test",
        identity_score=0.82,
        capture_score=0.91,
        liveness_score=0.88,
    )

    assert result["status"] == "RECORDED"
    events = store.list_events()
    assert len(events) == 1
    assert events[0]["userId"] == "SV001"
    assert events[0]["deviceId"] == "pi4-test"


def test_attendance_store_applies_user_cooldown(tmp_path):
    store = AttendanceStore(str(tmp_path / "attendance.sqlite3"), cooldown_seconds=60)
    store.upsert_user("SV001", "Student 001")

    first = store.record_attendance("SV001", "pi4-test", 0.82, 0.91, 0.88)
    second = store.record_attendance("SV001", "pi4-test", 0.82, 0.91, 0.88)

    assert first["status"] == "RECORDED"
    assert second["status"] == "SKIPPED"
    assert second["reason"] == "cooldown_active"
    assert len(store.list_events()) == 1
