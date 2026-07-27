from edge.face_validation import validate_face_detection


CONFIG = {
    "min_confidence": 0.80,
    "required_landmarks": 5,
    "min_box_area_ratio": 0.03,
    "max_box_area_ratio": 0.60,
    "min_edge_margin_ratio": 0.02,
    "landmark_inset_ratio": 0.02,
    "min_eye_separation_ratio": 0.16,
    "min_mouth_separation_ratio": 0.10,
}


def valid_detection():
    return {
        "box": (60, 40, 100, 120),
        "confidence": 0.93,
        "landmarks": [(85, 75), (135, 75), (110, 100), (92, 135), (128, 135)],
    }


def test_complete_face_passes_validation():
    result = validate_face_detection(valid_detection(), (200, 240, 3), CONFIG)
    assert result["valid"] is True
    assert result["reasons"] == []


def test_face_touching_image_edge_is_rejected():
    detection = valid_detection()
    detection["box"] = (0, 40, 100, 120)
    result = validate_face_detection(detection, (200, 240, 3), CONFIG)
    assert result["valid"] is False
    assert "face_box_touches_image_edge" in result["reasons"]


def test_partial_landmarks_are_rejected():
    detection = valid_detection()
    detection["landmarks"] = detection["landmarks"][:2]
    result = validate_face_detection(detection, (200, 240, 3), CONFIG)
    assert result["valid"] is False
    assert "required_landmarks_missing" in result["reasons"]


def test_low_confidence_is_rejected():
    detection = valid_detection()
    detection["confidence"] = 0.72
    result = validate_face_detection(detection, (200, 240, 3), CONFIG)
    assert result["valid"] is False
    assert "face_confidence_too_low" in result["reasons"]
