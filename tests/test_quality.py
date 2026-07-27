import cv2
import numpy as np

from edge.quality import calc_rgb_quality


CONFIG = {
    "min_brightness": 50,
    "max_brightness": 210,
    "sharpness_reference": 100.0,
    "target_face_area_ratio": 0.05,
}
BOX = (20, 20, 80, 80)


def test_bright_image_has_valid_brightness_score():
    frame = np.full((160, 160, 3), 120, dtype=np.uint8)
    result = calc_rgb_quality(frame, BOX, CONFIG)

    assert result["brightness_score"] == 1.0
    assert 0.0 <= result["rgb_quality"] <= 1.0


def test_dark_image_has_lower_brightness_score():
    dark = np.full((160, 160, 3), 10, dtype=np.uint8)
    normal = np.full((160, 160, 3), 120, dtype=np.uint8)

    assert calc_rgb_quality(dark, BOX, CONFIG)["brightness_score"] < calc_rgb_quality(normal, BOX, CONFIG)["brightness_score"]


def test_blurry_image_has_lower_sharpness_score():
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (20, 20), (100, 100), (255, 255, 255), -1)
    cv2.line(sharp, (20, 20), (100, 100), (0, 0, 0), 2)
    blurry = cv2.GaussianBlur(sharp, (21, 21), 0)

    assert calc_rgb_quality(blurry, BOX, CONFIG)["sharpness"] < calc_rgb_quality(sharp, BOX, CONFIG)["sharpness"]
