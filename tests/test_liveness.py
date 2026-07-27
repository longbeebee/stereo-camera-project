import cv2
import numpy as np

from edge.active_ir import calc_active_ir_liveness, calc_ir_delta_score
from edge.liveness import calc_box_alignment_score, calc_ir_liveness, calc_ir_texture_score


CONFIG = {
    "min_brightness": 40,
    "max_brightness": 220,
    "texture_reference": 35.0,
    "max_alignment_distance_px": 120.0,
    "min_delta": 8.0,
    "target_delta": 35.0,
}


def test_aligned_boxes_return_high_alignment_score():
    assert calc_box_alignment_score((10, 10, 80, 80), (15, 15, 80, 80), 120.0) > 0.9


def test_distant_boxes_return_low_alignment_score():
    assert calc_box_alignment_score((10, 10, 80, 80), (220, 220, 80, 80), 120.0) == 0.0


def test_flat_ir_image_has_low_texture_score():
    frame = np.full((160, 160, 3), 100, dtype=np.uint8)
    assert calc_ir_texture_score(frame, (20, 20, 80, 80), 35.0) == 0.0


def test_textured_ir_image_has_higher_liveness_than_flat_image():
    flat = np.full((160, 160, 3), 100, dtype=np.uint8)
    textured = flat.copy()
    cv2.rectangle(textured, (20, 20), (100, 100), (180, 180, 180), -1)
    cv2.line(textured, (20, 20), (100, 100), (40, 40, 40), 2)

    rgb_box = (20, 20, 80, 80)
    ir_box = (20, 20, 80, 80)
    assert calc_ir_liveness(textured, rgb_box, ir_box, CONFIG)["ir_liveness"] > calc_ir_liveness(flat, rgb_box, ir_box, CONFIG)["ir_liveness"]


def test_active_ir_delta_score_increases_when_led_on_is_brighter():
    ir_off = np.full((160, 160, 3), 60, dtype=np.uint8)
    ir_on = np.full((160, 160, 3), 110, dtype=np.uint8)

    delta, score = calc_ir_delta_score(ir_off, ir_on, (20, 20, 80, 80), 8.0, 35.0)

    assert delta == 50.0
    assert score == 1.0


def test_active_ir_liveness_uses_rgb_roi_when_ir_detection_is_missing():
    ir_off = np.full((160, 160, 3), 60, dtype=np.uint8)
    ir_on = np.full((160, 160, 3), 110, dtype=np.uint8)
    rgb_box = (20, 20, 80, 80)

    result = calc_active_ir_liveness(ir_off, ir_on, rgb_box, None, CONFIG)

    assert result["delta_score"] == 1.0
    assert result["alignment_score"] > 0.0
    assert result["ir_liveness"] > 0.0
