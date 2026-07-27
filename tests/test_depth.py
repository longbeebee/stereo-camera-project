import numpy as np
import pytest

from edge.depth import calc_depth_liveness, decode_float32_depth, orient_depth_to_rgb


def real_like_depth(size=100, center=50):
    yy, xx = np.indices((size, size), dtype=np.float32)
    nx = (xx - center) / (size * 0.38)
    ny = (yy - center) / (size * 0.42)
    curvature = 0.018 * (nx * nx + 0.7 * ny * ny)
    nose = 0.035 * np.exp(-((nx / 0.25) ** 2 + ((ny + 0.08) / 0.30) ** 2))
    return (0.50 + curvature - nose).astype(np.float32)


def test_decode_float32_depth_uses_compact_row_major_layout():
    source = np.array([[0.4, 0.5], [0.6, 0.7]], dtype="<f4")
    decoded = decode_float32_depth(source.tobytes(), 2, 2)

    np.testing.assert_allclose(decoded, source)


def test_decode_float32_depth_rejects_wrong_byte_count():
    with pytest.raises(ValueError, match="expected 16, received 8"):
        decode_float32_depth(b"\x00" * 8, 2, 2)


def test_landscape_depth_is_rotated_to_match_portrait_rgb():
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    oriented, applied = orient_depth_to_rgb(depth, (4, 3, 3), {})

    assert oriented.shape == (4, 3)
    assert applied == "90_clockwise"


def test_depth_liveness_returns_face_depth_diagnostics():
    depth = real_like_depth()
    result = calc_depth_liveness(
        depth,
        (100, 100, 3),
        (0, 0, 100, 100),
        {},
    )

    assert result["face_valid_ratio"] == 1.0
    assert 0.45 <= result["median_depth_m"] <= 0.55
    assert result["face_relief_m"] >= 0.025
    assert result["face_depth_std_m"] >= 0.006
    assert result["liveness_passed"] is True


def test_flat_screen_depth_is_rejected_as_planar():
    rng = np.random.default_rng(42)
    depth = (0.50 + rng.normal(0.0, 0.0003, (100, 100))).astype(np.float32)

    result = calc_depth_liveness(depth, (100, 100, 3), (0, 0, 100, 100), {})

    assert result["face_relief_m"] < 0.025
    assert result["face_depth_std_m"] < 0.006
    assert result["planar_inlier_ratio"] > 0.85
    assert result["liveness_passed"] is False


def test_tilted_screen_cannot_fake_relief_with_plane_slope():
    yy, xx = np.indices((100, 100), dtype=np.float32)
    depth = 0.45 + (0.0008 * xx) + (0.0003 * yy)

    result = calc_depth_liveness(depth, (100, 100, 3), (0, 0, 100, 100), {})

    assert result["face_relief_m"] >= 0.025
    assert result["detrended_relief_m"] < 0.012
    assert result["curvature_improvement_ratio"] < 0.15
    assert result["liveness_passed"] is False


def test_low_face_valid_ratio_fails_liveness():
    depth = real_like_depth()
    depth[:, :70] = np.nan

    result = calc_depth_liveness(depth, (100, 100, 3), (0, 0, 100, 100), {})

    assert result["face_valid_ratio"] < 0.70
    assert result["liveness_passed"] is False
