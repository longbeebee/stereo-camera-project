from __future__ import annotations

import numpy as np

from edge.face_detector import Box
from edge.utils import clamp


def orient_depth_to_rgb(depth_map: np.ndarray, rgb_shape, config: dict) -> tuple[np.ndarray, str]:
    """Rotate raw iPhone depth when its sensor orientation differs from JPEG."""
    rgb_height, rgb_width = rgb_shape[:2]
    depth_height, depth_width = depth_map.shape[:2]
    orientations_differ = (rgb_height > rgb_width) != (depth_height > depth_width)
    if not orientations_differ:
        return depth_map, "none"

    rotation = str(config.get("orientation_mismatch_rotation", "clockwise")).lower()
    if rotation == "counterclockwise":
        oriented = np.rot90(depth_map, 1)
        applied = "90_counterclockwise"
    else:
        oriented = np.rot90(depth_map, -1)
        applied = "90_clockwise"
    if bool(config.get("mirror_depth_horizontally", False)):
        oriented = np.fliplr(oriented)
        applied += "_mirrored"
    return np.ascontiguousarray(oriented), applied


def decode_float32_depth(content: bytes, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("depth width and height must be positive")
    expected_bytes = width * height * 4
    if len(content) != expected_bytes:
        raise ValueError(
            f"invalid depth byte count: expected {expected_bytes}, received {len(content)}"
        )
    return np.frombuffer(content, dtype="<f4").reshape((height, width))


def _scale_box(box: Box, rgb_shape, depth_shape) -> Box:
    rgb_height, rgb_width = rgb_shape[:2]
    depth_height, depth_width = depth_shape[:2]
    x, y, width, height = box
    sx = depth_width / max(rgb_width, 1)
    sy = depth_height / max(rgb_height, 1)
    x1 = max(0, min(depth_width - 1, int(round(x * sx))))
    y1 = max(0, min(depth_height - 1, int(round(y * sy))))
    x2 = max(x1 + 1, min(depth_width, int(round((x + width) * sx))))
    y2 = max(y1 + 1, min(depth_height, int(round((y + height) * sy))))
    return x1, y1, x2 - x1, y2 - y1


def calc_depth_liveness(
    depth_map: np.ndarray,
    rgb_shape,
    face_box: Box | None,
    config: dict,
) -> dict:
    min_valid_depth = float(config.get("valid_min_depth_m", 0.15))
    max_valid_depth = float(config.get("valid_max_depth_m", 1.50))
    all_valid = np.isfinite(depth_map) & (depth_map > min_valid_depth) & (depth_map < max_valid_depth)
    frame_valid_ratio = float(all_valid.mean()) if all_valid.size else 0.0
    empty = {
        "frame_valid_ratio": frame_valid_ratio,
        "face_valid_ratio": 0.0,
        "median_depth_m": None,
        "depth_p05_m": None,
        "depth_p95_m": None,
        "face_relief_m": 0.0,
        "face_depth_std_m": 0.0,
        "depth_liveness": 0.0,
        "planar_inlier_ratio": 1.0,
        "plane_residual_std_m": 0.0,
        "detrended_relief_m": 0.0,
        "quadratic_surface_rmse_m": 0.0,
        "curvature_improvement_ratio": 0.0,
        "center_depth_contrast_m": 0.0,
        "liveness_passed": False,
        "mapped_face_roi": None,
    }
    if face_box is None:
        return empty

    x, y, width, height = _scale_box(face_box, rgb_shape, depth_map.shape)
    inset_ratio = float(config.get("roi_inset_ratio", 0.12))
    inset_x = min(int(round(width * inset_ratio)), max((width - 2) // 2, 0))
    inset_y = min(int(round(height * inset_ratio)), max((height - 2) // 2, 0))
    roi_x, roi_y = x + inset_x, y + inset_y
    roi_width, roi_height = max(1, width - 2 * inset_x), max(1, height - 2 * inset_y)
    roi = depth_map[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]
    rows, cols = np.indices(roi.shape, dtype=np.float32)
    normalized_x = (cols / max(roi.shape[1] - 1, 1)) * 2.0 - 1.0
    normalized_y = (rows / max(roi.shape[0] - 1, 1)) * 2.0 - 1.0
    # An ellipse excludes rectangular ROI corners where screen bezels/background
    # can create artificial relief unrelated to the facial surface.
    face_shape_mask = (normalized_x / 0.92) ** 2 + (normalized_y / 0.98) ** 2 <= 1.0
    valid_mask = (
        np.isfinite(roi)
        & (roi > min_valid_depth)
        & (roi < max_valid_depth)
        & face_shape_mask
    )
    face_valid_ratio = float(valid_mask.sum() / max(int(face_shape_mask.sum()), 1))
    values = roi[valid_mask]
    empty.update({
        "face_valid_ratio": face_valid_ratio,
        "mapped_face_roi": {
            "x": roi_x,
            "y": roi_y,
            "width": roi_width,
            "height": roi_height,
        },
    })
    if values.size == 0:
        return empty

    p05 = float(np.percentile(values, 5))
    p95 = float(np.percentile(values, 95))
    median = float(np.median(values))
    relief = max(0.0, p95 - p05)
    std = float(np.std(values))

    design = np.column_stack((normalized_x[valid_mask], normalized_y[valid_mask], np.ones(values.size)))
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    residuals = values - design @ coefficients
    residual_std = float(np.std(residuals))
    residual_p05 = float(np.percentile(residuals, 5))
    residual_p95 = float(np.percentile(residuals, 95))
    residual_relief = max(0.0, residual_p95 - residual_p05)
    planar_tolerance = float(config.get("planar_residual_tolerance_m", 0.003))
    planar_inlier_ratio = float(np.mean(np.abs(residuals) <= planar_tolerance))

    quadratic_design = np.column_stack((
        normalized_x[valid_mask],
        normalized_y[valid_mask],
        normalized_x[valid_mask] ** 2,
        normalized_y[valid_mask] ** 2,
        normalized_x[valid_mask] * normalized_y[valid_mask],
        np.ones(values.size),
    ))
    quadratic_coefficients, _, _, _ = np.linalg.lstsq(quadratic_design, values, rcond=None)
    quadratic_residuals = values - quadratic_design @ quadratic_coefficients
    plane_rmse = float(np.sqrt(np.mean(residuals ** 2)))
    quadratic_rmse = float(np.sqrt(np.mean(quadratic_residuals ** 2)))
    curvature_improvement = clamp((plane_rmse - quadratic_rmse) / max(plane_rmse, 1e-6))

    center_mask = (
        (normalized_x >= -0.22) & (normalized_x <= 0.22)
        & (normalized_y >= -0.30) & (normalized_y <= 0.22) & valid_mask
    )
    cheek_mask = (
        (((normalized_x >= -0.75) & (normalized_x <= -0.30))
          | ((normalized_x >= 0.30) & (normalized_x <= 0.75)))
        & (normalized_y >= -0.25) & (normalized_y <= 0.45) & valid_mask
    )
    center_values = roi[center_mask]
    cheek_values = roi[cheek_mask]
    center_contrast = 0.0
    if center_values.size and cheek_values.size:
        # A real nose is normally closer to the camera than the cheek regions.
        center_contrast = max(0.0, float(np.median(cheek_values) - np.median(center_values)))

    min_valid_ratio = float(config.get("min_face_valid_ratio", 0.70))
    min_relief_m = float(config.get("min_face_relief_m", 0.025))
    target_relief_m = float(config.get("target_face_relief_m", 0.040))
    min_std_m = float(config.get("min_face_depth_std_m", 0.006))
    target_std_m = float(config.get("target_face_depth_std_m", 0.015))
    min_distance_m = float(config.get("min_distance_m", 0.25))
    max_distance_m = float(config.get("max_distance_m", 1.00))
    max_planar_ratio = float(config.get("max_planar_inlier_ratio", 0.85))
    min_center_contrast = float(config.get("min_center_depth_contrast_m", 0.004))
    min_residual_relief = float(config.get("min_detrended_relief_m", 0.012))
    min_curvature_improvement = float(config.get("min_curvature_improvement_ratio", 0.15))
    minimum_liveness = float(config.get("min_liveness_for_pass", 0.80))

    valid_score = clamp(face_valid_ratio / max(min_valid_ratio, 1e-6))
    relief_score = clamp(relief / max(target_relief_m, 1e-6))
    std_score = clamp(std / max(target_std_m, 1e-6))
    distance_score = 1.0 if min_distance_m <= median <= max_distance_m else 0.0
    non_planar_score = clamp((1.0 - planar_inlier_ratio) / max(1.0 - max_planar_ratio, 1e-6))
    center_score = clamp(center_contrast / max(min_center_contrast, 1e-6))
    depth_liveness = (
        (0.20 * valid_score)
        + (0.25 * relief_score)
        + (0.20 * std_score)
        + (0.10 * distance_score)
        + (0.15 * non_planar_score)
        + (0.10 * center_score)
    )
    depth_liveness = clamp(depth_liveness)
    geometry_passed = (
        face_valid_ratio >= min_valid_ratio
        and min_distance_m <= median <= max_distance_m
        and relief >= min_relief_m
        and std >= min_std_m
        and planar_inlier_ratio <= max_planar_ratio
        and center_contrast >= min_center_contrast
        and residual_relief >= min_residual_relief
        and curvature_improvement >= min_curvature_improvement
    )
    liveness_passed = geometry_passed and depth_liveness >= minimum_liveness

    return {
        "frame_valid_ratio": frame_valid_ratio,
        "face_valid_ratio": face_valid_ratio,
        "median_depth_m": median,
        "depth_p05_m": p05,
        "depth_p95_m": p95,
        "face_relief_m": relief,
        "face_depth_std_m": std,
        "depth_liveness": depth_liveness,
        "planar_inlier_ratio": planar_inlier_ratio,
        "plane_residual_std_m": residual_std,
        "detrended_relief_m": residual_relief,
        "quadratic_surface_rmse_m": quadratic_rmse,
        "curvature_improvement_ratio": curvature_improvement,
        "center_depth_contrast_m": center_contrast,
        "liveness_passed": liveness_passed,
        "mapped_face_roi": empty["mapped_face_roi"],
    }
