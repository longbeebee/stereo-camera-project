from __future__ import annotations

from edge.utils import clamp


def make_decision(rgb_quality: float, ir_liveness: float, sync_score: float, config: dict) -> dict:
    rgb_weight = float(config.get("rgb_quality_weight", 0.45))
    ir_weight = float(config.get("ir_liveness_weight", 0.40))
    sync_weight = float(config.get("sync_weight", 0.15))
    total_weight = max(rgb_weight + ir_weight + sync_weight, 1e-6)

    final_score = (
        (clamp(rgb_quality) * rgb_weight)
        + (clamp(ir_liveness) * ir_weight)
        + (clamp(sync_score) * sync_weight)
    ) / total_weight

    pass_threshold = float(config.get("pass_threshold", 0.70))
    retry_threshold = float(config.get("retry_threshold", 0.50))
    min_ir_liveness = float(config.get("min_ir_liveness_for_pass", 0.60))

    if final_score >= pass_threshold and ir_liveness >= min_ir_liveness:
        decision = "PASS"
        reason = "score_passed"
    elif final_score >= retry_threshold:
        decision = "RETRY"
        reason = "score_needs_retry"
    else:
        decision = "REJECT"
        reason = "score_rejected"

    if final_score >= pass_threshold and ir_liveness < min_ir_liveness:
        reason = "ir_liveness_below_pass_minimum"

    return {
        "final_score": clamp(final_score),
        "decision": decision,
        "reason": reason,
    }
