from edge.fusion import make_decision


CONFIG = {
    "rgb_quality_weight": 0.45,
    "ir_liveness_weight": 0.40,
    "sync_weight": 0.15,
    "pass_threshold": 0.70,
    "retry_threshold": 0.50,
    "min_ir_liveness_for_pass": 0.60,
}


def test_high_rgb_and_high_ir_returns_pass():
    assert make_decision(0.9, 0.85, 1.0, CONFIG)["decision"] == "PASS"


def test_high_rgb_and_low_ir_does_not_pass():
    assert make_decision(1.0, 0.2, 1.0, CONFIG)["decision"] != "PASS"


def test_medium_score_returns_retry():
    assert make_decision(0.65, 0.55, 0.8, CONFIG)["decision"] == "RETRY"


def test_low_score_returns_reject():
    assert make_decision(0.1, 0.1, 0.2, CONFIG)["decision"] == "REJECT"
