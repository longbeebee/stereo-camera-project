from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml


def parse_video_source(value: Any) -> int | str | None:
    """Convert numeric camera source strings to ints, preserving paths/URLs."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        if stripped.lstrip("-").isdigit():
            return int(stripped)
        return stripped
    return value


def load_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    input_config = config.setdefault("input", {})
    input_config["rgb_source"] = parse_video_source(input_config.get("rgb_source"))
    input_config["ir_source"] = parse_video_source(input_config.get("ir_source"))
    return config


def now_ms() -> int:
    return int(time.time() * 1000)


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))
