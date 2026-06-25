"""Utility helpers to keep API responses JSON-safe."""

from __future__ import annotations

import math
from typing import Any


def _safe_text(value: Any, fallback: str = "") -> str:
    """Convert arbitrary value to clean text for UI/PDF usage."""
    if value is None:
        return fallback
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _json_safe(value: Any) -> Any:
    """Recursively sanitize values so Flask can jsonify safely."""
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return 0.0
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value
