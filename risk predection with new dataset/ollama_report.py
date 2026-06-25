"""Optional Ollama integration for narrative report text."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import requests

from llm_text_utils import _safe_text


def _local_summary(user_profile: Dict[str, Any], predictions: List[Dict[str, Any]]) -> str:
    if not predictions:
        return "No prediction summary available."
    top = predictions[0]
    age = _safe_text(user_profile.get("age"), "N/A")
    gender = _safe_text(user_profile.get("gender"), "N/A")
    disease = _safe_text(top.get("disease"), "Unknown condition")
    risk = _safe_text(top.get("risk_classification"), "Unknown")
    prob = _safe_text(top.get("probability"), "0")
    specialist = _safe_text(top.get("specialist"), "General Physician")
    return (
        f"For a {age}-year-old {gender}, the top predicted condition is {disease} "
        f"with {prob}% adjusted probability and {risk} risk classification. "
        f"Please consult a {specialist} for medical confirmation and treatment guidance."
    )


def generate_ollama_summary(
    user_profile: Dict[str, Any],
    predictions: List[Dict[str, Any]],
    timeout_seconds: int = 20,
) -> str:
    """Generate AI summary via local Ollama; fail gracefully if unavailable."""
    model = os.getenv("OLLAMA_MODEL", "").strip()
    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").strip()
    if not model:
        return _local_summary(user_profile, predictions)

    prompt_payload = {
        "user_profile": user_profile,
        "predictions": predictions,
        "instructions": (
            "Write a short, plain-language healthcare-style summary. "
            "Do not provide definitive diagnosis. Suggest consulting specialist."
        ),
    }
    prompt = (
        "Create a concise clinical-style summary from this JSON:\n"
        f"{json.dumps(prompt_payload, ensure_ascii=True)}"
    )

    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return _safe_text(data.get("response"), _local_summary(user_profile, predictions))
    except Exception:
        return _local_summary(user_profile, predictions)
