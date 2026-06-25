"""PDF report generation for prediction results."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from llm_text_utils import _safe_text


def generate_prediction_pdf(
    output_path: str,
    user_profile: Dict[str, Any],
    symptoms: List[str],
    duration_days: int,
    history: List[str],
    predictions: List[Dict[str, Any]],
    hospitals: List[Dict[str, str]],
    lime_text: str,
    ai_summary: str = "",
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    story = []

    story.append(Paragraph("Disease Prediction Report", styles["Title"]))
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph("User Profile", styles["Heading2"]))
    profile_text = (
        f"Name: {_safe_text(user_profile.get('full_name'))}<br/>"
        f"Age: {_safe_text(user_profile.get('age'))}<br/>"
        f"Gender: {_safe_text(user_profile.get('gender'))}<br/>"
        f"Location: {_safe_text(user_profile.get('location'))}"
    )
    story.append(Paragraph(profile_text, styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Symptoms & History", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Symptoms: {_safe_text(', '.join(symptoms), 'None')}<br/>"
            f"Duration (days): {_safe_text(duration_days)}<br/>"
            f"Disease history: {_safe_text(', '.join(history), 'None')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("Top Predictions", styles["Heading2"]))
    for p in predictions:
        section = (
            f"<b>{_safe_text(p.get('disease'))}</b> "
            f"({_safe_text(p.get('probability'))}% - {_safe_text(p.get('risk_classification'))})<br/>"
            f"Description: {_safe_text(p.get('description'))}<br/>"
            f"Specialist: {_safe_text(p.get('specialist'))}<br/>"
            f"Diet: {_safe_text(p.get('diet_recommendation'))}<br/>"
            f"Before precautions: {_safe_text(', '.join(p.get('precautions_before', [])), 'N/A')}<br/>"
            f"After precautions: {_safe_text(', '.join(p.get('precautions_after', [])), 'N/A')}"
        )
        story.append(Paragraph(section, styles["Normal"]))
        story.append(Spacer(1, 8))

    story.append(Paragraph("LIME Explanation", styles["Heading2"]))
    story.append(Paragraph(_safe_text(lime_text), styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Nearby Hospitals", styles["Heading2"]))
    if hospitals:
        for h in hospitals:
            story.append(
                Paragraph(
                    f"{_safe_text(h.get('name'))} - {_safe_text(h.get('address'))}",
                    styles["Normal"],
                )
            )
    else:
        story.append(Paragraph("No hospitals found.", styles["Normal"]))
    story.append(Spacer(1, 10))

    if ai_summary:
        story.append(Paragraph("AI Summary", styles["Heading2"]))
        story.append(Paragraph(_safe_text(ai_summary), styles["Normal"]))

    doc.build(story)
    return output_path
