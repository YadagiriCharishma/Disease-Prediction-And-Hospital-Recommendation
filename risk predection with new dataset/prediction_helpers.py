"""Prediction and metadata helpers for disease inference."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from llm_text_utils import _safe_text


MODELS_DIR = "models"
DATASETS_DIR = "datasets"

MANUAL_DIET_RECOMMENDATIONS: Dict[str, str] = {
    "malaria": "Focus on high-calorie foods, fruits, leafy greens, and proteins such as fish or chicken.",
    "allergy": "Avoid personal allergens and include anti-inflammatory foods like berries and omega-3 rich fish.",
    "hypothyroidism": "Include iodine, selenium, and zinc rich foods and maintain balanced nutrition.",
    "gerd": "Eat smaller frequent meals and avoid spicy, acidic, oily, and caffeine-rich foods.",
    "diabetes": "Prefer low glycemic foods, fiber-rich vegetables, lean proteins, and controlled carbohydrate intake.",
    "hypertension": "Adopt a DASH style low-sodium diet with fruits, vegetables, whole grains, and lean protein.",
    "urinary tract infection": "Drink enough water, include fluids like cranberry juice, and avoid bladder irritants.",
    "migraine": "Maintain hydration and avoid personal trigger foods like aged cheese and processed foods.",
    "bronchial asthma": "Avoid allergen-trigger foods and include anti-inflammatory nutrition.",
    "jaundice": "Avoid fatty/fried foods and increase hydration with fresh fruits and vegetables.",
    "dengue": "Maintain oral hydration and consume light nutrient-dense foods.",
    "pneumonia": "Take warm fluids, broths, and nutrient-rich meals to support recovery.",
    "heart attack": "Follow heart-friendly low saturated-fat, low cholesterol diet with high fiber.",
    "arthritis": "Take anti-inflammatory diet rich in omega-3, vegetables, and whole foods.",
    "gastroenteritis": "Take clear fluids and bland foods (banana/rice/toast) until symptoms improve.",
    "tuberculosis": "Use calorie and protein rich meals with vitamins and minerals for recovery.",
    "paralysis (brain hemorrhage)": "Consume balanced antioxidant-rich foods and maintain hydration.",
    "covid-19": "Stay hydrated, prefer protein-rich and vitamin-rich foods, and avoid heavily processed food.",
    "psoriasis": "Follow an anti-inflammatory diet rich in omega-3, fruits, vegetables, and whole grains while avoiding processed food.",
    "chronic cholestasis": "Limit saturated fats and prefer fiber-rich foods to support digestion.",
    "hepatitis a": "Stay hydrated and consume balanced meals with fruits, vegetables, and lean proteins while avoiding alcohol.",
    "osteoarthristis": "Use anti-inflammatory foods, maintain healthy weight, and reduce processed sugar.",
    "(vertigo) paroymsal  positional vertigo": "Stay hydrated, limit caffeine/alcohol, and include vitamin D rich foods.",
    "hypoglycemia": "Use small frequent meals with complex carbs, proteins, and healthy fats.",
    "acne": "Reduce dairy/high-glycemic foods and increase antioxidants and hydration.",
    "impetigo": "Use nutrient-dense foods and protein sources to support skin healing.",
    "peptic ulcer diseae": "Avoid spicy trigger foods and prefer soft high-fiber meals in smaller portions.",
    "dimorphic hemorrhoids(piles)": "Increase fiber and fluids to reduce constipation strain.",
    "common cold": "Use warm fluids, vitamin C-rich foods, and zinc-containing foods.",
    "chicken pox": "Maintain hydration and soft easy-to-swallow foods if oral lesions exist.",
    "cervical spondylosis": "Use anti-inflammatory foods with adequate calcium and vitamin D support.",
    "hyperthyroidism": "Avoid excess iodine and maintain balanced protein-rich meals.",
    "varicose veins": "Increase fiber and flavonoid-rich foods to support circulation.",
    "aids": "Use nutrient-dense balanced meals with adequate proteins and micronutrients.",
    "hepatitis b": "Avoid alcohol and use antioxidant-rich foods to support liver health.",
    "fungal infection": "Reduce added sugar, include probiotics, and maintain balanced immunity-supportive nutrition.",
    "hepatitis c": "Follow a liver-friendly antioxidant-rich diet and avoid alcohol completely.",
    "alcoholic hepatitis": "Complete alcohol abstinence with balanced nutrient-rich recovery diet.",
    "hepatitis e": "Stay hydrated and take balanced nutrition while avoiding alcohol.",
    "hepatitis d": "Follow liver-protective balanced diet and avoid alcohol.",
    "jaundice": "Avoid fried/fatty foods and use fluids with fresh fruits and vegetables.",
}

MANUAL_PRECAUTION_TEXT: Dict[str, Dict[str, str]] = {
    "malaria": {
        "pre": "Use mosquito repellents, sleep under mosquito nets, wear protective clothing, avoid mosquito-prone areas during dawn/dusk",
        "post": "Complete full course of antimalarial medication, stay hydrated, monitor fever, follow up with blood tests",
    },
    "allergy": {
        "pre": "Identify and avoid allergens, keep windows closed during high pollen seasons, use air purifiers, maintain clean living spaces",
        "post": "Take prescribed antihistamines, avoid known allergens, keep emergency medication handy, consider allergy shots if recommended",
    },
    "hypothyroidism": {
        "pre": "Maintain balanced diet with adequate iodine, regular exercise, stress management, avoid excessive soy consumption",
        "post": "Take thyroid medication as prescribed, regular thyroid function tests, maintain consistent medication timing, avoid calcium or iron supplements with medication",
    },
    "psoriasis": {
        "pre": "Maintain skin moisture, avoid skin injuries, manage stress, avoid triggers like alcohol and smoking",
        "post": "Apply prescribed topical treatments regularly, avoid irritants, maintain gentle skin care, and follow up with dermatologist",
    },
    "gerd": {
        "pre": "Eat smaller meals, avoid spicy fatty acidic triggers, maintain healthy weight, and elevate head while sleeping",
        "post": "Take prescribed medications, avoid late-night meals, and maintain upright posture after food",
    },
    "diabetes": {
        "pre": "Maintain healthy weight, regular exercise, balanced diet, regular health check-ups, stay hydrated",
        "post": "Monitor blood sugar regularly, take medications as prescribed, follow diabetic diet, regular foot care, attend regular check-ups",
    },
    "hypertension": {
        "pre": "Maintain healthy weight, regular exercise, limit sodium intake, avoid excessive alcohol, manage stress",
        "post": "Take blood pressure medications regularly, monitor blood pressure at home, follow low-sodium diet, regular exercise, limit alcohol",
    },
    "dengue": {
        "pre": "Eliminate mosquito breeding sites, use mosquito repellents, wear protective clothing, use mosquito nets",
        "post": "Complete rest, stay hydrated with ORS, monitor platelet count, avoid aspirin, seek medical attention for warning signs",
    },
    "pneumonia": {
        "pre": "Get vaccinated, practice good hygiene, avoid smoking, manage chronic conditions",
        "post": "Complete antibiotic course, get adequate rest, stay hydrated, monitor breathing, follow up with doctor",
    },
    "typhoid": {
        "pre": "Drink safe water, eat properly cooked food, practice good hygiene, use vaccine in high risk settings",
        "post": "Complete antibiotic course, maintain hydration, eat easily digestible foods, continue hygiene precautions",
    },
    "tuberculosis": {
        "pre": "Avoid close contact with active TB patients, ensure good ventilation, improve immunity",
        "post": "Complete full TB treatment course, follow-up regularly, cover mouth while coughing",
    },
    "hepatitis a": {
        "pre": "Get vaccinated, practice hygiene, consume safe water, and avoid contaminated food",
        "post": "Take rest, maintain hydration, avoid alcohol, and follow medical dietary advice",
    },
    "hepatitis b": {
        "pre": "Get vaccinated, practice safe sex, avoid needle sharing, and ensure screened blood exposure",
        "post": "Follow liver monitoring, avoid alcohol, and continue prescribed treatment with regular follow-up",
    },
    "hepatitis c": {
        "pre": "Avoid needle sharing, practice safe sex, avoid sharing personal sharp items, and ensure blood safety",
        "post": "Follow antiviral treatment, avoid alcohol, and continue regular liver monitoring",
    },
    "urinary tract infection": {
        "pre": "Stay hydrated, practice hygiene, urinate after intercourse, avoid holding urine for long durations",
        "post": "Complete antibiotic course, hydrate well, avoid irritants, follow-up if symptoms persist",
    },
    "migraine": {
        "pre": "Identify triggers, keep regular sleep cycle, stay hydrated, manage stress",
        "post": "Use prescribed medication early, rest in a dark room, maintain headache diary",
    },
    "bronchial asthma": {
        "pre": "Avoid known triggers, maintain clean air exposure, use preventive inhalers as advised",
        "post": "Follow inhaler plan, monitor breathing, seek urgent care for severe breathlessness",
    },
    "acne": {
        "pre": "Maintain gentle skin hygiene, avoid excessive touching/picking, use non-comedogenic products, and manage stress",
        "post": "Follow treatment consistently, avoid picking lesions, and continue gentle skin care",
    },
    "arthritis": {
        "pre": "Maintain healthy weight, do low-impact exercise, protect joints, and avoid repetitive stress",
        "post": "Follow treatment plan, continue gentle exercise, and use assistive support when required",
    },
    "osteoarthristis": {
        "pre": "Maintain healthy weight, perform regular exercise, protect joints from injury, and keep proper posture",
        "post": "Continue prescribed therapy, joint protection techniques, and regular follow-up",
    },
    "cervical spondylosis": {
        "pre": "Use ergonomic posture, perform neck exercises, and avoid prolonged awkward neck position",
        "post": "Follow physiotherapy/medication advice, continue posture correction, and avoid heavy lifting",
    },
    "fungal infection": {
        "pre": "Maintain good hygiene, keep skin dry, wear breathable clothes, and avoid sharing personal items",
        "post": "Complete antifungal course and keep affected area clean and dry",
    },
    "impetigo": {
        "pre": "Maintain personal hygiene, treat cuts early, and avoid sharing personal items",
        "post": "Complete antibiotics, keep lesions clean/covered, and avoid scratching",
    },
    "dimorphic hemorrhoids(piles)": {
        "pre": "Use high-fiber diet, hydrate well, exercise regularly, and avoid straining during bowel movements",
        "post": "Continue fiber/hydration, avoid straining, and use sitz baths if advised",
    },
    "peptic ulcer diseae": {
        "pre": "Avoid spicy foods, limit alcohol/caffeine, quit smoking, and reduce stress",
        "post": "Complete prescribed treatment and avoid trigger foods with regular follow-up",
    },
    "common cold": {
        "pre": "Wash hands frequently, avoid close contact with sick individuals, and maintain immunity-supportive lifestyle",
        "post": "Take rest/hydration, use symptomatic relief, and seek care if symptoms worsen",
    },
    "chicken pox": {
        "pre": "Take vaccination, avoid contact with infected individuals, and maintain hygiene",
        "post": "Avoid scratching, isolate until lesions crust, and monitor for complications",
    },
    "varicose veins": {
        "pre": "Exercise regularly, avoid prolonged standing, maintain healthy weight, and elevate legs during rest",
        "post": "Use compression stockings, continue exercise, and follow treatment advice",
    },
    "aids": {
        "pre": "Practice safe sex, avoid needle sharing, and undergo regular testing if at risk",
        "post": "Follow strict ART adherence, regular monitoring, and healthy lifestyle practices",
    },
    "hyperthyroidism": {
        "pre": "Attend regular check-ups, avoid excessive iodine intake, and manage stress",
        "post": "Take medicines regularly and continue thyroid function follow-up",
    },
    "hypoglycemia": {
        "pre": "Avoid skipping meals, monitor blood glucose if diabetic, and carry quick glucose source",
        "post": "Identify triggers, maintain regular meals, and monitor recurrent episodes",
    },
    "(vertigo) paroymsal  positional vertigo": {
        "pre": "Avoid sudden head movements, stay hydrated, maintain sleep, and limit caffeine/alcohol",
        "post": "Follow vestibular exercises and avoid known trigger positions",
    },
    "chronic cholestasis": {
        "pre": "Maintain healthy weight, balanced diet, and avoid alcohol with regular check-ups",
        "post": "Follow prescribed low-fat diet, monitor regularly, and use supplements if advised",
    },
    "gastroenteritis": {
        "pre": "Practice food and water hygiene, avoid contaminated food, maintain hand hygiene",
        "post": "Hydrate well, follow bland diet, rest, and seek care if persistent vomiting or dehydration occurs",
    },
    "heart attack": {
        "pre": "Maintain healthy weight, quit smoking, manage blood pressure and diabetes, exercise regularly",
        "post": "Take medications regularly, attend cardiac rehabilitation, follow lifestyle modifications and follow-up",
    },
    "paralysis (brain hemorrhage)": {
        "pre": "Control blood pressure, avoid smoking, limit alcohol, follow healthy diet and activity",
        "post": "Follow rehabilitation program, take prescribed medicines, attend therapy sessions, continue follow-up",
    },
    "jaundice": {
        "pre": "Vaccinate for hepatitis where indicated, avoid alcohol, and follow safe food and water practices",
        "post": "Take adequate rest, hydrate well, avoid fatty foods/alcohol, and continue monitoring",
    },
    "alcoholic hepatitis": {
        "pre": "Avoid excessive alcohol intake, maintain healthy diet, and do regular health check-ups",
        "post": "Ensure complete alcohol abstinence, nutritional support, and regular liver follow-up",
    },
    "hepatitis e": {
        "pre": "Maintain food/water hygiene and avoid unsafe consumption in high-risk settings",
        "post": "Hydrate, rest, avoid alcohol, and follow medical advice until recovery",
    },
    "hepatitis d": {
        "pre": "Prevent hepatitis B exposure through vaccination and safe practices",
        "post": "Continue specialist follow-up, avoid alcohol, and monitor liver status",
    },
    "covid-19": {
        "pre": "Wear a mask in crowded or poorly ventilated areas, sanitize hands, keep distance from symptomatic people, improve indoor ventilation",
        "post": "Isolate as advised, monitor oxygen saturation, stay hydrated and rest, seek urgent care for breathlessness or chest pain",
    },
}

ALIASES: Dict[str, str] = {
    "covid19": "covid-19",
    "covid 19": "covid-19",
    "coronavirus disease": "covid-19",
    "peptic ulcer diseae": "peptic ulcer disease",
}


def _is_feature_col(col_name: Any) -> bool:
    col = str(col_name).strip()
    low = col.lower()
    # Keep rare "Unnamed:*" symptom columns that may exist in trained models.
    # Exclude only the common CSV index artifact column.
    if low in {"unnamed: 0", "unnamed:0"}:
        return False
    if low in {"disease", "prognosis", "label", "target"}:
        return False
    return True


def ensure_dirs() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATASETS_DIR, exist_ok=True)
    os.makedirs("static/reports", exist_ok=True)


def _read_csv_with_fallback(candidates: List[str]) -> pd.DataFrame:
    for path in candidates:
        if os.path.exists(path):
            return pd.read_csv(path)
    return pd.DataFrame()


def load_artifacts() -> Dict[str, Any]:
    ensure_dirs()
    model_candidates = [
        os.path.join(MODELS_DIR, "trained_algorithms.pkl"),
        "trained_algorithms.pkl",
    ]
    encoder_candidates = [
        os.path.join(MODELS_DIR, "label_encoder.pkl"),
        "label_encoder.pkl",
    ]
    feature_candidates = [
        os.path.join(MODELS_DIR, "feature_columns.pkl"),
        "feature_columns.pkl",
    ]

    artifacts: Dict[str, Any] = {
        "models": {},
        "label_encoder": None,
        "feature_columns": [],
    }
    for c in model_candidates:
        if os.path.exists(c):
            artifacts["models"] = joblib.load(c)
            break
    for c in encoder_candidates:
        if os.path.exists(c):
            artifacts["label_encoder"] = joblib.load(c)
            break
    for c in feature_candidates:
        if os.path.exists(c):
            artifacts["feature_columns"] = joblib.load(c)
            break

    artifacts["dataset"] = _read_csv_with_fallback(
        [
            os.path.join(DATASETS_DIR, "dataset.csv"),
            "Processed_Dataset.csv",
            "dataset.csv",
        ]
    )
    artifacts["descriptions"] = _read_csv_with_fallback(
        [
            os.path.join(DATASETS_DIR, "description.csv"),
            "Disease_Description.csv",
            "description.csv",
        ]
    )
    artifacts["precautions"] = _read_csv_with_fallback(
        [os.path.join(DATASETS_DIR, "precautions.csv"), "precautions.csv"]
    )
    artifacts["diets"] = _read_csv_with_fallback(
        [os.path.join(DATASETS_DIR, "diets.csv"), "diets.csv"]
    )
    artifacts["specialists"] = _read_csv_with_fallback(
        [
            os.path.join(DATASETS_DIR, "specialists.csv"),
            "Doctor_Specialist.csv",
            "specialists.csv",
        ]
    )
    if not artifacts["feature_columns"] and not artifacts["dataset"].empty:
        artifacts["feature_columns"] = [c for c in artifacts["dataset"].columns if _is_feature_col(c)]
    else:
        artifacts["feature_columns"] = [c for c in artifacts["feature_columns"] if _is_feature_col(c)]
    return artifacts


def normalize_symptom(symptom: str) -> str:
    return symptom.strip().lower().replace(" ", "_")


def get_symptom_list(feature_columns: List[str], dataset: pd.DataFrame) -> List[str]:
    if feature_columns:
        return sorted([str(c) for c in feature_columns if _is_feature_col(c)])
    if not dataset.empty:
        candidates = [col for col in dataset.columns if _is_feature_col(col)]
        return sorted([str(c) for c in candidates])
    return []


def create_feature_vector(feature_columns: List[str], symptoms: List[str]) -> np.ndarray:
    normalized = {normalize_symptom(s) for s in symptoms}
    vector = np.zeros(len(feature_columns), dtype=float)
    col_map = {normalize_symptom(col): idx for idx, col in enumerate(feature_columns)}
    for sym in normalized:
        if sym in col_map:
            vector[col_map[sym]] = 1.0
    return vector.reshape(1, -1)


def _risk_band(score: float) -> str:
    if score <= 30:
        return "Low"
    if score < 70:
        return "Medium"
    return "High"


def _risk_adjustment(base: float, user_profile: Dict[str, Any], history: List[str]) -> float:
    age = int(user_profile.get("age", 0) or 0)
    adjust = 0.0
    if age >= 60:
        adjust += 7.5
    history_set = {h.lower() for h in history}
    adjust += min(12.0, len(history_set) * 2.5)
    for key in ("has_hypertension", "has_diabetes", "has_heart_disease"):
        if str(user_profile.get(key, "no")).lower() in ("yes", "true", "1"):
            adjust += 3.0
    return max(0.0, min(100.0, base + adjust))


def _metadata_for_disease(disease: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    result = {
        "description": "No description available.",
        "specialist": "General Physician",
        "precautions_before": [],
        "precautions_after": [],
        "diet": "Consult a nutrition specialist.",
    }
    desc_df = artifacts.get("descriptions", pd.DataFrame())
    if not desc_df.empty and len(desc_df.columns) >= 2:
        first, second = desc_df.columns[0], desc_df.columns[1]
        match = desc_df[desc_df[first].astype(str).str.lower() == disease.lower()]
        if not match.empty:
            result["description"] = _safe_text(match.iloc[0][second], result["description"])

    spec_df = artifacts.get("specialists", pd.DataFrame())
    if not spec_df.empty and len(spec_df.columns) >= 2:
        first, second = spec_df.columns[0], spec_df.columns[1]
        match = spec_df[spec_df[first].astype(str).str.lower() == disease.lower()]
        if not match.empty:
            result["specialist"] = _safe_text(match.iloc[0][second], result["specialist"])

    prec_df = artifacts.get("precautions", pd.DataFrame())
    if not prec_df.empty:
        first = prec_df.columns[0]
        match = prec_df[prec_df[first].astype(str).str.lower() == disease.lower()]
        if not match.empty:
            values = [_safe_text(v) for v in match.iloc[0].tolist()[1:] if _safe_text(v)]
            if values:
                split_idx = max(1, len(values) // 2)
                result["precautions_before"] = values[:split_idx]
                result["precautions_after"] = values[split_idx:]

    diet_df = artifacts.get("diets", pd.DataFrame())
    if not diet_df.empty and len(diet_df.columns) >= 2:
        first, second = diet_df.columns[0], diet_df.columns[1]
        match = diet_df[diet_df[first].astype(str).str.lower() == disease.lower()]
        if not match.empty:
            result["diet"] = _safe_text(match.iloc[0][second], result["diet"])

    key = _normalize_disease_key(disease)
    if key in MANUAL_DIET_RECOMMENDATIONS:
        result["diet"] = MANUAL_DIET_RECOMMENDATIONS[key]

    return result


def _split_precaution_items(values: List[str]) -> List[str]:
    items: List[str] = []
    for value in values:
        text = _safe_text(value)
        if not text:
            continue
        # Precaution datasets are often comma-separated in a single cell.
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if parts:
            items.extend(parts)
        else:
            items.append(text)
    # de-duplicate while preserving order
    seen = set()
    unique = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _manual_precautions_for_disease(disease: str) -> Dict[str, List[str]] | None:
    key = _normalize_disease_key(disease)
    if key in MANUAL_PRECAUTION_TEXT:
        row = MANUAL_PRECAUTION_TEXT[key]
        return {
            "pre": _split_precaution_items([row.get("pre", "")]),
            "post": _split_precaution_items([row.get("post", "")]),
        }
    normalized = key.replace(" ", "").replace("-", "")
    if "covid" in normalized or "coronavirus" in key:
        row = MANUAL_PRECAUTION_TEXT["covid-19"]
        return {
            "pre": _split_precaution_items([row.get("pre", "")]),
            "post": _split_precaution_items([row.get("post", "")]),
        }
    return None


def _normalize_disease_key(disease: str) -> str:
    key = disease.strip().lower()
    key = ALIASES.get(key, key)
    return key


def _top3_by_band(predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_band = {"High": [], "Medium": [], "Low": []}
    for p in predictions:
        by_band[p["risk_classification"]].append(p)
    chosen = []
    for band in ("High", "Medium", "Low"):
        if by_band[band]:
            by_band[band].sort(key=lambda x: x["probability"], reverse=True)
            chosen.append(by_band[band][0])
    if len(chosen) < 3:
        leftovers = [p for p in predictions if p not in chosen]
        leftovers.sort(key=lambda x: x["probability"], reverse=True)
        for item in leftovers:
            if len(chosen) == 3:
                break
            chosen.append(item)
    chosen.sort(key=lambda x: x["probability"], reverse=True)
    return chosen[:3]


def _default_precautions(disease: str, risk_band: str) -> Tuple[List[str], List[str]]:
    disease_text = disease.replace("_", " ")
    if risk_band == "High":
        before = [
            f"Do not ignore persistent or worsening symptoms linked to {disease_text}.",
            "Avoid self-medication with antibiotics or steroids without medical advice.",
            "Maintain hydration and avoid heavy physical strain until reviewed by a doctor.",
        ]
        after = [
            "Book specialist consultation within 24 hours.",
            "Follow prescribed tests and treatment schedule strictly.",
            "Seek emergency care immediately if breathing issues, chest pain, or severe weakness appear.",
        ]
    elif risk_band == "Medium":
        before = [
            f"Track symptom changes related to {disease_text} for the next 24-48 hours.",
            "Prefer light meals, rest, and good hydration.",
            "Avoid known triggers such as junk food, smoking, or alcohol.",
        ]
        after = [
            "Consult a physician if symptoms persist or increase.",
            "Follow medication and dietary advice provided by the doctor.",
            "Repeat follow-up check if no improvement in 2-3 days.",
        ]
    else:
        before = [
            f"Continue basic preventive care for possible {disease_text}.",
            "Maintain sleep, hydration, and balanced nutrition.",
            "Observe symptoms and avoid unnecessary stress.",
        ]
        after = [
            "Use home care and monitor recovery.",
            "Consult doctor if symptoms continue beyond expected duration.",
            "Keep regular preventive checkups and healthy lifestyle habits.",
        ]
    return before, after


def _extract_models(models_blob: Any) -> List[Any]:
    """Normalize loaded model bundle into plain estimator objects."""
    if isinstance(models_blob, dict):
        raw_models = list(models_blob.values())
    elif isinstance(models_blob, (list, tuple)):
        raw_models = list(models_blob)
    else:
        raw_models = [models_blob]

    estimators = []
    for item in raw_models:
        if hasattr(item, "predict"):
            estimators.append(item)
            continue
        if isinstance(item, dict):
            model_obj = item.get("model")
            if hasattr(model_obj, "predict"):
                estimators.append(model_obj)
    return estimators


def _class_to_index(pred_value: Any, label_encoder: Any) -> int | None:
    """Convert model output class label/index to consistent index."""
    try:
        return int(pred_value)
    except Exception:
        pass
    try:
        return int(label_encoder.transform([pred_value])[0])
    except Exception:
        return None


def _fallback_lime_text(feature_vector: np.ndarray, feature_columns: List[str]) -> str:
    active = []
    for idx, value in enumerate(feature_vector[0]):
        if value > 0 and idx < len(feature_columns):
            active.append(str(feature_columns[idx]).replace("_", " "))
    if not active:
        return "No active symptom features were selected for explanation."
    top = active[:6]
    return (
        "Model compatibility issue for full LIME. Key contributing symptoms from input: "
        + ", ".join(top)
        + "."
    )


def _build_lime(
    feature_vector: np.ndarray,
    feature_columns: List[str],
    artifacts: Dict[str, Any],
) -> str:
    models = artifacts.get("models", {})
    dataset = artifacts.get("dataset", pd.DataFrame())
    label_encoder = artifacts.get("label_encoder")
    model = None
    model_candidates = _extract_models(models)
    for candidate in model_candidates:
        if hasattr(candidate, "predict_proba"):
            model = candidate
            break
    if model is None or dataset.empty or label_encoder is None:
        return _fallback_lime_text(feature_vector, feature_columns)
    try:
        if "prognosis" in dataset.columns:
            x_train = dataset.drop(columns=["prognosis"]).values
        else:
            x_train = dataset.iloc[:, :-1].values
        class_names = [str(c) for c in label_encoder.classes_]
        explainer = LimeTabularExplainer(
            x_train,
            feature_names=feature_columns,
            class_names=class_names,
            discretize_continuous=False,
            mode="classification",
        )
        exp = explainer.explain_instance(
            feature_vector[0],
            model.predict_proba,
            num_features=min(6, len(feature_columns)),
        )
        lines = []
        for f, w in exp.as_list():
            feature_text = str(f).replace("_", " ").replace("<=", "absent").replace(">", "present")
            if w >= 0:
                lines.append(f"{feature_text} is a key indicator. Impact score: {abs(w):.3f}")
            else:
                lines.append(f"{feature_text} helps rule out alternatives. Impact score: {abs(w):.3f}")
        return " | ".join(lines)
    except Exception:
        return _fallback_lime_text(feature_vector, feature_columns)


def run_prediction_pipeline(
    symptoms: List[str],
    user_profile: Dict[str, Any],
    history: List[str],
    artifacts: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], str]:
    models = artifacts.get("models") or {}
    label_encoder = artifacts.get("label_encoder")
    feature_columns = artifacts.get("feature_columns") or []
    if not models or label_encoder is None or not feature_columns:
        raise ValueError("Model artifacts are missing or incomplete.")

    feature_vector = create_feature_vector(feature_columns, symptoms)

    model_list = _extract_models(models)
    if not model_list:
        raise ValueError("No valid model objects found in trained_algorithms.pkl")
    proba_stack = []
    votes = []
    for model in model_list:
        if hasattr(model, "predict_proba"):
            proba_stack.append(model.predict_proba(feature_vector)[0])
        pred = model.predict(feature_vector)[0]
        cls_idx = _class_to_index(pred, label_encoder)
        if cls_idx is not None:
            votes.append(cls_idx)

    if proba_stack:
        final_proba = np.mean(np.array(proba_stack), axis=0)
    else:
        final_proba = np.zeros(len(label_encoder.classes_))
        if votes:
            vote_counts = pd.Series(votes).value_counts(normalize=True)
            for cls, ratio in vote_counts.items():
                final_proba[int(cls)] = ratio

    predictions = []
    for idx, prob in enumerate(final_proba):
        disease = str(label_encoder.inverse_transform([idx])[0])
        probability = round(float(prob) * 100.0, 2)
        adjusted = round(_risk_adjustment(probability, user_profile, history), 2)
        risk_band = _risk_band(adjusted)
        md = _metadata_for_disease(disease, artifacts)
        before = _split_precaution_items(md["precautions_before"])
        after = _split_precaution_items(md["precautions_after"])

        manual = _manual_precautions_for_disease(disease)
        if manual:
            before = manual["pre"]
            after = manual["post"]

        # If only one side has data, rebalance to avoid "Not available" on one side.
        if before and not after:
            split_idx = max(1, len(before) // 2)
            after = before[split_idx:]
            before = before[:split_idx]
        elif after and not before:
            split_idx = max(1, len(after) // 2)
            before = after[:split_idx]
            after = after[split_idx:]

        if not before and not after:
            before, after = _default_precautions(disease, risk_band)
        predictions.append(
            {
                "disease": disease,
                "probability": adjusted,
                "risk_classification": risk_band,
                "description": md["description"],
                "specialist": md["specialist"],
                "precautions_before": before,
                "precautions_after": after,
                "precautions": before + after,
                "diet_recommendation": md["diet"],
            }
        )
    predictions.sort(key=lambda x: x["probability"], reverse=True)
    top_three = _top3_by_band(predictions)
    lime_text = _build_lime(feature_vector, feature_columns, artifacts)
    return top_three, lime_text


def get_multispeciality_hospitals(location: str, api_key: str) -> List[Dict[str, str]]:
    import requests

    if not location:
        return []
    blocked = {"restaurant", "pharmacy", "cafe", "store"}
    unique: Dict[str, Dict[str, str]] = {}

    if api_key:
        try:
            url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
            query = f"multispeciality hospital near {location}"
            resp = requests.get(url, params={"query": query, "key": api_key}, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("results", [])
            for item in raw:
                types = set(item.get("types", []))
                if "hospital" not in types:
                    continue
                if blocked.intersection(types):
                    continue
                name = _safe_text(item.get("name"))
                address = _safe_text(item.get("formatted_address"))
                place_id = _safe_text(item.get("place_id"))
                if place_id:
                    map_link = (
                        "https://www.google.com/maps/search/?api=1&query="
                        f"{requests.utils.quote(name)}&query_place_id={requests.utils.quote(place_id)}"
                    )
                else:
                    map_link = (
                        "https://www.google.com/maps/search/?api=1&query="
                        f"{requests.utils.quote((name + ' ' + address).strip())}"
                    )
                directions_link = (
                    "https://www.google.com/maps/dir/?api=1"
                    f"&origin={requests.utils.quote(location)}"
                    f"&destination={requests.utils.quote((name + ' ' + address).strip())}"
                    "&travelmode=driving"
                )
                website_link = ""
                if place_id:
                    try:
                        details = requests.get(
                            "https://maps.googleapis.com/maps/api/place/details/json",
                            params={
                                "place_id": place_id,
                                "fields": "website,url",
                                "key": api_key,
                            },
                            timeout=10,
                        )
                        details.raise_for_status()
                        details_data = details.json().get("result", {})
                        website_link = _safe_text(details_data.get("website"))
                        if not website_link:
                            website_link = _safe_text(details_data.get("url"))
                    except Exception:
                        website_link = ""
                if not website_link:
                    website_link = (
                        "https://www.google.com/search?q="
                        f"{requests.utils.quote((name + ' official website').strip())}"
                    )
                key = f"{name}|{address}".lower()
                if key and key not in unique:
                    unique[key] = {
                        "name": name,
                        "address": address,
                        "link": map_link,
                        "directions_link": directions_link,
                        "website_link": website_link,
                    }
                if len(unique) >= 5:
                    break
        except Exception:
            pass

    if unique:
        return list(unique.values())[:5]

    # No-key fallback using OpenStreetMap Nominatim search
    try:
        q = f"hospital near {location}"
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q, "format": "jsonv2", "limit": 10, "extratags": 1},
            headers={"User-Agent": "disease-prediction-app"},
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        for row in rows:
            display = _safe_text(row.get("display_name"))
            if not display:
                continue
            name = display.split(",")[0].strip()
            if "hospital" not in display.lower() and "medical" not in display.lower():
                continue
            lat = _safe_text(row.get("lat"))
            lon = _safe_text(row.get("lon"))
            if lat and lon:
                map_link = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=16/{lat}/{lon}"
            else:
                map_link = (
                    "https://www.google.com/maps/search/?api=1&query="
                    f"{requests.utils.quote(display)}"
                )
            directions_link = (
                "https://www.google.com/maps/dir/?api=1"
                f"&origin={requests.utils.quote(location)}"
                f"&destination={requests.utils.quote(display)}"
                "&travelmode=driving"
            )
            tags = row.get("extratags", {}) or {}
            website_link = _safe_text(tags.get("website"))
            if not website_link:
                website_link = _safe_text(tags.get("contact:website"))
            if not website_link:
                website_link = (
                    "https://www.google.com/search?q="
                    f"{requests.utils.quote((name + ' official website').strip())}"
                )
            key = f"{name}|{display}".lower()
            if key not in unique:
                unique[key] = {
                    "name": name,
                    "address": display,
                    "link": map_link,
                    "directions_link": directions_link,
                    "website_link": website_link,
                }
            if len(unique) >= 5:
                break
    except Exception:
        pass

    return list(unique.values())[:5]
