from __future__ import annotations

import os
import secrets
import sqlite3
import traceback
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_mail import Mail, Message
from werkzeug.security import check_password_hash, generate_password_hash

from llm_text_utils import _json_safe, _safe_text
from ollama_report import generate_ollama_summary
from pdf_report import generate_prediction_pdf
from prediction_helpers import (
    ensure_dirs,
    get_multispeciality_hospitals,
    get_symptom_list,
    load_artifacts,
    normalize_symptom,
    run_prediction_pipeline,
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "app.db"
REPORTS_DIR = BASE_DIR / "static" / "reports"

load_dotenv()
ensure_dirs()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", secrets.token_hex(32))
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true",
    MAIL_SERVER=os.getenv("MAIL_SERVER", ""),
    MAIL_PORT=int(os.getenv("MAIL_PORT", "587")),
    MAIL_USE_TLS=True,
    MAIL_USERNAME=os.getenv("MAIL_USERNAME", ""),
    MAIL_PASSWORD=os.getenv("MAIL_PASSWORD", ""),
)
mail = Mail(app)

ARTIFACTS = load_artifacts()


@app.after_request
def add_no_cache_headers(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                age INTEGER,
                gender TEXT,
                has_hypertension TEXT DEFAULT 'no',
                has_diabetes TEXT DEFAULT 'no',
                has_heart_disease TEXT DEFAULT 'no',
                other_medical_conditions TEXT DEFAULT ''
            )
            """
        )


init_db()


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Session expired. Please login again."}), 401
            return redirect(url_for("login"))
        return fn(*args, **kwargs)

    return wrapper


def _file_or_404(path: Path):
    if not path.exists() or not path.is_file():
        return jsonify({"error": "Requested file not found."}), 404
    return send_file(path, as_attachment=True)


@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")
    data = request.form
    full_name = _safe_text(data.get("full_name"))
    email = _safe_text(data.get("email")).lower()
    password = _safe_text(data.get("password"))
    confirm_password = _safe_text(data.get("confirm_password"))
    age = int(data.get("age", 0) or 0)
    gender = _safe_text(data.get("gender"))
    if not full_name or not email or not password:
        return render_template("register.html", error="All required fields must be filled.")
    if password != confirm_password:
        return render_template("register.html", error="Passwords do not match.")
    with get_db() as conn:
        try:
            conn.execute(
                """
                INSERT INTO users (
                    full_name, email, password_hash, age, gender,
                    has_hypertension, has_diabetes, has_heart_disease, other_medical_conditions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    full_name,
                    email,
                    generate_password_hash(password),
                    age,
                    gender,
                    _safe_text(data.get("has_hypertension", "no")),
                    _safe_text(data.get("has_diabetes", "no")),
                    _safe_text(data.get("has_heart_disease", "no")),
                    _safe_text(data.get("other_medical_conditions", "")),
                ),
            )
        except sqlite3.IntegrityError:
            return render_template("register.html", error="Email already registered.")
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")
    email = _safe_text(request.form.get("email")).lower()
    password = _safe_text(request.form.get("password"))
    with get_db() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not user or not check_password_hash(user["password_hash"], password):
        return render_template("login.html", error="Invalid email or password.")
    session.clear()
    session["user_id"] = user["id"]
    session["full_name"] = user["full_name"]
    return redirect(url_for("prediction_page"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "GET":
        return render_template("forgot_password.html")
    email = _safe_text(request.form.get("email")).lower()
    new_password = _safe_text(request.form.get("new_password"))
    confirm_new_password = _safe_text(request.form.get("confirm_new_password"))
    if new_password != confirm_new_password:
        return render_template("forgot_password.html", error="New passwords do not match.")
    with get_db() as conn:
        updated = conn.execute(
            "UPDATE users SET password_hash = ? WHERE email = ?",
            (generate_password_hash(new_password), email),
        ).rowcount
    if not updated:
        return render_template("forgot_password.html", error="Email not found.")
    return redirect(url_for("login"))


@app.route("/prediction")
@login_required
def prediction_page():
    return render_template("index.html")


@app.route("/api/symptoms")
@login_required
def api_symptoms():
    symptoms = get_symptom_list(ARTIFACTS.get("feature_columns", []), ARTIFACTS.get("dataset"))
    return jsonify({"symptoms": symptoms})


@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    try:
        payload = request.get_json(silent=True) or {}
        symptoms = payload.get("symptoms", [])
        if not isinstance(symptoms, list) or not symptoms:
            return jsonify({"error": "Please provide at least one symptom."}), 400
        symptoms = [normalize_symptom(_safe_text(s)) for s in symptoms if _safe_text(s)]
        duration_days = int(payload.get("duration_days", 0) or 0)
        location = _safe_text(payload.get("location"))
        history = payload.get("disease_history", [])
        if not isinstance(history, list):
            history = []
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE id = ?", (session["user_id"],)).fetchone()
        if not user:
            return jsonify({"error": "Session expired. Please login again."}), 401

        user_profile: Dict[str, Any] = dict(user)
        user_profile["location"] = location
        predictions, lime_text = run_prediction_pipeline(symptoms, user_profile, history, ARTIFACTS)

        # Optional integrations should never break core prediction response
        try:
            hospitals = get_multispeciality_hospitals(location, os.getenv("GOOGLE_MAPS_API_KEY", ""))
        except Exception:
            hospitals = []
        try:
            ai_summary = generate_ollama_summary(user_profile, predictions)
        except Exception:
            ai_summary = "AI summary unavailable."

        filename = f"report_{session['user_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        report_path = REPORTS_DIR / filename
        report_url = ""
        try:
            generate_prediction_pdf(
                str(report_path),
                user_profile=user_profile,
                symptoms=symptoms,
                duration_days=duration_days,
                history=history,
                predictions=predictions,
                hospitals=hospitals,
                lime_text=lime_text,
                ai_summary=ai_summary,
            )
            report_url = url_for("download_report", filename=filename)
        except Exception:
            report_url = ""
        response = {
            "location": location,
            "predictions": predictions,
            "lime_explanation": lime_text,
            "hospitals": hospitals,
            "ai_summary": ai_summary,
            "report_url": report_url,
            "email_status": "not-configured",
        }
        if app.config.get("MAIL_SERVER") and app.config.get("MAIL_USERNAME"):
            try:
                msg = Message(
                    subject="Disease Prediction Report",
                    sender=app.config["MAIL_USERNAME"],
                    recipients=[user["email"]],
                    body="Your prediction summary is attached.",
                )
                with open(report_path, "rb") as fp:
                    msg.attach(filename, "application/pdf", fp.read())
                mail.send(msg)
                response["email_status"] = "sent"
            except Exception:
                response["email_status"] = "failed"
        return jsonify(_json_safe(response))
    except ValueError as exc:
        return jsonify({"error": _safe_text(exc)}), 400
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Prediction failed due to a server error."}), 500


@app.route("/download_report/<path:filename>")
@login_required
def download_report(filename: str):
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        return jsonify({"error": "Invalid filename."}), 400
    report_path = REPORTS_DIR / safe_name
    owner_id = f"report_{session['user_id']}_"
    if not safe_name.startswith(owner_id):
        return jsonify({"error": "Access denied."}), 403
    return _file_or_404(report_path)


@app.route("/download-model")
def download_model():
    path = BASE_DIR / "models" / "trained_algorithms.pkl"
    if not path.exists():
        path = BASE_DIR / "trained_algorithms.pkl"
    return _file_or_404(path)


@app.route("/download-dataset")
def download_dataset():
    path = BASE_DIR / "datasets" / "dataset.csv"
    if not path.exists():
        path = BASE_DIR / "Processed_Dataset.csv"
    return _file_or_404(path)


@app.route("/download-columns")
def download_columns():
    path = BASE_DIR / "models" / "feature_columns.pkl"
    if not path.exists():
        path = BASE_DIR / "feature_columns.pkl"
    return _file_or_404(path)


@app.route("/download-report-file")
def download_report_file():
    accuracy = BASE_DIR / "models" / "accuracy_report.txt"
    if accuracy.exists():
        return _file_or_404(accuracy)
    return jsonify({"error": "Accuracy report not found."}), 404


@app.route("/download-confusion-matrix")
def download_confusion_matrix():
    return _file_or_404(BASE_DIR / "models" / "confusion_matrix.png")


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "1").lower() in {"1", "true", "yes"}
    app.run(debug=debug_mode, use_reloader=False)
