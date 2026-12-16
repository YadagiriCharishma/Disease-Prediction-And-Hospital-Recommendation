risk prediction with new dataset/
│
├── app.py
├── prediction_helpers.py
├── pdf_report.py
├── ollama_report.py
├── llm_text_utils.py
│
├── app.db
│
├── requirements.txt
│
├── RandomForestClassifier_model.pkl
├── DecisionTreeClassifier_model.pkl
├── GaussianNB_model.pkl
├── KNeighborsClassifier_model.pkl
├── SVC_model.pkl
├── label_encoder.pkl
├── trained_algorithms.pkl
│
├── Processed_Dataset.csv
├── Original_Dataset_Extended.csv
├── Disease_Description.csv
├── Doctor_Specialist.csv
├── Doctor_Versus_Disease.csv
│
├── static/
│   ├── css/
│   ├── js/
│   └── reports/
│
├── templates/
│   ├── landing.html
│   ├── home.html
│   ├── login.html
│   ├── register.html
│   ├── about.html
│   ├── contact.html
│   └── ...
│
└── updated_dataset_code_.ipynb



# AI Disease Prediction System — Complete Project Documentation

**Project name:** Disease Prediction System (Risk Prediction with Extended Dataset)  
**Type:** Full-stack web application with machine learning  
**Primary language:** Python (Flask backend) + HTML/CSS/JavaScript frontend  
**Last documented:** June 26, 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Goals & Scope](#2-project-goals--scope)
3. [System Architecture](#3-system-architecture)
4. [Project Directory Structure](#4-project-directory-structure)
5. [Technology Stack](#5-technology-stack)
6. [Installation & Setup](#6-installation--setup)
7. [Configuration & Environment Variables](#7-configuration--environment-variables)
8. [Database Design](#8-database-design)
9. [Machine Learning Pipeline](#9-machine-learning-pipeline)
10. [Datasets & Metadata Files](#10-datasets--metadata-files)
11. [Backend Application (`app.py`)](#11-backend-application-apppy)
12. [Prediction Engine (`prediction_helpers.py`)](#12-prediction-engine-prediction_helperspy)
13. [Report Generation & AI Summary](#13-report-generation--ai-summary)
14. [Frontend & User Interface](#14-frontend--user-interface)
15. [API Reference](#15-api-reference)
16. [User Workflows](#16-user-workflows)
17. [Security Considerations](#17-security-considerations)
18. [Optional Integrations](#18-optional-integrations)
19. [Jupyter Notebook (`updated_dataset_code_.ipynb`)](#19-jupyter-notebook-updated_dataset_code_ipynb)
20. [Downloads Center](#20-downloads-center)
21. [Limitations & Disclaimers](#21-limitations--disclaimers)
22. [Troubleshooting](#22-troubleshooting)
23. [Future Enhancements](#23-future-enhancements)

---

## 1. Executive Summary

This project is an **AI-powered disease prediction and healthcare recommendation platform**. Users register and log in, enter symptoms and medical context, and receive:

- **Top 3 disease predictions** with probability scores and risk classification (Low / Medium / High)
- **Disease descriptions**, recommended **specialists**, **diet advice**, and **precautions**
- **LIME-based explainability** for model decisions
- **Nearby hospital recommendations** (Google Maps or OpenStreetMap fallback)
- **Optional AI narrative summary** via local Ollama LLM
- **Downloadable PDF reports** and optional email delivery

The system uses an **ensemble of six scikit-learn classifiers** trained on a binary symptom dataset covering **45 diseases** and **148 symptom features**, with approximately **5,280 training records**.

---

## 2. Project Goals & Scope

### Goals

| Goal | Implementation |
|------|----------------|
| Early disease risk identification | Multi-model ML ensemble on symptom binary vectors |
| Personalized recommendations | Age, gender, comorbidities, and disease history adjust risk scores |
| Specialist guidance | `Doctor_Versus_Disease.csv` + `Doctor_Specialist.csv` mapping |
| Explainability | LIME tabular explanations on active symptoms |
| Care navigation | Hospital lookup by user location |
| Report sharing | PDF generation + optional SMTP email |

### Out of Scope

- This is **not** a substitute for professional medical diagnosis
- No real-time vitals, lab results, or imaging integration
- Contact form is UI-only (shows alert, does not persist messages)
- Password reset does not use email verification tokens

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Browser (Client)                                │
│  landing.html → home.html → login/register → index.html (prediction)    │
│  static/js/app.js  |  static/css/style.css  |  static/js/ui.js          │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP (HTML + JSON API)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    Flask Application (app.py)                           │
│  Routes: auth, pages, /api/symptoms, /api/predict, downloads            │
│  Session management (SQLite users)  |  Flask-Mail (optional)            │
└───────┬─────────────────┬──────────────────┬────────────────────────────┘
        │                 │                  │
        ▼                 ▼                  ▼
┌───────────────┐ ┌──────────────────┐ ┌─────────────────────────────────┐
│  SQLite DB    │ │ prediction_      │ │ External Services (optional)    │
│  (app.db)     │ │ helpers.py       │ │ • Google Maps Places API        │
│  users table  │ │ • load artifacts │ │ • OpenStreetMap Nominatim       │
└───────────────┘ │ • ensemble ML    │ │ • Ollama (local LLM)            │
                  │ • LIME explain   │ └─────────────────────────────────┘
                  │ • hospital lookup│
                  └────────┬─────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌──────────────────┐
│ *.pkl models  │  │ CSV datasets  │  │ pdf_report.py    │
│ label_encoder │  │ descriptions  │  │ ollama_report.py │
│ feature cols  │  │ specialists   │  │ → static/reports │
└───────────────┘  └───────────────┘  └──────────────────┘
```

### Prediction Flow (End-to-End)

1. User selects symptoms → frontend sends JSON to `/api/predict`
2. Backend loads user profile from SQLite session
3. Symptoms converted to binary feature vector (148 dimensions)
4. All trained models produce probabilities → **averaged ensemble**
5. Probabilities converted to percentages; **risk adjustment** applied using age/history/comorbidities
6. Top prediction per risk band (High, Medium, Low) returned (max 3 diseases)
7. Metadata enriched from CSV files + manual precaution/diet dictionaries
8. LIME explanation generated
9. Hospitals fetched; Ollama summary attempted; PDF created
10. JSON response returned; user can download PDF

---

## 4. Project Directory Structure

```
risk predection with new dataset (2)/
├── run.bat                          # Windows launcher → runs app.py
├── readme.md                        # Brief file tree reference
├── PROJECT_DOCUMENTATION.md         # This document
│
└── risk predection with new dataset/
    ├── app.py                       # Main Flask application
    ├── prediction_helpers.py        # ML inference, LIME, hospitals
    ├── pdf_report.py                # PDF report builder (ReportLab)
    ├── ollama_report.py             # Optional Ollama LLM summaries
    ├── llm_text_utils.py            # JSON-safe text utilities
    │
    ├── requirements.txt             # Python dependencies
    ├── .env                         # Local secrets (do NOT commit)
    ├── .env.example                 # Environment variable template
    ├── app.db                       # SQLite user database (auto-created)
    │
    ├── trained_algorithms.pkl       # Ensemble model bundle (primary)
    ├── label_encoder.pkl            # Disease label encoder
    ├── RandomForestClassifier_model.pkl
    ├── DecisionTreeClassifier_model.pkl
    ├── GaussianNB_model.pkl
    ├── KNeighborsClassifier_model.pkl
    ├── SVC_model.pkl
    │
    ├── Processed_Dataset.csv        # Binary symptom matrix (5280 × 148 + Disease)
    ├── Original_Dataset_Extended (1).csv   # Raw multi-symptom rows
    ├── Disease_Description.csv      # Disease → description text
    ├── Doctor_Specialist.csv          # Specialist type list
    ├── Doctor_Versus_Disease.csv    # Disease → recommended specialist
    │
    ├── updated_dataset_code_.ipynb  # Data prep + model training notebook
    │
    ├── models/                      # Optional alternate artifact location
    ├── datasets/                    # Optional alternate dataset location
    │
    ├── static/
    │   ├── css/style.css            # Application styling
    │   ├── js/app.js                # Prediction dashboard logic
    │   ├── js/ui.js                 # About page modal interactions
    │   └── reports/                 # Generated PDF reports per user
    │
    └── templates/
        ├── base.html                # Layout shell + navigation
        ├── landing.html             # Splash / entry page
        ├── home.html                # Marketing home page
        ├── about.html               # Project info + modals
        ├── contact.html             # Contact form (demo)
        ├── login.html               # User login
        ├── register.html            # User registration
        ├── forgot_password.html     # Password reset (no email token)
        └── index.html               # Prediction dashboard (protected)
```

---

## 5. Technology Stack

| Layer | Technology |
|-------|------------|
| Web framework | Flask |
| Database | SQLite3 |
| Authentication | Werkzeug password hashing + Flask sessions |
| Email | Flask-Mail (SMTP) |
| ML / Data | scikit-learn, pandas, numpy, joblib |
| Explainability | LIME (`lime.lime_tabular.LimeTabularExplainer`) |
| PDF | ReportLab |
| HTTP client | requests |
| Config | python-dotenv |
| Frontend | Jinja2 templates, vanilla JavaScript, CSS |
| Optional LLM | Ollama REST API |
| Optional maps | Google Maps Places API, OpenStreetMap Nominatim |

### Python Dependencies (`requirements.txt`)

```
flask
flask-mail
python-dotenv
scikit-learn
pandas
numpy
joblib
reportlab
lime
requests
```

---

## 6. Installation & Setup

### Prerequisites

- Python 3.10+ recommended
- pip package manager
- (Optional) Ollama installed locally for AI summaries
- (Optional) Google Maps API key for enhanced hospital search

### Step-by-Step Setup

**1. Navigate to the application folder:**

```bash
cd "risk predection with new dataset"
```

**2. Create and activate a virtual environment (recommended):**

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Configure environment:**

```bash
copy .env.example .env
# Edit .env with your values (see Section 7)
```

**5. Verify model artifacts exist:**

Ensure these files are present in the project root (or `models/` subfolder):

- `trained_algorithms.pkl`
- `label_encoder.pkl`
- `Processed_Dataset.csv`

**6. Run the application:**

```bash
python app.py
```

Or on Windows from the parent folder:

```bash
run.bat
```

**7. Open in browser:**

```
http://127.0.0.1:5000/
```

Default debug mode is enabled unless `FLASK_DEBUG=0` is set in `.env`.

---

## 7. Configuration & Environment Variables

Copy `.env.example` to `.env` and configure:

| Variable | Required | Description |
|----------|----------|-------------|
| `SECRET_KEY` | Recommended | Flask session signing key. Auto-generated if missing. |
| `SESSION_COOKIE_SECURE` | No | Set `true` in production behind HTTPS |
| `FLASK_DEBUG` | No | `1`/`true` enables debug (default: on) |
| `GOOGLE_MAPS_API_KEY` | No | Enables Google Places hospital search |
| `MAIL_SERVER` | No | SMTP server (e.g. `smtp.gmail.com`) |
| `MAIL_PORT` | No | SMTP port (default: 587) |
| `MAIL_USERNAME` | No | SMTP login email |
| `MAIL_PASSWORD` | No | SMTP app password |
| `OLLAMA_URL` | No | Ollama base URL (default: `http://localhost:11434`) |
| `OLLAMA_MODEL` | No | Model name (e.g. `llama3`). Empty = local fallback summary |

> **Security note:** Never commit `.env` to version control. Rotate any credentials that may have been exposed. Use app-specific SMTP passwords, not your primary account password.

---

## 8. Database Design

**File:** `app.db` (SQLite, created automatically on first run)

### Table: `users`

| Column | Type | Description |
|--------|------|-------------|
| `id` | INTEGER PK | Auto-increment user ID |
| `full_name` | TEXT | Display name |
| `email` | TEXT UNIQUE | Login email (lowercased on insert) |
| `password_hash` | TEXT | Werkzeug hashed password |
| `age` | INTEGER | User age |
| `gender` | TEXT | Male / Female / Other |
| `has_hypertension` | TEXT | `yes` / `no` (default: `no`) |
| `has_diabetes` | TEXT | `yes` / `no` |
| `has_heart_disease` | TEXT | `yes` / `no` |
| `other_medical_conditions` | TEXT | Free-text notes |

### Session Data (Flask)

After login, the session stores:

- `user_id` — required for protected routes
- `full_name` — display purposes

---

## 9. Machine Learning Pipeline

### 9.1 Training Overview (from Jupyter Notebook)

The notebook `updated_dataset_code_.ipynb` performs:

1. **Load** `Original_Dataset_Extended.csv` — each row has a disease label and up to 17 symptom columns
2. **Feature engineering** — flatten all unique symptoms; create binary columns (1 = symptom present)
3. **Output** — `Processed_Dataset.csv` with `Disease` + 148 binary symptom columns
4. **Encode labels** — `LabelEncoder` → saved as `label_encoder.pkl`
5. **Train six algorithms** on full feature matrix
6. **Save** individual `.pkl` files and combined `trained_algorithms.pkl`

### 9.2 Algorithms Trained

| Algorithm | Key Hyperparameters (final training cell) |
|-----------|-------------------------------------------|
| Logistic Regression | `C=0.2`, `max_iter=1` |
| Decision Tree | `max_depth=20`, `min_samples_leaf=9` |
| Random Forest | `n_estimators=20`, `max_depth=5`, `min_samples_leaf=5` |
| SVM | `C=1.1`, `gamma='scale'`, `probability=True` |
| Naive Bayes (Gaussian) | `var_smoothing=1e-100` |
| K-Nearest Neighbors | `n_neighbors=1` |

### 9.3 Reported Training Accuracies (notebook output)

| Model | Accuracy |
|-------|----------|
| Logistic Regression | 95.208% |
| Decision Tree | 49.432% |
| Random Forest | 79.773% |
| SVM | 99.981% |
| Naive Bayes | 99.905% |
| K-Nearest Neighbors | 99.905% |
| **Ensemble (majority vote)** | **99.98%** |

> **Note:** These accuracies are computed on the **training set** (no held-out test split in the final training cell). Production inference uses **probability averaging** across models, not majority voting.

### 9.4 Runtime Inference (`run_prediction_pipeline`)

1. **Input:** List of symptom strings (e.g. `["fever", "cough"]`)
2. **Normalization:** Lowercase, spaces → underscores
3. **Feature vector:** Binary array of length 148; matching columns set to `1.0`
4. **Ensemble probability:** Mean of `predict_proba` outputs from all models with that method
5. **Fallback:** If no `predict_proba`, use normalized vote counts
6. **Risk adjustment:** Base probability modified by:
   - Age ≥ 60: +7.5%
   - Each disease in history: +2.5% (max +12%)
   - Hypertension / diabetes / heart disease flags: +3% each
   - Clamped to 0–100%
7. **Risk band:**
   - **Low:** ≤ 30%
   - **Medium:** 31–69%
   - **High:** ≥ 70%
8. **Top 3 selection:** Best disease from each band (High, Medium, Low), then fill remaining slots by highest probability

### 9.5 LIME Explainability

- Uses training data from `Processed_Dataset.csv` as background
- Explains the ensemble model with `predict_proba` (first compatible model)
- Returns human-readable feature impact strings for up to 6 active symptoms
- Falls back to listing selected symptoms if LIME fails

---

## 10. Datasets & Metadata Files

### 10.1 `Processed_Dataset.csv`

| Statistic | Value |
|-----------|-------|
| Rows | 5,280 |
| Diseases (classes) | 45 |
| Symptom features | 148 |
| Format | Binary (0/1) per symptom column + `Disease` label |

**Sample diseases:** AIDS, Acne, Allergy, Arthritis, Bronchial Asthma, COVID-19, Diabetes, Dengue, Fungal infection, Heart attack, Malaria, Migraine, Pneumonia, Tuberculosis, Typhoid, and others.

### 10.2 `Original_Dataset_Extended (1).csv`

Raw long-format data: each row contains `Disease` and multiple `Symptom_N` columns. Used as the source for binary feature generation in the notebook.

### 10.3 `Disease_Description.csv`

| Column | Description |
|--------|-------------|
| `Disease` | Disease name |
| `Description` | Plain-language medical description |

~43 diseases with descriptions.

### 10.4 `Doctor_Versus_Disease.csv`

Maps each disease to a recommended medical specialist (e.g., Diabetes → Endocrinologist, Heart attack → Cardiologist).

### 10.5 `Doctor_Specialist.csv`

List of specialist types referenced in the project (Allergist, Cardiologist, Dermatologist, Gastroenterologist, Hepatologist, etc.).

### 10.6 Manual Knowledge Bases (in code)

`prediction_helpers.py` contains extensive hard-coded dictionaries:

- **`MANUAL_DIET_RECOMMENDATIONS`** — diet guidance for 40+ conditions
- **`MANUAL_PRECAUTION_TEXT`** — pre/post precaution strings for 40+ conditions
- **`ALIASES`** — disease name normalization (e.g., `covid19` → `covid-19`)

These override or supplement CSV data when matches are found.

---

## 11. Backend Application (`app.py`)

### 11.1 Initialization

- Loads `.env` via `python-dotenv`
- Creates `static/reports`, `models/`, `datasets/` if missing
- Loads ML artifacts once at startup (`ARTIFACTS = load_artifacts()`)
- Initializes SQLite `users` table
- Configures Flask-Mail from environment
- Sets no-cache headers on all responses

### 11.2 Authentication Decorator

`@login_required` — redirects HTML requests to `/login`; returns `401 JSON` for `/api/*` routes.

### 11.3 Page Routes

| Route | Method | Auth | Template | Purpose |
|-------|--------|------|----------|---------|
| `/` | GET | No | `landing.html` | Entry splash screen |
| `/home` | GET | No | `home.html` | Feature overview |
| `/about` | GET | No | `about.html` | Project abstract/intro/conclusion |
| `/contact` | GET | No | `contact.html` | Contact form (demo) |
| `/register` | GET/POST | No | `register.html` | Account creation |
| `/login` | GET/POST | No | `login.html` | Authentication |
| `/logout` | GET | No | — | Clears session → login |
| `/forgot-password` | GET/POST | No | `forgot_password.html` | Direct password update by email |
| `/prediction` | GET | **Yes** | `index.html` | Main prediction dashboard |

### 11.4 Download Routes

| Route | File Served |
|-------|-------------|
| `/download-model` | `trained_algorithms.pkl` |
| `/download-dataset` | `Processed_Dataset.csv` |
| `/download-columns` | `feature_columns.pkl` (if exists) |
| `/download-report-file` | `models/accuracy_report.txt` |
| `/download-confusion-matrix` | `models/confusion_matrix.png` |
| `/download_report/<filename>` | User-owned PDF from `static/reports/` |

Report downloads enforce ownership: filename must start with `report_{user_id}_`.

---

## 12. Prediction Engine (`prediction_helpers.py`)

### Key Functions

| Function | Purpose |
|----------|---------|
| `load_artifacts()` | Load models, encoder, feature columns, CSV metadata |
| `get_symptom_list()` | Return sorted symptom names for autocomplete |
| `normalize_symptom()` | Standardize symptom string format |
| `create_feature_vector()` | Build binary numpy vector from selected symptoms |
| `run_prediction_pipeline()` | Full inference + metadata + LIME |
| `get_multispeciality_hospitals()` | Location-based hospital search |
| `_metadata_for_disease()` | Merge CSV + manual diet/precaution data |
| `_build_lime()` | Generate LIME explanation text |

### Hospital Search Logic

1. If `GOOGLE_MAPS_API_KEY` is set → Google Places Text Search (`multispeciality hospital near {location}`)
2. Filters results to `hospital` type; excludes restaurants/pharmacies
3. Fetches place details for website URLs when possible
4. Returns up to **5 hospitals** with map, directions, and website links
5. **Fallback:** OpenStreetMap Nominatim search (no API key required)

---

## 13. Report Generation & AI Summary

### 13.1 PDF Reports (`pdf_report.py`)

Generated via ReportLab into `static/reports/report_{user_id}_{timestamp}.pdf`.

**PDF sections:**

1. Title + generation timestamp
2. User profile (name, age, gender, location)
3. Symptoms, duration, disease history
4. Top predictions (disease, probability, risk, description, specialist, diet, precautions)
5. LIME explanation
6. Nearby hospitals list
7. AI summary (if available)

### 13.2 Ollama Integration (`ollama_report.py`)

- Sends structured JSON (user profile + predictions) to `{OLLAMA_URL}/api/generate`
- Prompt instructs concise, non-definitive clinical-style summary
- On failure or missing `OLLAMA_MODEL`, returns a **local template summary** based on top prediction

### 13.3 Email Delivery

When SMTP is configured in `.env`, the PDF is attached and sent to the user's registered email after each prediction. Response includes `email_status`: `sent`, `failed`, or `not-configured`.

---

## 14. Frontend & User Interface

### 14.1 Design System (`static/css/style.css`)

- Color palette: blues (`#2f549d`, `#254f95`), light backgrounds (`#e7edf7`, `#f8fbff`)
- Card-based layout with rounded corners and soft shadows
- Responsive grid (`.grid2`) for two-column forms
- Pill/chip components for symptoms and history tags
- Landing page: full-viewport gradient hero
- Auth pages: centered card layout

### 14.2 Prediction Dashboard (`index.html` + `app.js`)

**Location panel:**

- Manual city entry
- GPS button (browser geolocation → reverse geocode via Nominatim)
- Fallback location: Visakhapatnam if GPS fails

**Medical history chips:**

- Diabetes, Hypertension, Heart Disease, Asthma, Thyroid, Allergy, Other
- "Other" reveals free-text textarea

**Symptom entry:**

- Autocomplete from `/api/symptoms`
- Keyboard navigation (Arrow Up/Down, Enter)
- Selected symptoms shown as removable pills

**Results display:**

- Top 3 predictions with full metadata
- LIME text
- AI summary
- Hospital cards with external links
- PDF download button

**Downloads center:**

- Links to model, dataset, feature columns, accuracy report, confusion matrix

### 14.3 About Page Modals (`ui.js`)

Three informational modals: Abstract, Introduction, Conclusion — toggled by tab buttons.

---

## 15. API Reference

### `GET /api/symptoms`

**Auth:** Required (session)

**Response:**

```json
{
  "symptoms": ["acidity", "anxiety", "back_pain", "..."]
}
```

---

### `POST /api/predict`

**Auth:** Required (session)

**Request body:**

```json
{
  "symptoms": ["fever", "cough", "fatigue"],
  "duration_days": 5,
  "location": "Hyderabad",
  "disease_history": ["Diabetes", "Hypertension"]
}
```

**Success response (200):**

```json
{
  "location": "Hyderabad",
  "predictions": [
    {
      "disease": "Common Cold",
      "probability": 72.5,
      "risk_classification": "High",
      "description": "...",
      "specialist": "General Physician",
      "precautions_before": ["..."],
      "precautions_after": ["..."],
      "precautions": ["..."],
      "diet_recommendation": "..."
    }
  ],
  "lime_explanation": "fever is a key indicator. Impact score: 0.142 | ...",
  "hospitals": [
    {
      "name": "Example Hospital",
      "address": "123 Main St",
      "link": "https://...",
      "directions_link": "https://...",
      "website_link": "https://..."
    }
  ],
  "ai_summary": "For a 35-year-old Male, the top predicted condition is...",
  "report_url": "/download_report/report_5_20260625_133157.pdf",
  "email_status": "not-configured"
}
```

**Error responses:**

| Code | Condition |
|------|-----------|
| 400 | No symptoms, invalid input, missing artifacts |
| 401 | Session expired / not logged in |
| 500 | Unhandled server error |

---

## 16. User Workflows

### 16.1 New User Registration

```
Landing → Home → Login → Register
  → Fill profile + medical history
  → Redirect to Login
  → Login → Prediction Dashboard
```

### 16.2 Disease Prediction Session

```
Login → /prediction
  → Set location (city or GPS)
  → Select disease history chips
  → Type/select symptoms
  → Click "Next"
  → View predictions, LIME, hospitals, AI summary
  → Download PDF report
  → (Optional) Receive email with PDF
  → "New Prediction" to reset form
```

### 16.3 Password Reset

```
Login → Forgot password
  → Enter registered email + new password
  → Password updated directly (no email verification)
  → Redirect to Login
```

---

## 17. Security Considerations

| Area | Current Behavior | Recommendation |
|------|------------------|----------------|
| Password storage | Werkzeug hashing | Good |
| Sessions | HTTP-only, SameSite=Lax cookies | Set `SESSION_COOKIE_SECURE=true` in production |
| Report access | Filename prefix check (`report_{user_id}_`) | Good |
| Password reset | No token/email verification | Add secure reset flow for production |
| `.env` secrets | Local file | Never commit; rotate if exposed |
| Debug mode | Enabled by default | Disable in production |
| Medical data | Stored locally in SQLite | Add encryption/backups for real deployments |
| Contact form | Client-side alert only | No data leakage risk |

---

## 18. Optional Integrations

| Integration | Trigger | Fallback |
|-------------|---------|----------|
| Google Maps | `GOOGLE_MAPS_API_KEY` set | OpenStreetMap Nominatim |
| Ollama LLM | `OLLAMA_MODEL` set + Ollama running | Local template summary |
| SMTP Email | `MAIL_SERVER` + credentials configured | `email_status: not-configured` |

All optional integrations are wrapped in try/except blocks — **prediction never fails** because of them.

---

## 19. Jupyter Notebook (`updated_dataset_code_.ipynb`)

### Purpose

Complete data science workflow: exploration, preprocessing, model training, evaluation, and artifact export.

### Major Sections

1. **Environment setup** — pip installs (matplotlib, seaborn, scikit-learn)
2. **Imports** — pandas, sklearn classifiers, metrics, LabelEncoder, joblib
3. **Data loading** — `Original_Dataset_Extended.csv`
4. **Exploratory analysis** — disease counts, symptom frequency, visualizations
5. **Binary encoding** — symptom columns → 148 binary features
6. **Model training** — six algorithms with hyperparameter tuning experiments
7. **Artifact export** — `.pkl` files, `Processed_Dataset.csv`
8. **Ensemble evaluation** — majority voting accuracy
9. **Doctor/disease metadata** — loads specialist mapping CSVs

### How to Re-train Models

1. Open notebook in Jupyter Lab / Google Colab
2. Place `Original_Dataset_Extended.csv` in working directory
3. Run all cells sequentially
4. Copy generated `.pkl` files to the Flask app root
5. Restart `app.py`

---

## 20. Downloads Center

Available from the prediction dashboard for authenticated users:

| Button | Source File | Purpose |
|--------|-------------|---------|
| Download Trained Models | `trained_algorithms.pkl` | Full ensemble bundle |
| Download Dataset | `Processed_Dataset.csv` | Processed training data |
| Download Feature Columns | `feature_columns.pkl` | Symptom column names |
| Download Accuracy Report | `models/accuracy_report.txt` | Training metrics text |
| Download Confusion Matrix | `models/confusion_matrix.png` | Visual evaluation |

> Some optional files in `models/` may not exist until generated by the notebook.

---

## 21. Limitations & Disclaimers

1. **Not medical advice** — Predictions are probabilistic and for informational purposes only.
2. **Training-set evaluation** — Reported 99%+ accuracies may reflect overfitting; no rigorous cross-validation in production path.
3. **Symptom-only input** — No lab tests, imaging, or physical examination data.
4. **Dataset spelling inconsistencies** — Some disease/symptom names have typos (e.g., `Peptic ulcer diseae`, `Osteoarthristis`) preserved from source data.
5. **Duplicate symptom columns** — Processed dataset may contain duplicate column names from source merging.
6. **Password reset security** — Anyone knowing a registered email can reset the password.
7. **Contact form** — Does not send or store messages server-side.

---

## 22. Troubleshooting

| Problem | Likely Cause | Solution |
|---------|--------------|----------|
| `Model artifacts are missing` | `.pkl` files not found | Ensure `trained_algorithms.pkl` and `label_encoder.pkl` exist |
| Empty symptom list | Dataset/encoder not loaded | Check `Processed_Dataset.csv` is present |
| No hospitals returned | Invalid location or API limits | Try a major city name; set Google API key |
| AI summary always generic | Ollama not running | Start Ollama and set `OLLAMA_MODEL` |
| Email not sent | SMTP not configured | Fill `MAIL_*` variables in `.env` |
| Session expired on predict | Cookie cleared / not logged in | Log in again |
| LIME shows fallback text | Model/dataset mismatch | Verify `Processed_Dataset.csv` matches training data |
| `run.bat` fails | Wrong working directory | Run from folder containing `run.bat` |

---

## 23. Future Enhancements

Suggested improvements for production readiness:

- [ ] Train/validation/test split with cross-validation and calibrated probabilities
- [ ] Secure password reset with time-limited email tokens
- [ ] Admin dashboard for user and prediction analytics
- [ ] REST API rate limiting and CSRF protection on forms
- [ ] Docker containerization for deployment
- [ ] PostgreSQL instead of SQLite for multi-user scale
- [ ] FHIR / EHR integration for real clinical data
- [ ] Multilingual UI and symptom synonyms
- [ ] Model versioning and A/B testing
- [ ] Audit log for predictions and report downloads

---

## Quick Reference — File Responsibilities

| File | Responsibility |
|------|----------------|
| `app.py` | Flask routes, auth, API orchestration |
| `prediction_helpers.py` | ML inference, risk scoring, LIME, hospitals |
| `pdf_report.py` | PDF document generation |
| `ollama_report.py` | LLM narrative summaries |
| `llm_text_utils.py` | Safe text/JSON sanitization |
| `static/js/app.js` | Prediction UI logic |
| `static/js/ui.js` | About page modals |
| `static/css/style.css` | Visual design |
| `updated_dataset_code_.ipynb` | Data prep + model training |
| `Processed_Dataset.csv` | Training/inference background data |
| `trained_algorithms.pkl` | Production model ensemble |
| `label_encoder.pkl` | Disease class encoding/decoding |

---

**Document prepared for:** Risk Prediction with New Dataset project  
**For questions or extensions:** Refer to source code comments and this documentation alongside the Jupyter notebook training outputs.
Team Members( Batch -no -07)
|Name                 | Role                                                                                                      |
|Yadagiri Charishma   | Data Preprocessing, Algorithm Implementation, Model Training, Testing & Disease Prediction, Documentation |
|Kandregula Sai Sri   | Backend Logic, API Development & System Integration                                                       |
|Alla Madhuri         | Database Design, Data Storage, Retrieval & Prediction History Management                                  | 
|Nethala Syam Raviteja| UI Development, Dashboard Design & Graph Visualization                                                    |
                                                    
