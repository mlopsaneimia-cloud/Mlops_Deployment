# Project Structure — Anaemia Detection with Explainable AI

This document describes the complete directory layout, module responsibilities, and runtime architecture of the project.

---

## Directory Tree

```text
Anaemia_Detection_with_Explainable_AI/
├── .env.example                                   # Template environment variables for Django & Hugging Face URL
├── .gitignore                                     # Excludes db.sqlite3, .env, logs/, staticfiles/, and media/*.pkl
├── manage.py                                      # Django CLI entrypoint
├── create_admin.py                                # One-off script to create/reset the default 'admin' user
├── train.py                                       # Trains, versions (metadata.json), and enforces F1 quality gate
├── requirements.txt                               # Lightweight Django dependencies (Django, python-dotenv, reportlab)
├── README.md                                      # Setup, Hugging Face Space push, GitHub & PythonAnywhere deployment guide
├── PROJECT_STRUCTURE.md                           # This project structure reference
├── db.sqlite3                                     # Local SQLite database (gitignored)
│
├── .github/
│   └── workflows/
│       └── ci_cd.yml                              # GitHub Actions CI (manage.py check/test) & PythonAnywhere reload hook
│
├── Anaemia_Detection_with_Explainable_AI/         # Django project configuration package
│   ├── __init__.py
│   ├── asgi.py                                    # ASGI application entrypoint
│   ├── settings.py                                # Django settings, .env loading, HF_API_URL, logging & DB config
│   ├── urls.py                                    # Root URL routing (public, admin, user, /health/, /save_prediction/)
│   ├── views.py                                   # Public pages (index, login/register views) & /health/ JSON endpoint
│   └── wsgi.py                                    # WSGI application entrypoint (used by PythonAnywhere)
│
├── admins/                                        # Administrator portal Django app
│   ├── __init__.py
│   ├── admin.py                                   # Django admin registration
│   ├── apps.py                                    # App config
│   ├── models.py                                  # AdminModel (admin credentials)
│   ├── tests.py                                   # Admin app tests
│   ├── views.py                                   # Admin login, dashboard stats, user activation/blocking, history clear
│   └── migrations/
│       ├── __init__.py
│       └── 0001_initial.py                        # Initial AdminModel migration
│
├── users/                                         # Patient/clinician portal Django app
│   ├── __init__.py
│   ├── admin.py                                   # Django admin registration
│   ├── apps.py                                    # App config
│   ├── forms.py                                   # UserRegistrationForm (validators + PBKDF2 password hashing)
│   ├── model_registry.py                          # Optional local/HF artifact helper (lazy joblib/hf_hub_download)
│   ├── models.py                                  # UserRegistrationModel, PredictionHistoryModel & InferenceLog
│   ├── monitoring.py                              # Pure-Python model performance, latency & PSI drift engine
│   ├── tests.py                                   # Route, auth/password-hashing, /save_prediction/, monitoring & PDF tests
│   ├── views.py                                   # Auth, prediction/training/analytics/monitoring views & PDF report
│   └── migrations/
│       ├── __init__.py
│       ├── 0001_initial.py                        # Initial UserRegistrationModel migration
│       ├── 0002_predictionhistorymodel.py         # PredictionHistoryModel migration
│       ├── 0003_alter_predictionhistorymodel_result_and_more.py
│       ├── 0004_predictionhistorymodel_model_version.py
│       └── 0005_inferencelog.py
│
├── hf_space/                                      # Hugging Face Gradio + FastAPI ML/XAI inference Space
│   ├── README.md                                  # Hugging Face Space metadata (sdk: gradio, python_version: 3.12)
│   ├── Dockerfile                                 # Optional standalone Docker build file (port 7860)
│   ├── requirements.txt                           # ML/XAI dependencies (FastAPI, scikit-learn, xgboost-cpu, shap, lime)
│   ├── app.py                                     # FastAPI endpoints (/health, /predict, /analytics, /train) + Gradio UI
│   ├── background_200.csv                         # 200-row sample used as SHAP & LIME background distribution
│   └── metadata.json                              # Active model version, dataset SHA-256, accuracy, and F1 metrics
│
├── assets/
│   ├── static/                                    # Frontend static assets (served via /static/ & collectstatic)
│   │   ├── css/
│   │   │   ├── formstyles.css
│   │   │   ├── mobile.css
│   │   │   └── style.css
│   │   ├── img/                                   # UI & hero illustrations
│   │   │   ├── anaemia.webp
│   │   │   ├── hero.png
│   │   │   ├── machine_learning.png
│   │   │   ├── ml3.png
│   │   │   ├── ml4.png
│   │   │   ├── mono.webp
│   │   │   └── peddanna.png
│   │   ├── js/
│   │   │   └── main.js
│   │   ├── lib/                                   # Third-party frontend vendor libraries
│   │   │   ├── animate/                           # animate.css / animate.min.css
│   │   │   ├── easing/                            # easing.js / easing.min.js
│   │   │   ├── isotope/                           # isotope.pkgd.js / isotope.pkgd.min.js
│   │   │   ├── lightbox/                          # lightbox CSS, JS, images, links.php
│   │   │   └── owlcarousel/                       # owl.carousel CSS, JS, assets, LICENSE
│   │   └── mail/                                  # Contact form scripts (contact.js, contact.php, jqBootstrapValidation)
│   └── templates/                                 # Django HTML templates
│       ├── base.html                              # Public layout base template
│       ├── index.html                             # Landing page
│       ├── monitoring.html                        # Model performance, metrics & PSI drift dashboard (/monitoring/)
│       ├── pipeline.html                          # Live MLOps pipeline status page (/pipeline/)
│       ├── AdminLogin.html                        # Admin login page
│       ├── UserLogin.html                         # User login page
│       ├── UserRegistrations.html                 # User sign-up page
│       ├── admins/
│       │   ├── adminbase.html                     # Admin dashboard base layout
│       │   ├── AdminHome.html                     # Admin metrics & recent predictions feed
│       │   └── viewregisterusers.html             # Registered user approval/management table
│       └── users/
│           ├── userbase.html                      # User dashboard base layout
│           ├── UserHomePage.html                  # User home dashboard
│           ├── prediction.html                    # Browser fetch() -> HF /predict + SHAP/LIME tabs + /save_prediction/
│           ├── training.html                      # Browser fetch() -> HF /train benchmark table
│           ├── analytics.html                     # Browser fetch() -> HF /analytics dataset charts
│           ├── history.html                       # User prediction history list & PDF download links
│           ├── prediction_history.html            # Alternate prediction history template
│           └── viewdataset.html                   # Dataset viewer template
│
├── media/
│   ├── anemia_balanced_100000.csv                 # 100,000-row balanced clinical dataset (tracked in Git)
│   ├── anemia_model.pkl                           # Trained VotingClassifier (RF + XGBoost) artifact (gitignored)
│   ├── anemia_scaler.pkl                          # Fitted StandardScaler artifact (gitignored)
│   └── metadata.json                              # Local model version & evaluation metrics (gitignored/syncable)
│
├── scripts/
│   └── push_to_hf.py                              # Uploads hf_space/ code, model artifacts & dataset to Hugging Face
│
└── logs/
    └── app.log                                    # Django application audit log file (gitignored)
```

---

## Runtime Architecture Summary

| Layer | Host | Responsibility |
| --- | --- | --- |
| **Web Portal & Auth** | PythonAnywhere (`anie1234.pythonanywhere.com`) | Django UI, user registration/activation, admin panel, SQLite prediction history, ReportLab PDF export, `/health/` |
| **ML & XAI API** | Hugging Face Space (`Akhya/anemia_prediction`) | FastAPI + Gradio serving `/predict` (Hybrid RF + XGBoost + SHAP/LIME plots), `/analytics`, `/train`, `/health` |
| **CI/CD** | GitHub Actions | Runs `python manage.py check` and `python manage.py test` on every push/PR to `main` |
