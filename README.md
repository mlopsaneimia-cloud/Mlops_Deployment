# Anaemia Detection with Explainable AI (MLOps Ready)

Split-architecture clinical decision support application:
- **Hugging Face Gradio + FastAPI Space (`hf_space/`)** — runs the Hybrid ML ensemble (`RandomForestClassifier` + `XGBClassifier`), **SHAP** and **LIME** explainability plots, dataset analytics, and model benchmarking.
- **Lightweight Django Web App on PythonAnywhere** — serves the UI, authentication, prediction history (`db.sqlite3`), PDF clinical reports (`reportlab`), and `/health/` monitoring using only 3 lightweight packages (`Django`, `python-dotenv`, `reportlab`) well under PythonAnywhere's 512 MB free disk quota.

---

## Architecture Overview

1. **Hugging Face Space (`Akhya/anemia_prediction`)** — hosts [`hf_space/app.py`](hf_space/app.py), `anemia_model.pkl` (~69 MB), `anemia_scaler.pkl`, `background_200.csv`, and `anemia_balanced_100000.csv`. Exposes CORS-enabled JSON endpoints (`/health`, `/predict`, `/analytics`, `/train`) alongside a Gradio interface at `https://akhya-anemia-prediction.hf.space`.
2. **Browser `fetch()` + Django History** — on the Prediction, Analytics, and Training pages, the browser calls the Hugging Face Space API directly (bypassing PythonAnywhere's free-tier outbound allowlist and keeping heavy ML packages off PythonAnywhere), renders predictions and base64 SHAP/LIME charts, and POSTs the summary to Django (`/save_prediction/`) to store history and generate PDF reports.
3. **GitHub CI/CD ([`.github/workflows/ci_cd.yml`](.github/workflows/ci_cd.yml))** — runs Django system checks and tests on push/PR to `main` and optionally reloads PythonAnywhere.

---

## Step 1: Push the Inference Space to Hugging Face (`Akhya/anemia_prediction`)

From your local machine (with `huggingface_hub` and `python-dotenv` installed):

```bash
pip install huggingface_hub python-dotenv
python scripts/push_to_hf.py --repo-id Akhya/anemia_prediction --token hf_YOUR_WRITE_TOKEN
```

This uploads [`hf_space/README.md`](hf_space/README.md) (`sdk: gradio`, `app_file: app.py`), [`hf_space/requirements.txt`](hf_space/requirements.txt), [`hf_space/app.py`](hf_space/app.py), [`hf_space/background_200.csv`](hf_space/background_200.csv), `media/anemia_model.pkl`, `media/anemia_scaler.pkl`, and `media/anemia_balanced_100000.csv`.

Wait ~2–3 minutes for the Space to build, then verify:
`https://akhya-anemia-prediction.hf.space/health`

---

## Step 2: Push Code to GitHub

```bash
git status
git add .
git commit -m "Configure Gradio + FastAPI Space at Akhya/anemia_prediction"
git push origin main
```

---

## Step 3: Deploy Lightweight Django on PythonAnywhere (`Anie1234`)

1. Open a **$ Bash** console in PythonAnywhere (account `Anie1234`) and clone/pull your GitHub repo:
   ```bash
   git clone https://github.com/mlopsaneimia-cloud/Mlops_Deployment.git
   cd Mlops_Deployment
   ```
   *(If already cloned, run `git pull origin main`.)*

2. Create a clean virtual environment and install the 3 lightweight dependencies:
   ```bash
   mkvirtualenv anaemia-env --python=/usr/bin/python3.10
   pip install --no-cache-dir -r requirements.txt
   ```

3. Create `.env` from [`.env.example`](.env.example):
   ```bash
   SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(50))")
   cat <<EOF > .env
   DJANGO_SECRET_KEY=$SECRET
   DJANGO_DEBUG=False
   DJANGO_ALLOWED_HOSTS=anie1234.pythonanywhere.com
   DJANGO_CSRF_TRUSTED_ORIGINS=https://anie1234.pythonanywhere.com
   HF_API_URL=https://akhya-anemia-prediction.hf.space
   EOF
   ```

4. Initialize the database, admin user, and static files:
   ```bash
   python manage.py migrate
   ADMIN_PASSWORD="YourStrongAdminPassword" python create_admin.py
   python manage.py collectstatic --noinput
   ```

5. Configure the **Web** tab in PythonAnywhere:
   - **Source code**: `/home/Anie1234/Mlops_Deployment`
   - **Python version**: `3.10`
   - **Virtualenv**: `/home/Anie1234/.virtualenvs/anaemia-env`
   - **Static files**:
     - URL `/static/` -> `/home/Anie1234/Mlops_Deployment/staticfiles`
     - URL `/media/` -> `/home/Anie1234/Mlops_Deployment/media`
   - **WSGI configuration file** (`/var/www/anie1234_pythonanywhere_com_wsgi.py`):
     ```python
     import os
     import sys

     path = '/home/Anie1234/Mlops_Deployment'
     if path not in sys.path:
         sys.path.insert(0, path)

     os.environ['DJANGO_SETTINGS_MODULE'] = 'Anaemia_Detection_with_Explainable_AI.settings'

     from django.core.wsgi import get_wsgi_application
     application = get_wsgi_application()
     ```
   - Click **Reload**.

6. **Configure UptimeRobot Monitoring**:
   - Monitor 1 (PythonAnywhere): `https://anie1234.pythonanywhere.com/health/` (every **5 minutes**).
   - Monitor 2 (Hugging Face Space): `https://akhya-anaemia-prediction.hf.space/health` (every **5 minutes**, so the HF Space never goes to sleep).

---

## Local Development

```bash
python manage.py migrate
python create_admin.py
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.
