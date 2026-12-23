# Anaemia Detection with Explainable AI (MLOps Ready)

Django-based clinical decision support application powered by a Hybrid ML ensemble (`RandomForestClassifier` + `XGBClassifier`), **SHAP** and **LIME** explainability visualizations, **Hugging Face Hub** model artifact hosting, **GitHub** CI/CD, and **PythonAnywhere** deployment.

---

## Architecture Overview

1. **GitHub Repository** — stores Django source code, templates, static assets, `media/anemia_balanced_100000.csv`, CI workflow (`.github/workflows/ci_cd.yml`), and `.gitignore` (excludes `media/*.pkl`, `db.sqlite3`, `.env`, `logs/`).
2. **Hugging Face Model Hub (Client Account)** — hosts the large trained artifacts (`media/anemia_model.pkl` ~69 MB and `media/anemia_scaler.pkl`). On startup/first prediction, [`users/model_registry.py`](users/model_registry.py) automatically downloads them if they are not already present in `media/`.
3. **PythonAnywhere Web App** — clones the GitHub repo, pulls the model from Hugging Face Hub using `HF_REPO_ID` (and `HF_TOKEN` if private), runs Django via WSGI, and logs audit events to `logs/app.log`.

---

## Step 1: Push the Trained Model to the Client's Hugging Face Account

`media/anemia_model.pkl` (~69 MB) is excluded from Git by `.gitignore` so GitHub stays fast and clean. Upload it to the client's Hugging Face account first:

1. Log in to the client's **Hugging Face** account: https://huggingface.co
2. Go to **Settings -> Access Tokens -> Create new token** with **Write** permission and copy the token (`hf_...`).
3. Create a public Space or Model repository (configured repo: `Anei123/MLOPS_BEST_MODEL_ANIEMIA`, type `space`), or let the script create it automatically.
4. From the project root folder, run:

```bash
python scripts/push_to_hf.py --repo-id Anei123/MLOPS_BEST_MODEL_ANIEMIA --repo-type space --token hf_YOUR_WRITE_TOKEN
```

If you want the repository to be **private**, add `--private`:

```bash
python scripts/push_to_hf.py --repo-id Anei123/MLOPS_BEST_MODEL_ANIEMIA --repo-type space --token hf_YOUR_WRITE_TOKEN --private
```

Verify at `https://huggingface.co/spaces/Anei123/MLOPS_BEST_MODEL_ANIEMIA` (Files tab) that `anemia_model.pkl` and `anemia_scaler.pkl` are uploaded.

---

## Step 2: Connect & Push Code to GitHub

1. Create an empty repository on GitHub (do **not** initialize with README/gitignore if pushing fresh, or see the pull note below).
2. From the project root folder, run:

```bash
# 1. Initialize Git
git init

# 2. Verify .gitignore is active (media/*.pkl, db.sqlite3, .env must NOT show up)
git status

# 3. Stage & commit
git add .
git commit -m "Initial MLOps setup: Django + XAI + Hugging Face + PythonAnywhere"

# 4. Set main branch & connect remote (replace with your GitHub repo URL)
git branch -M main
git remote add origin https://github.com/mlopsaneimia-cloud/Mlops_Deployment.git

# 5. Push to GitHub
git push -u origin main
```

> **Note:** If you already created a README or license on GitHub when creating the repo, run:
> ```bash
> git pull origin main --allow-unrelated-histories
> git push -u origin main
> ```

### Pushing Future Updates

```bash
git status
git add .
git commit -m "Describe your update"
git push origin main
```

---

## Step 3: Deploy on PythonAnywhere

1. Open a **Bash console** in PythonAnywhere and clone your GitHub repo:
   ```bash
   git clone https://github.com/mlopsaneimia-cloud/Mlops_Deployment.git
   cd Mlops_Deployment
   ```

2. Create a virtual environment and install the lean dependencies:
   ```bash
   mkvirtualenv anaemia-env --python=/usr/bin/python3.10
   pip install -r requirements.txt
   ```

3. Create `.env` from `.env.example` and fill in your values:
   ```bash
   cp .env.example .env
   nano .env
   ```
   Example `.env`:
   ```env
   DJANGO_SECRET_KEY=generate-a-long-random-secret-key
   DJANGO_DEBUG=False
   DJANGO_ALLOWED_HOSTS=anei1234.pythonanywhere.com
   DJANGO_CSRF_TRUSTED_ORIGINS=https://anei1234.pythonanywhere.com
   HF_REPO_ID=Anei123/MLOPS_BEST_MODEL_ANIEMIA
   HF_REPO_TYPE=space
   HF_TOKEN=
   ```
   *(Set `HF_TOKEN` only if the Hugging Face repository is private; use a **Read** token on the server.)*

4. Initialize the database, admin user, static files, and pre-fetch the model from Hugging Face:
   ```bash
   python manage.py migrate
   ADMIN_PASSWORD="YourStrongAdminPassword" python create_admin.py
   python manage.py collectstatic --noinput
   python -c "import os, django; os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Anaemia_Detection_with_Explainable_AI.settings'); django.setup(); from users.model_registry import ensure_model_artifacts; print(ensure_model_artifacts())"
   ```

5. Configure the **Web** tab in PythonAnywhere:
   - **Virtualenv**: `/home/anei1234/.virtualenvs/anaemia-env`
   - **Static files**:
     - URL `/static/` -> `/home/anei1234/Mlops_Deployment/staticfiles`
     - URL `/media/` -> `/home/anei1234/Mlops_Deployment/media`
   - **WSGI configuration file** (edit it in the Web tab):
     ```python
     import os
     import sys

     path = '/home/anei1234/Mlops_Deployment'
     if path not in sys.path:
         sys.path.insert(0, path)

     os.environ['DJANGO_SETTINGS_MODULE'] = 'Anaemia_Detection_with_Explainable_AI.settings'

     from django.core.wsgi import get_wsgi_application
     application = get_wsgi_application()
     ```
   - Click **Reload** on the Web tab.

6. **Configure UptimeRobot Monitoring**:
   - In **UptimeRobot**, create an **HTTP(s)** monitor pointing to:
     `https://anei1234.pythonanywhere.com/health/`
   - Set interval to **5 minutes** so your live PythonAnywhere app stays monitored and responsive. *(Note: Hugging Face Model repositories store `.pkl` files statically and never sleep; only web apps/Spaces need UptimeRobot pings.)*

7. *(Optional)* Enable automatic PythonAnywhere reload from GitHub Actions (`.github/workflows/ci_cd.yml`):
   - In GitHub **Settings -> Secrets and variables -> Actions**:
     - **Variables**: `PA_USERNAME` = `anei1234`, `PA_DOMAIN` = `anei1234.pythonanywhere.com`
     - **Secret**: `PA_API_TOKEN` = your PythonAnywhere API token (from **Account -> API token**).
   - After pushing updates to GitHub, pull on PythonAnywhere (`git pull origin main`) or add a scheduled/hook pull; CI will run `manage.py check` & `manage.py test` and reload the web app.

---

## Local Development

```bash
python manage.py migrate
python create_admin.py
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.
