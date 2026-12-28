---
title: Anemia Prediction
emoji: 🩺
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# Anaemia Detection with Explainable AI — Inference Space

Gradio + FastAPI backend serving:
- `GET /health` — Health & model readiness check
- `POST /predict` — Hybrid (`RandomForest` + `XGBoost`) prediction with SHAP and LIME base64 plots
- `GET /analytics` — Dataset exploratory charts
- `POST /train` — Algorithm comparison benchmark
