---
title: Anaemia Detection XAI API
emoji: 🩺
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Anaemia Detection with Explainable AI — Inference Space

FastAPI backend serving:
- `GET /health` — Health & model readiness check
- `POST /predict` — Hybrid (`RandomForest` + `XGBoost`) prediction with SHAP and LIME base64 plots
- `GET /analytics` — Dataset exploratory charts
- `POST /train` — Algorithm comparison benchmark
