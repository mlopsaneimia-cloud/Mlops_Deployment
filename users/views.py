from django.shortcuts import render, HttpResponse
import numpy as np
import pandas as pd
import os
import joblib
import logging
import time
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import inch
from django.conf import settings
from django.contrib import messages
from django.contrib.auth.hashers import check_password
from .forms import UserRegistrationForm
from .models import UserRegistrationModel, PredictionHistoryModel
from .model_registry import load_model_and_scaler

logger = logging.getLogger("users")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

# Create your views here.
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid)
            if check_password(pswd, check.password):
                if check.status == "activated":
                    request.session['id'] = check.id
                    request.session['loggeduser'] = check.name
                    request.session['loginid'] = loginid
                    request.session['email'] = check.email
                    return render(request, 'users/UserHomePage.html', {})
                elif check.status == "blocked":
                    messages.error(request, 'Your account has been BLOCKED by the administrator.')
                elif check.status == "deactivated":
                    messages.warning(request, 'Your account is currently DEACTIVATED.')
                else:
                    messages.info(request, 'Your account is pending activation.')
                return render(request, 'UserLogin.html')
            else:
                messages.error(request, 'Invalid Login ID or Password')
        except Exception as e:
            messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})

def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

def training(request):
    path = os.path.join(settings.BASE_DIR, "media", "anemia_balanced_100000.csv")
    if not os.path.exists(path):
        return render(request, "users/training.html", {"error": "Dataset not found."})
        
    data = pd.read_csv(path).dropna()
    y = data["Anemia"]
    X = data.drop("Anemia", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = []
    for name, model in models.items():
        start = time.time()
        model.fit(X_train_scaled, y_train)
        results.append({
            "model_name": name,
            "accuracy": round(accuracy_score(y_test, model.predict(X_test_scaled)) * 100, 2),
            "precision": round(precision_score(y_test, model.predict(X_test_scaled)) * 100, 2),
            "recall": round(recall_score(y_test, model.predict(X_test_scaled)) * 100, 2),
            "f1": round(f1_score(y_test, model.predict(X_test_scaled)) * 100, 2),
            "train_time": round(time.time() - start, 4)
        })

    hybrid = VotingClassifier(estimators=[('rf', models["Random Forest"]), ('xgb', models["XGBoost"])], voting='soft')
    start = time.time()
    hybrid.fit(X_train_scaled, y_train)
    y_pred = hybrid.predict(X_test_scaled)
    
    hybrid_res = {
        "model_name": "Hybrid (RF + XGB)",
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred) * 100, 2),
        "recall": round(recall_score(y_test, y_pred) * 100, 2),
        "f1": round(f1_score(y_test, y_pred) * 100, 2),
        "train_time": round(time.time() - start, 4)
    }
    results.append(hybrid_res)

    joblib.dump(hybrid, os.path.join(settings.BASE_DIR, "media", "anemia_model.pkl"))
    joblib.dump(scaler, os.path.join(settings.BASE_DIR, "media", "anemia_scaler.pkl"))
    logger.info("Training completed. Hybrid accuracy=%s%%", hybrid_res["accuracy"])

    return render(request, "users/training.html", {"results": results, "hybrid_accuracy": hybrid_res["accuracy"], "message": "Hybrid Model trained successfully ✅"})

def prediction(request):
    if request.method == "POST":
        try:
            dataset_path = os.path.join(settings.BASE_DIR, "media", "anemia_balanced_100000.csv")
            model, scaler = load_model_and_scaler()

            inputs = {k: float(request.POST.get(k)) for k in ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]}
            input_df = pd.DataFrame([inputs])
            input_scaled = scaler.transform(input_df)

            pred_val = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0]
            confidence = round(np.max(prob) * 100, 2)
            result = "Anaemia Detected" if pred_val == 1 else "No Anaemia Detected"
            
            risk = "Low Risk"
            if pred_val == 1:
                risk = "High Risk" if (inputs["Gender"] == 0 and inputs["Hemoglobin"] < 10) or (inputs["Gender"] == 1 and inputs["Hemoglobin"] < 11) else "Medium Risk"

            xai = {}
            df_clean = pd.read_csv(dataset_path).dropna()
            feature_cols = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
            display_names = ["Gender", "Hb", "MCH", "MCHC", "MCV"]
            df_lime_bg = df_clean.sample(min(200, len(df_clean)), random_state=42)
            lime_bg_scaled = scaler.transform(df_lime_bg[feature_cols])
            shap_bg_scaled = lime_bg_scaled[:15]

            # SHAP
            try:
                explainer = shap.KernelExplainer(model.predict_proba, shap_bg_scaled)
                shap_vals = explainer.shap_values(input_scaled)
                if isinstance(shap_vals, list):
                    vals = np.asarray(shap_vals[1][0], dtype=float)
                elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                    vals = np.asarray(shap_vals[0, :, 1], dtype=float)
                else:
                    vals = np.asarray(shap_vals[0], dtype=float)

                fig, ax = plt.subplots(figsize=(8, 4))
                bar_colors = ['red' if x > 0 else 'green' for x in vals]
                ax.barh(display_names, vals, color=bar_colors)
                ax.axvline(0, color='gray', linewidth=0.8, linestyle='--')
                ax.set_title("Feature Impact (SHAP - Class: Anaemia)")
                ax.set_xlabel("SHAP Value (Impact on Model Output)")
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format='png')
                plt.close(fig)
                xai['shap_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
            except Exception as shap_err:
                logger.warning("SHAP generation failed: %s", shap_err)
                xai['shap_error'] = f"SHAP error: {shap_err}"

            # LIME
            try:
                lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                    lime_bg_scaled,
                    feature_names=display_names,
                    class_names=["No Anaemia", "Anaemia"],
                    mode='classification',
                    random_state=42,
                )
                exp = lime_explainer.explain_instance(input_scaled[0], model.predict_proba)
                fig = exp.as_pyplot_figure()
                fig.suptitle("Feature Contribution (LIME)")
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight')
                plt.close(fig)
                xai['lime_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
            except Exception as lime_err:
                logger.warning("LIME generation failed: %s", lime_err)
                xai['lime_error'] = f"LIME error: {lime_err}"

            history_id = None
            if request.session.get('id'):
                history_obj = PredictionHistoryModel.objects.create(user=UserRegistrationModel.objects.get(id=request.session['id']), gender=inputs["Gender"], hemoglobin=inputs["Hemoglobin"], mch=inputs["MCH"], mchc=inputs["MCHC"], mcv=inputs["MCV"], result=result, confidence=confidence, risk_level=risk)
                history_id = history_obj.id

            logger.info("Prediction=%s confidence=%s%% risk=%s", result, confidence, risk)
            return render(request, "users/prediction.html", {"result": result, "confidence": confidence, "risk_level": risk, "xai": xai, "inputs": inputs, "history_id": history_id})
        except Exception as e:
            logger.exception("Prediction failed")
            return render(request, "users/prediction.html", {"error": str(e)})
    return render(request, "users/prediction.html")

def prediction_history(request):
    user_id = request.session.get('id')
    if not user_id: return render(request, "UserLogin.html")
    history = PredictionHistoryModel.objects.filter(user_id=user_id).order_by('-created_at')
    return render(request, "users/history.html", {"history": history})

def visual_analytics(request):
    import seaborn as sns
    dataset_path = os.path.join(settings.BASE_DIR, "media", "anemia_balanced_100000.csv")
    if not os.path.exists(dataset_path): return render(request, "users/UserHomePage.html", {"error": "Dataset not found"})
    
    df = pd.read_csv(dataset_path).dropna()
    charts = {}
    
    # 1. Anaemia vs Non-Anaemia Count
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Anemia', data=df, palette='viridis')
    plt.title("Anaemia vs Non-Anaemia Distribution")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    charts['count_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # 2. Gender-wise Anaemia
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Gender', hue='Anemia', data=df, palette='magma')
    plt.title("Gender-wise Anaemia Distribution")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    charts['gender_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # 3. Hemoglobin Distribution
    plt.figure(figsize=(6, 4))
    sns.histplot(df['Hemoglobin'], kde=True, color='red')
    plt.title("Hemoglobin Level Distribution")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    charts['hb_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # 4. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title("Feature Correlation Heatmap")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    charts['corr_plot'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    return render(request, "users/analytics.html", {"charts": charts})

def download_report(request, history_id):
    try:
        item = PredictionHistoryModel.objects.get(id=history_id)
        buffer = io.BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        # Header
        p.setFillColor(colors.HexColor('#6366f1'))
        p.rect(0, height-1.2*inch, width, 1.2*inch, fill=True, stroke=False)
        p.setFillColor(colors.white)
        p.setFont('Helvetica-Bold', 24)
        p.drawString(1*inch, height-0.8*inch, 'Anaemia Detection Report')
        p.setFont('Helvetica', 10)
        p.drawString(1*inch, height-1*inch, 'AI-Powered Clinical Analysis Summary')

        # Patient Info
        p.setFillColor(colors.black)
        p.setFont('Helvetica-Bold', 14)
        p.drawString(1*inch, height-1.8*inch, 'Patient Information')
        p.setStrokeColor(colors.lightgrey)
        p.line(1*inch, height-1.9*inch, width-1*inch, height-1.9*inch)

        p.setFont('Helvetica', 12)
        y_pos = height-2.2*inch
        details = [
            ('Gender:', 'Male' if item.gender == 1 else 'Female'),
            ('Hemoglobin (Hb):', f'{item.hemoglobin} g/dL'),
            ('MCH:', f'{item.mch} pg'),
            ('MCHC:', f'{item.mchc} g/dL'),
            ('MCV:', f'{item.mcv} fL'),
            ('Prediction Date:', item.created_at.strftime('%Y-%m-%d %H:%M')),
        ]
        for label, val in details:
            p.setFont('Helvetica-Bold', 11)
            p.drawString(1.2*inch, y_pos, label)
            p.setFont('Helvetica', 11)
            p.drawString(3*inch, y_pos, val)
            y_pos -= 0.3*inch

        # Result
        p.setFillColor(colors.HexColor('#f8fafc'))
        p.rect(1*inch, y_pos-0.8*inch, width-2*inch, 0.7*inch, fill=True, stroke=False)
        p.setFillColor(colors.black)
        p.setFont('Helvetica-Bold', 16)
        p.drawString(1.5*inch, y_pos-0.4*inch, 'Diagnosis:')
        if 'Detected' in item.result:
            p.setFillColor(colors.red)
        else:
            p.setFillColor(colors.green)
        p.drawString(3*inch, y_pos-0.4*inch, item.result)

        p.setFillColor(colors.black)
        p.setFont('Helvetica', 12)
        p.drawString(1.5*inch, y_pos-0.65*inch, f'Confidence Level: {item.confidence}% | Risk Category: {item.risk_level}')

        # Footer
        p.setFont('Helvetica-Oblique', 9)
        p.setFillColor(colors.grey)
        p.drawString(1*inch, 0.5*inch, 'This is an AI-generated report. Please consult a doctor for final medical advice.')

        p.showPage()
        p.save()
        buffer.seek(0)
        return HttpResponse(buffer, content_type='application/pdf', headers={'Content-Disposition': f'attachment; filename="Anaemia_Report_{item.id}.pdf"'})
    except Exception as e:
        return HttpResponse(f'Error generating report: {str(e)}')