import io
import json
import logging

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.hashers import check_password, identify_hasher, make_password
from django.http import JsonResponse
from django.shortcuts import HttpResponse, redirect, render
from django.views.decorators.http import require_POST
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

from .forms import UserRegistrationForm
from .models import InferenceLog, PredictionHistoryModel, UserRegistrationModel
from .monitoring import compute_monitoring_report

logger = logging.getLogger("users")


def UserRegisterActions(request):
    if request.method == "POST":
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, "You have been successfully registered")
            form = UserRegistrationForm()
            return render(request, "UserRegistrations.html", {"form": form})
        else:
            messages.success(request, "Email or Mobile Already Existed")
    else:
        form = UserRegistrationForm()
    return render(request, "UserRegistrations.html", {"form": form})


def _verify_and_upgrade_password(user, raw_password):
    """Verify hashed password, or upgrade legacy plaintext passwords saved prior to hashing fix."""
    try:
        identify_hasher(user.password)
        return check_password(raw_password, user.password)
    except ValueError:
        if user.password == raw_password:
            user.password = make_password(raw_password)
            user.save(update_fields=["password"])
            return True
        return False


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get("loginid")
        pswd = request.POST.get("pswd")
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid)
            if _verify_and_upgrade_password(check, pswd):
                if check.status == "activated":
                    request.session["id"] = check.id
                    request.session["loggeduser"] = check.name
                    request.session["loginid"] = loginid
                    request.session["email"] = check.email
                    return redirect("UserHome")
                elif check.status == "blocked":
                    messages.error(request, "Your account has been BLOCKED by the administrator.")
                elif check.status == "deactivated":
                    messages.warning(request, "Your account is currently DEACTIVATED.")
                else:
                    messages.info(request, "Your account is pending activation.")
                return render(request, "UserLogin.html")
            else:
                messages.error(request, "Invalid Login ID or Password")
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, "Invalid Login ID or Password")
    return render(request, "UserLogin.html", {})


def UserHome(request):
    return render(request, "users/UserHomePage.html", {})


def training(request):
    return render(request, "users/training.html", {"hf_api_url": settings.HF_API_URL})


def prediction(request):
    return render(request, "users/prediction.html", {"hf_api_url": settings.HF_API_URL})


@require_POST
def save_prediction(request):
    """Persist a Hugging Face Space prediction result into Django history."""
    try:
        payload = json.loads(request.body.decode("utf-8"))
        inputs = payload.get("inputs", {})
        result = str(payload["result"])
        confidence = float(payload["confidence"])
        risk_level = str(payload["risk_level"])
        model_version = str(payload.get("model_version") or "v1.0.0")[:32]
        raw_latency = payload.get("latency_ms")
        latency_ms = float(raw_latency) if raw_latency is not None else None

        gender = float(inputs["Gender"])
        hemoglobin = float(inputs["Hemoglobin"])
        mch = float(inputs["MCH"])
        mchc = float(inputs["MCHC"])
        mcv = float(inputs["MCV"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return JsonResponse({"error": f"Invalid prediction payload: {exc}"}, status=400)

    InferenceLog.objects.create(
        gender=gender,
        hemoglobin=hemoglobin,
        mch=mch,
        mchc=mchc,
        mcv=mcv,
        result=result,
        confidence=confidence,
        risk_level=risk_level,
        model_version=model_version,
        latency_ms=latency_ms,
    )

    history_id = None
    user_id = request.session.get("id")
    if user_id:
        user = UserRegistrationModel.objects.filter(id=user_id).first()
        if user is not None:
            history_obj = PredictionHistoryModel.objects.create(
                user=user,
                gender=gender,
                hemoglobin=hemoglobin,
                mch=mch,
                mchc=mchc,
                mcv=mcv,
                result=result,
                confidence=confidence,
                risk_level=risk_level,
                model_version=model_version,
            )
            history_id = history_obj.id

    logger.info("Prediction saved=%s confidence=%s%% risk=%s version=%s", result, confidence, risk_level, model_version)
    return JsonResponse({"history_id": history_id})


def prediction_history(request):
    user_id = request.session.get("id")
    if not user_id:
        return render(request, "UserLogin.html")
    history = PredictionHistoryModel.objects.filter(user_id=user_id).order_by("-created_at")
    return render(request, "users/history.html", {"history": history})


def visual_analytics(request):
    return render(request, "users/analytics.html", {"hf_api_url": settings.HF_API_URL})


def monitoring_dashboard(request):
    report = compute_monitoring_report()
    return render(
        request,
        "monitoring.html",
        {
            "report": report,
            "hf_api_url": settings.HF_API_URL,
            "live_rows": report.get("live_rows", []),
        },
    )


def monitoring_api(request):
    return JsonResponse(compute_monitoring_report())


def download_report(request, history_id):
    try:
        item = PredictionHistoryModel.objects.get(id=history_id)
        buffer = io.BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        # Header
        p.setFillColor(colors.HexColor("#6366f1"))
        p.rect(0, height - 1.2 * inch, width, 1.2 * inch, fill=True, stroke=False)
        p.setFillColor(colors.white)
        p.setFont("Helvetica-Bold", 24)
        p.drawString(1 * inch, height - 0.8 * inch, "Anaemia Detection Report")
        p.setFont("Helvetica", 10)
        p.drawString(1 * inch, height - 1 * inch, "AI-Powered Clinical Analysis Summary")

        # Patient Info
        p.setFillColor(colors.black)
        p.setFont("Helvetica-Bold", 14)
        p.drawString(1 * inch, height - 1.8 * inch, "Patient Information")
        p.setStrokeColor(colors.lightgrey)
        p.line(1 * inch, height - 1.9 * inch, width - 1 * inch, height - 1.9 * inch)

        p.setFont("Helvetica", 12)
        y_pos = height - 2.2 * inch
        details = [
            ("Gender:", "Male" if item.gender == 1 else "Female"),
            ("Hemoglobin (Hb):", f"{item.hemoglobin} g/dL"),
            ("MCH:", f"{item.mch} pg"),
            ("MCHC:", f"{item.mchc} g/dL"),
            ("MCV:", f"{item.mcv} fL"),
            ("Model Version:", item.model_version),
            ("Prediction Date:", item.created_at.strftime("%Y-%m-%d %H:%M")),
        ]
        for label, val in details:
            p.setFont("Helvetica-Bold", 11)
            p.drawString(1.2 * inch, y_pos, label)
            p.setFont("Helvetica", 11)
            p.drawString(3 * inch, y_pos, val)
            y_pos -= 0.3 * inch

        # Result
        p.setFillColor(colors.HexColor("#f8fafc"))
        p.rect(1 * inch, y_pos - 0.8 * inch, width - 2 * inch, 0.7 * inch, fill=True, stroke=False)
        p.setFillColor(colors.black)
        p.setFont("Helvetica-Bold", 16)
        p.drawString(1.5 * inch, y_pos - 0.4 * inch, "Diagnosis:")
        if "Detected" in item.result:
            p.setFillColor(colors.red)
        else:
            p.setFillColor(colors.green)
        p.drawString(3 * inch, y_pos - 0.4 * inch, item.result)

        p.setFillColor(colors.black)
        p.setFont("Helvetica", 12)
        p.drawString(
            1.5 * inch,
            y_pos - 0.65 * inch,
            f"Confidence Level: {item.confidence}% | Risk Category: {item.risk_level}",
        )

        # Footer
        p.setFont("Helvetica-Oblique", 9)
        p.setFillColor(colors.grey)
        p.drawString(
            1 * inch,
            0.5 * inch,
            "This is an AI-generated report. Please consult a doctor for final medical advice.",
        )

        p.showPage()
        p.save()
        buffer.seek(0)
        return HttpResponse(
            buffer,
            content_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="Anaemia_Report_{item.id}.pdf"'},
        )
    except Exception as e:
        return HttpResponse(f"Error generating report: {str(e)}")
