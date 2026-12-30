import os
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from users.forms import UserRegistrationForm


def index(request):
    return render(request, 'index.html', {})


def health_check(request):
    """Lightweight health endpoint for UptimeRobot / deployment monitoring."""
    model_exists = os.path.exists(os.path.join(settings.MEDIA_ROOT, "anemia_model.pkl"))
    scaler_exists = os.path.exists(os.path.join(settings.MEDIA_ROOT, "anemia_scaler.pkl"))
    return JsonResponse({
        "status": "ok",
        "model_ready": model_exists and scaler_exists,
    })


def pipeline(request):
    """Render the live MLOps pipeline status page."""
    return render(
        request,
        "pipeline.html",
        {
            "hf_url": settings.HF_API_URL,
            "repo": "mlopsaneimia-cloud/Mlops_Deployment",
        },
    )

def AdminLogin(request):
    return render(request, 'AdminLogin.html', {})

def UserLogin(request):
    return render(request, 'UserLogin.html', {})


def UserRegister(request):
    form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})