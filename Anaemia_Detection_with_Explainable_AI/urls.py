"""project8 URL Configuration

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/2.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from Anaemia_Detection_with_Explainable_AI import views as mainView
from admins import views as admins
from users import views as usr

urlpatterns = [
    path('admin/', admin.site.urls),
    path("index/", mainView.index, name="index"),
    path("", mainView.index, name="index"),
    path("health/", mainView.health_check, name="health_check"),
    path("pipeline/", mainView.pipeline, name="pipeline"),
    path("AdminLogin/", mainView.AdminLogin, name="AdminLogin"),
    path("UserLogin/", mainView.UserLogin, name="UserLogin"),
    path("UserRegister/", mainView.UserRegister, name="UserRegister"),

    # Admin views
    path("AdminHome/", admins.AdminHome, name="AdminHome"),
    path("AdminLoginCheck/", admins.AdminLoginCheck, name="AdminLoginCheck"),
    path('RegisterUsersView/', admins.RegisterUsersView, name='RegisterUsersView'),
    path('ManageUserAction/', admins.ManageUserAction, name='ManageUserAction'),
    path('ClearHistory/', admins.ClearHistory, name='ClearHistory'),

    # User Views
    path("UserRegisterActions/", usr.UserRegisterActions, name="UserRegisterActions"),
    path("UserLoginCheck/", usr.UserLoginCheck, name="UserLoginCheck"),
    path("UserHome/", usr.UserHome, name="UserHome"),
    path("training/", usr.training, name="training"),
    path("prediction/", usr.prediction, name="prediction"),
    path("save_prediction/", usr.save_prediction, name="save_prediction"),
    path("prediction_history/", usr.prediction_history, name="prediction_history"),
    path("visual_analytics/", usr.visual_analytics, name="visual_analytics"),
    path("monitoring/", usr.monitoring_dashboard, name="monitoring"),
    path("monitoring/api/", usr.monitoring_api, name="monitoring_api"),
    path("download_report/<int:history_id>/", usr.download_report, name="download_report"),
]

# Serve media files in development
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

