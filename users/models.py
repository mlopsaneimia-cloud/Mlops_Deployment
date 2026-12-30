from django.db import models

# Create your models here.
class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=50)
    loginid = models.CharField(max_length=20, unique=True)
    password = models.CharField(max_length=100)
    mobile = models.CharField(max_length=10)
    email = models.EmailField(unique=True)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=200)
    city = models.CharField(max_length=50)
    state = models.CharField(max_length=50)
    status = models.CharField(max_length=20, default="waiting")

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = 'UserRegistrations'

class PredictionHistoryModel(models.Model):
    user = models.ForeignKey(UserRegistrationModel, on_delete=models.CASCADE)
    gender = models.FloatField()  # 1 for Male, 0 for Female
    hemoglobin = models.FloatField()
    mch = models.FloatField()
    mchc = models.FloatField()
    mcv = models.FloatField()
    result = models.CharField(max_length=50)
    confidence = models.FloatField()
    risk_level = models.CharField(max_length=20)
    model_version = models.CharField(max_length=32, default="v1.0.0")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.name} - {self.result} - {self.created_at}"


class InferenceLog(models.Model):
    """Stores every live inference (authenticated or guest) for performance and drift monitoring."""

    gender = models.FloatField()
    hemoglobin = models.FloatField()
    mch = models.FloatField()
    mchc = models.FloatField()
    mcv = models.FloatField()
    result = models.CharField(max_length=50)
    confidence = models.FloatField()
    risk_level = models.CharField(max_length=20)
    model_version = models.CharField(max_length=32, default="v1.0.0")
    latency_ms = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.model_version} - {self.result} ({self.confidence}%)"