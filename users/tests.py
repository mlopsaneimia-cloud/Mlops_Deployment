import json
import tempfile
from django.contrib.auth.hashers import make_password
from django.test import TestCase, override_settings
from django.urls import reverse

from users.model_registry import ensure_model_artifacts
from users.models import InferenceLog, PredictionHistoryModel, UserRegistrationModel


class CoreRoutesTests(TestCase):
    def test_public_pages_render_with_hf_api_url(self):
        with override_settings(HF_API_URL="https://example-space.hf.space"):
            for name in ("index", "UserLogin", "AdminLogin", "UserRegister"):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200, f"Route {name} failed")

            for name in ("prediction", "training", "visual_analytics", "pipeline"):
                response = self.client.get(reverse(name))
                self.assertEqual(response.status_code, 200, f"Route {name} failed")
                self.assertIn("https://example-space.hf.space", response.content.decode("utf-8"))

            pipeline_html = self.client.get(reverse("pipeline")).content.decode("utf-8")
            self.assertIn("mlopsaneimia-cloud/Mlops_Deployment", pipeline_html)

    def test_health_check_endpoint(self):
        response = self.client.get(reverse("health_check"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json().get("status"), "ok")


class ModelRegistryTests(TestCase):
    def test_missing_artifacts_without_hf_repo_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with override_settings(MEDIA_ROOT=tmpdir, HF_REPO_ID=""):
                with self.assertRaises(FileNotFoundError):
                    ensure_model_artifacts()


class SavePredictionAndReportTests(TestCase):
    def setUp(self):
        self.user = UserRegistrationModel.objects.create(
            name="Test Patient",
            loginid="testpatient",
            password=make_password("Secret123!"),
            mobile="9876543210",
            email="patient@example.com",
            locality="City",
            address="123 Main St",
            city="City",
            state="State",
            status="activated",
        )

    def test_save_prediction_logged_in_and_pdf_report(self):
        session = self.client.session
        session["id"] = self.user.id
        session.save()

        payload = {
            "inputs": {
                "Gender": 0.0,
                "Hemoglobin": 9.2,
                "MCH": 22.5,
                "MCHC": 29.5,
                "MCV": 73.0,
            },
            "result": "Anaemia Detected",
            "confidence": 96.5,
            "risk_level": "High Risk",
            "model_version": "v1.2.3",
        }
        response = self.client.post(
            reverse("save_prediction"),
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        history_id = response.json().get("history_id")
        self.assertIsNotNone(history_id)

        record = PredictionHistoryModel.objects.get(id=history_id)
        self.assertEqual(record.user_id, self.user.id)
        self.assertEqual(record.result, "Anaemia Detected")
        self.assertEqual(record.model_version, "v1.2.3")

        pdf_resp = self.client.get(reverse("download_report", args=[history_id]))
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp["Content-Type"], "application/pdf")
        self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))

    def test_save_prediction_anonymous_returns_null_history_id(self):
        payload = {
            "inputs": {
                "Gender": 1.0,
                "Hemoglobin": 14.5,
                "MCH": 28.0,
                "MCHC": 33.0,
                "MCV": 86.0,
            },
            "result": "No Anaemia Detected",
            "confidence": 98.0,
            "risk_level": "Low Risk",
        }
        response = self.client.post(
            reverse("save_prediction"),
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json().get("history_id"))
        self.assertEqual(PredictionHistoryModel.objects.count(), 0)


class UserAuthFlowTests(TestCase):
    def test_registration_hashes_password_and_activated_user_logs_in(self):
        resp = self.client.post(
            reverse("UserRegisterActions"),
            {
                "name": "Alice Smith",
                "loginid": "alice_01",
                "password": "Password1!",
                "mobile": "9876543210",
                "email": "alice@example.com",
                "locality": "Downtown",
                "address": "123 Main Street",
                "city": "Metropolis",
                "state": "State",
            },
        )
        self.assertEqual(resp.status_code, 200)
        user = UserRegistrationModel.objects.get(loginid="alice_01")
        self.assertNotEqual(user.password, "Password1!")
        self.assertTrue(user.password.startswith("pbkdf2_"))

        user.status = "activated"
        user.save()

        login_resp = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "alice_01", "pswd": "Password1!"},
        )
        self.assertRedirects(login_resp, reverse("UserHome"))

    def test_legacy_plaintext_user_upgrades_and_logs_in(self):
        user = UserRegistrationModel.objects.create(
            name="Legacy User",
            loginid="legacy_01",
            password="Password1!",
            mobile="9876543211",
            email="legacy@example.com",
            locality="Downtown",
            address="123 Main Street",
            city="Metropolis",
            state="State",
            status="activated",
        )
        login_resp = self.client.post(
            reverse("UserLoginCheck"),
            {"loginid": "legacy_01", "pswd": "Password1!"},
        )
        self.assertRedirects(login_resp, reverse("UserHome"))
        user.refresh_from_db()
        self.assertTrue(user.password.startswith("pbkdf2_"))


class MonitoringTests(TestCase):
    def test_monitoring_dashboard_and_api_render(self):
        with override_settings(HF_API_URL="https://example-space.hf.space"):
            html_resp = self.client.get(reverse("monitoring"))
            self.assertEqual(html_resp.status_code, 200)
            html = html_resp.content.decode("utf-8")
            self.assertIn("Model Monitoring", html)
            self.assertIn("Evidently AI Drift Report", html)
            self.assertIn("https://example-space.hf.space", html)

        api_resp = self.client.get(reverse("monitoring_api"))
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.json()
        self.assertEqual(data["model"]["version"], "v1.0.0")
        self.assertEqual(data["drift"]["overall_status"], "Insufficient Data")

    def test_monitoring_tracks_latency_and_detects_drift(self):
        for _ in range(6):
            self.client.post(
                reverse("save_prediction"),
                data=json.dumps(
                    {
                        "inputs": {
                            "Gender": 0.0,
                            "Hemoglobin": 6.2,
                            "MCH": 14.5,
                            "MCHC": 25.0,
                            "MCV": 63.0,
                        },
                        "result": "Anaemia Detected",
                        "confidence": 99.0,
                        "risk_level": "High Risk",
                        "model_version": "v1.0.0",
                        "latency_ms": 145.5,
                    }
                ),
                content_type="application/json",
            )

        self.assertEqual(InferenceLog.objects.count(), 6)
        data = self.client.get(reverse("monitoring_api")).json()
        self.assertEqual(data["traffic"]["total_predictions"], 6)
        self.assertEqual(data["traffic"]["avg_latency_ms"], 145.5)
        self.assertEqual(data["drift"]["overall_status"], "Significant Drift")
        self.assertGreaterEqual(data["drift"]["max_psi"], 0.25)
