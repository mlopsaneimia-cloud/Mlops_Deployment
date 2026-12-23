import tempfile
from unittest.mock import patch
from django.test import TestCase, override_settings
from django.urls import reverse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

from users.model_registry import ensure_model_artifacts


class CoreRoutesTests(TestCase):
    def test_public_pages_render(self):
        for name in ("index", "UserLogin", "AdminLogin", "UserRegister", "prediction"):
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, f"Route {name} failed")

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


class PredictionViewTests(TestCase):
    def test_prediction_post_generates_xai_plots(self):
        X = np.array(
            [
                [1.0, 15.0, 29.0, 33.0, 88.0],
                [0.0, 9.5, 22.0, 29.0, 72.0],
                [1.0, 14.2, 28.0, 32.5, 86.0],
                [0.0, 8.8, 21.0, 28.5, 70.0],
            ]
        )
        y = np.array([0, 1, 0, 1])
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(random_state=42).fit(scaler.transform(X), y)

        with patch("users.views.load_model_and_scaler", return_value=(clf, scaler)):
            response = self.client.post(
                reverse("prediction"),
                {
                    "Gender": "0",
                    "Hemoglobin": "9.2",
                    "MCH": "22.5",
                    "MCHC": "29.5",
                    "MCV": "73.0",
                },
            )

        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertIn("data:image/png;base64,", html)
        self.assertIn("SHAP Plot", html)
        self.assertIn("LIME Plot", html)
