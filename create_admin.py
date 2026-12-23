"""
Script to create an admin user for the Genetic Disorder Prediction System
Run this script once to create the default admin account
"""

import os
import sys
import django

# Setup Django environment
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault(
    'DJANGO_SETTINGS_MODULE',
    'Anaemia_Detection_with_Explainable_AI.settings'
)

django.setup()

from admins.models import AdminModel
from django.contrib.auth.hashers import make_password


def create_admin():
    """Create default admin user"""

    try:

        # Delete old admin if exists
        AdminModel.objects.filter(username='admin').delete()

        # Create new admin with hashed password (override via ADMIN_PASSWORD env var in production)
        admin_password = os.environ.get('ADMIN_PASSWORD', 'admin')
        admin_email = os.environ.get('ADMIN_EMAIL', 'mlopsaneimia@gmail.com')
        admin = AdminModel.objects.create(
            username='admin',
            password=make_password(admin_password),
            email=admin_email,
        )

        print("\nSUCCESS: Admin created successfully!")
        print("Username: admin")
        print("Email:", admin.email)

    except Exception as e:
        print("ERROR:", e)


if __name__ == '__main__':
    create_admin()