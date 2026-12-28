import re
from django import forms
from django.contrib.auth.hashers import make_password
from django.core.validators import RegexValidator
from django.core.exceptions import ValidationError
from .models import UserRegistrationModel

class UserRegistrationForm(forms.ModelForm):
    name = forms.CharField(
        label='Full Name',
        min_length=3,
        max_length=50,
        validators=[RegexValidator(r'^[a-zA-Z\s]+$', 'Only alphabets and spaces are allowed.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter Full Name'})
    )

    loginid = forms.CharField(
        label='Login ID',
        min_length=4,
        max_length=20,
        validators=[RegexValidator(r'^[a-zA-Z0-9_]+$', 'Only letters, numbers, and underscores are allowed.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter Unique Login ID'})
    )

    password = forms.CharField(
        label='Password',
        min_length=8,
        widget=forms.PasswordInput(attrs={'class': 'form-control', 'placeholder': 'Enter Strong Password'}),
        help_text='Min 8 chars, must include uppercase, lowercase, number, and special character.'
    )

    mobile = forms.CharField(
        label='Mobile Number',
        max_length=10,
        min_length=10,
        validators=[RegexValidator(r'^[6-9]\d{9}$', 'Enter a valid 10-digit Indian mobile number starting with 6, 7, 8, or 9.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter 10-digit Mobile Number'})
    )

    email = forms.EmailField(
        label='Email Address',
        widget=forms.EmailInput(attrs={'class': 'form-control', 'placeholder': 'Enter Email Address'})
    )

    locality = forms.CharField(
        label='Locality',
        min_length=3,
        validators=[RegexValidator(r'^[a-zA-Z0-9\s.,#-]+$', 'Enter a valid locality.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter Locality'})
    )

    address = forms.CharField(
        label='Full Address',
        min_length=5,
        max_length=200,
        widget=forms.Textarea(attrs={'class': 'form-control', 'placeholder': 'Enter Full Address', 'rows': 3})
    )

    city = forms.CharField(
        label='City',
        validators=[RegexValidator(r'^[a-zA-Z\s]+$', 'Only alphabets and spaces are allowed.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter City'})
    )

    state = forms.CharField(
        label='State',
        validators=[RegexValidator(r'^[a-zA-Z\s]+$', 'Only alphabets and spaces are allowed.')],
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Enter State'})
    )

    class Meta:
        model = UserRegistrationModel
        fields = ['name', 'loginid', 'password', 'mobile', 'email', 'locality', 'address', 'city', 'state']

    def clean_password(self):
        password = self.cleaned_data.get('password')
        if not re.search(r'[A-Z]', password):
            raise ValidationError("Password must contain at least one uppercase letter.")
        if not re.search(r'[a-z]', password):
            raise ValidationError("Password must contain at least one lowercase letter.")
        if not re.search(r'[0-9]', password):
            raise ValidationError("Password must contain at least one number.")
        if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
            raise ValidationError("Password must contain at least one special character.")
        return password

    def save(self, commit=True):
        user = super().save(commit=False)
        user.password = make_password(self.cleaned_data["password"])
        if commit:
            user.save()
        return user