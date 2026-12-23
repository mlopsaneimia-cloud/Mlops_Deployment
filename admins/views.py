from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.hashers import check_password
from users.models import UserRegistrationModel
from .models import AdminModel

# Create your views here.
def AdminLoginCheck(request):
    if request.method == 'POST':
        usrid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        try:
            admin = AdminModel.objects.get(username=usrid)
            if check_password(pswd, admin.password):
                request.session['admin_id'] = admin.id
                request.session['admin_username'] = admin.username
                return redirect('AdminHome')
            else:
                messages.success(request, 'Please Check Your Login Details')
        except AdminModel.DoesNotExist:
            messages.success(request, 'Please Check Your Login Details')
    return render(request, 'AdminLogin.html', {})

def AdminHome(request):
    from users.models import PredictionHistoryModel
    total_users = UserRegistrationModel.objects.count()
    total_preds = PredictionHistoryModel.objects.count()
    anaemia_cases = PredictionHistoryModel.objects.filter(result='Anaemia Detected').count()
    no_anaemia_cases = PredictionHistoryModel.objects.filter(result='No Anaemia Detected').count()
    
    # Fetch latest 5 predictions for the Live Feed
    recent_activity = PredictionHistoryModel.objects.all().order_by('-created_at')[:5]
    
    context = {
        'total_users': total_users,
        'total_preds': total_preds,
        'anaemia_cases': anaemia_cases,
        'no_anaemia_cases': no_anaemia_cases,
        'recent_activity': recent_activity,
    }
    return render(request, 'admins/AdminHome.html', context)

def ClearHistory(request):
    from users.models import PredictionHistoryModel
    PredictionHistoryModel.objects.all().delete()
    messages.success(request, 'System Audit Logs and Prediction History cleared successfully.')
    return redirect('AdminHome')

def RegisterUsersView(request):
    data = UserRegistrationModel.objects.all()
    return render(request,'admins/viewregisterusers.html',{'data':data})

def ManageUserAction(request):
    uid = request.GET.get('uid')
    action = request.GET.get('action')
    
    try:
        user = UserRegistrationModel.objects.get(id=uid)
        if action == 'activate':
            user.status = 'activated'
            messages.success(request, f'User {user.name} activated successfully')
        elif action == 'deactivate':
            user.status = 'deactivated'
            messages.success(request, f'User {user.name} deactivated')
        elif action == 'block':
            user.status = 'blocked'
            messages.warning(request, f'User {user.name} blocked')
        elif action == 'unblock':
            user.status = 'activated'
            messages.success(request, f'User {user.name} unblocked')
        elif action == 'delete':
            user.delete()
            messages.error(request, 'User account deleted permanently')
        
        if action != 'delete':
            user.save()
            
    except UserRegistrationModel.DoesNotExist:
        messages.error(request, 'User not found')
        
    return redirect('RegisterUsersView')