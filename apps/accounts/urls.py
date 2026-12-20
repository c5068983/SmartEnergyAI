from django.urls import path

from apps.accounts import views

from apps.accounts.preferences_views import (
    user_preferences
)

from backend.api_documentation import (
    document_preferences
)

app_name = "accounts"

urlpatterns = [
    path("csrf/", views.csrf_token, name="csrf"),

    path("register/", views.register_user, name="register"),

    path("login/", views.login_user, name="login"),

    path("logout/", views.logout_user, name="logout"),

    path("me/", views.current_user, name="current_user"),

    path(
        "preferences/",
        document_preferences(user_preferences),
        name="user-preferences"
    ),
]