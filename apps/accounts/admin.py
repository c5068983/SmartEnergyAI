from django.contrib import admin

from apps.accounts.models import UserPreference


@admin.register(UserPreference)
class UserPreferenceAdmin(admin.ModelAdmin):

    list_display = (
        "user",
        "preferred_model",
        "preferred_household",
        "daily_budget",
        "updated_at"
    )

    search_fields = (
        "user__username",
        "preferred_household"
    )