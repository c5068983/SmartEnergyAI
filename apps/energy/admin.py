from django.contrib import admin

# Register your models here.
from django.contrib import admin

from apps.energy.models import EnergyHistory


@admin.register(EnergyHistory)
class EnergyHistoryAdmin(admin.ModelAdmin):

    list_display = (
        "user",
        "kind",
        "household_id",
        "forecast_date",
        "model",
        "created_at"
    )

    list_filter = (
        "kind",
        "model",
        "dataset_split"
    )

    search_fields = (
        "user__username",
        "household_id"
    )

    readonly_fields = (
        "created_at",
        "parameters",
        "result"
    )