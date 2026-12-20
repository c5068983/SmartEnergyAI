from django.db import models

# Create your models here.
from django.conf import settings
from django.db import models


class EnergyHistory(models.Model):

    KIND_CHOICES = [

        ("forecast", "Consumption Forecast"),

        ("recommendation", "Energy Recommendation")
    ]

    user = models.ForeignKey(

        settings.AUTH_USER_MODEL,

        on_delete=models.CASCADE,

        related_name="energy_history"
    )

    kind = models.CharField(

        max_length=20,

        choices=KIND_CHOICES
    )

    household_id = models.CharField(

        max_length=64
    )

    forecast_date = models.DateField()

    dataset_split = models.CharField(

        max_length=10
    )

    model = models.CharField(

        max_length=20
    )

    parameters = models.JSONField(

        default=dict
    )

    result = models.JSONField(

        default=dict
    )

    created_at = models.DateTimeField(

        auto_now_add=True
    )

    class Meta:

        ordering = [
            "-created_at",
            "-id"
        ]

        indexes = [

            models.Index(
                fields=[
                    "user",
                    "-created_at"
                ]
            ),

            models.Index(
                fields=[
                    "user",
                    "kind"
                ]
            )
        ]

    def __str__(self):

        return (
            f"{self.kind} - "
            f"{self.household_id} - "
            f"{self.forecast_date}"
        )