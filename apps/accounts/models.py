from django.db import models

# Create your models here.
from django.conf import settings
from django.db import models


class UserPreference(models.Model):

    MODEL_CHOICES = [

        ("baseline", "Persistence"),

        ("random_forest", "Random Forest"),

        ("cnn", "CNN")
    ]

    SPLIT_CHOICES = [

        ("train", "Training"),

        ("validation", "Validation"),

        ("test", "Test")
    ]

    user = models.OneToOneField(

        settings.AUTH_USER_MODEL,

        on_delete=models.CASCADE,

        related_name="energy_preferences"
    )

    preferred_model = models.CharField(

        max_length=20,

        choices=MODEL_CHOICES,

        default="cnn"
    )

    preferred_household = models.CharField(

        max_length=64,

        blank=True,

        default=""
    )

    preferred_split = models.CharField(

        max_length=10,

        choices=SPLIT_CHOICES,

        default="test"
    )

    daily_budget = models.FloatField(

        null=True,

        blank=True,

        default=None
    )

    include_classification = models.BooleanField(

        default=True
    )

    updated_at = models.DateTimeField(

        auto_now=True
    )

    def __str__(self):

        return f"Preferences for user {self.user_id}"