import os

from django.core.management.utils import get_random_secret_key


# Ensure tests never use production database settings
os.environ.update({
    "DJANGO_ENV": "development",
    "DJANGO_SECRET_KEY": get_random_secret_key(),
    "DJANGO_DEBUG": "False",
    "DJANGO_ALLOWED_HOSTS": "localhost,127.0.0.1,testserver",
    "DJANGO_CSRF_TRUSTED_ORIGINS": "",
    "DJANGO_TRUST_PROXY": "False",
    "DB_ENGINE": "sqlite",
    "DB_NAME": ":memory:",
})


from .settings import *


# Use an isolated in-memory test database
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}