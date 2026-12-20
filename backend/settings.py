import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv


# ==================================================
# 1. BASE CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=False)

DJANGO_ENV = os.getenv(
    "DJANGO_ENV", "development"
).strip().lower()

IS_PRODUCTION = DJANGO_ENV == "production"


def env_bool(name, default=False):
    return os.getenv(
        name, str(default)
    ).strip().lower() in {"true", "1", "yes"}


def env_list(name, default=""):
    return [
        value.strip()
        for value in os.getenv(name, default).split(",")
        if value.strip()
    ]


# ==================================================
# 2. SECURITY CONFIGURATION
# ==================================================

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "")

if not SECRET_KEY or SECRET_KEY == "YOUR_GENERATED_SECRET_KEY":
    raise ImproperlyConfigured(
        "DJANGO_SECRET_KEY must be configured."
    )

DEBUG = env_bool("DJANGO_DEBUG", False)

if IS_PRODUCTION and DEBUG:
    raise ImproperlyConfigured(
        "Debug mode must be disabled in production."
    )

ALLOWED_HOSTS = env_list(
    "DJANGO_ALLOWED_HOSTS",
    "" if IS_PRODUCTION else "localhost,127.0.0.1",
)

if IS_PRODUCTION and (
    not ALLOWED_HOSTS or "*" in ALLOWED_HOSTS
):
    raise ImproperlyConfigured(
        "Production hosts must be explicitly configured."
    )

CSRF_TRUSTED_ORIGINS = env_list(
    "DJANGO_CSRF_TRUSTED_ORIGINS"
)


# ==================================================
# 3. INSTALLED APPLICATIONS
# ==================================================

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",

    # Third-party applications
    "rest_framework",
    "drf_spectacular",
    "drf_spectacular_sidecar",

    # SmartEnergyAI applications
    "apps.accounts.apps.AccountsConfig",
    "apps.energy.apps.EnergyConfig",
    "apps.analytics.apps.AnalyticsConfig",
]


# ==================================================
# 4. MIDDLEWARE
# ==================================================

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]


# ==================================================
# 5. URLS AND TEMPLATES
# ==================================================

ROOT_URLCONF = "backend.urls"

TEMPLATES = [
    {
        "BACKEND": (
            "django.template.backends.django.DjangoTemplates"
        ),
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "backend.wsgi.application"

ASGI_APPLICATION = "backend.asgi.application"


# ==================================================
# 6. DATABASE CONFIGURATION
# ==================================================

DB_ENGINE = os.getenv(
    "DB_ENGINE", "sqlite"
).strip().lower()

if DB_ENGINE == "sqlite":

    database_name = os.getenv("DB_NAME", "db.sqlite3")

    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / database_name,
        }
    }

elif DB_ENGINE == "mysql":

    database_options = {
        "charset": "utf8mb4",
    }

    certificate_path = os.getenv("DB_SSL_CA", "")

    if certificate_path:

        ca_file = Path(certificate_path)

        if not ca_file.is_absolute():
            ca_file = BASE_DIR / ca_file

        if not ca_file.is_file():
            raise ImproperlyConfigured(
                "The configured database CA certificate "
                "does not exist."
            )

        database_options["ssl"] = {
            "ca": str(ca_file),
        }

        database_options["ssl_mode"] = "VERIFY_IDENTITY"

    elif IS_PRODUCTION:

        raise ImproperlyConfigured(
            "DB_SSL_CA is required for production MySQL."
        )

    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.mysql",
            "NAME": os.getenv("DB_NAME"),
            "HOST": os.getenv("DB_HOST"),
            "PORT": os.getenv("DB_PORT") or "3306",
            "USER": os.getenv("DB_USER"),
            "PASSWORD": os.getenv("DB_PASSWORD"),
            "OPTIONS": database_options,
            "CONN_MAX_AGE": 60,
        }
    }

else:

    raise ImproperlyConfigured(
        f"Unsupported database engine: {DB_ENGINE}"
    )


# ==================================================
# 7. PASSWORD VALIDATION
# ==================================================

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "UserAttributeSimilarityValidator"
        )
    },
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "MinimumLengthValidator"
        )
    },
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "CommonPasswordValidator"
        )
    },
    {
        "NAME": (
            "django.contrib.auth.password_validation."
            "NumericPasswordValidator"
        )
    },
]


# ==================================================
# 8. INTERNATIONALISATION
# ==================================================

LANGUAGE_CODE = "en-gb"

TIME_ZONE = "UTC"

USE_I18N = True

USE_TZ = True


# ==================================================
# 9. STATIC AND MEDIA FILES
# ==================================================

STATIC_URL = "/static/"

STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "/media/"

MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# ==================================================
# 10. DJANGO REST FRAMEWORK
# ==================================================

REST_FRAMEWORK = {

    "DEFAULT_AUTHENTICATION_CLASSES": [
        "rest_framework.authentication.SessionAuthentication",
    ],

    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],

    "EXCEPTION_HANDLER": (
        "apps.common.exceptions.api_exception_handler"
    ),
    "DEFAULT_SCHEMA_CLASS": (
        "drf_spectacular.openapi.AutoSchema"
    ),
}


# ==================================================
# 11. PRODUCTION HTTPS CONFIGURATION
# ==================================================

SESSION_COOKIE_SECURE = IS_PRODUCTION

CSRF_COOKIE_SECURE = IS_PRODUCTION

SESSION_COOKIE_HTTPONLY = True

SESSION_COOKIE_SAMESITE = "Lax"

CSRF_COOKIE_SAMESITE = "Lax"

SECURE_SSL_REDIRECT = IS_PRODUCTION

if env_bool("DJANGO_TRUST_PROXY", False):

    SECURE_PROXY_SSL_HEADER = (
        "HTTP_X_FORWARDED_PROTO",
        "https",
    )


LOGGING = {
    "version": 1,

    "disable_existing_loggers": False,

    "formatters": {
        "standard": {
            "format": (
                "{asctime} {levelname} "
                "{name}: {message}"
            ),
            "style": "{",
        },
    },

    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
        },
    },

    "loggers": {
        "apps": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
    },
}

# ==================================================
# OPENAPI AND SWAGGER DOCUMENTATION
# ==================================================

SPECTACULAR_SETTINGS = {

    "TITLE": "SmartEnergyAI API",

    "DESCRIPTION": (
        "Intelligent household electricity consumption "
        "forecasting, classification, cost estimation, "
        "appliance optimisation and explainable "
        "Forward Chaining energy recommendations."
    ),

    "VERSION": "1.0.0",

    "SERVE_INCLUDE_SCHEMA": False,

    "SERVE_PERMISSIONS": [
        "rest_framework.permissions.IsAuthenticated"
    ],

    "SWAGGER_UI_DIST": "SIDECAR",

    "SWAGGER_UI_FAVICON_HREF": "SIDECAR",

    "REDOC_DIST": "SIDECAR",

    "SWAGGER_UI_SETTINGS": {

        "deepLinking": True,

        "displayRequestDuration": True,

        "docExpansion": "none"
    },

    "POSTPROCESSING_HOOKS": [

        "drf_spectacular.hooks.postprocess_schema_enums",

        "backend.api_documentation.add_django_endpoints"
    ]
}