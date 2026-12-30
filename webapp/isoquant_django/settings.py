
"""Django settings for the ISOQUANT trading analysis application."""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

from dotenv import load_dotenv

# Project paths and environment configuration
BASE_DIR = Path(__file__).resolve().parent.parent.parent
SYMBOLS_CONFIG_PATH = BASE_DIR / "configs" / "symbols.json"
load_dotenv(BASE_DIR / ".env", override=False)

# Allow imports from the existing project source directory
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SECRET_KEY = (
    os.environ.get("ISOQUANT_SECRET_KEY")
    or secrets.token_urlsafe(50)
)

DEBUG = os.environ.get("ISOQUANT_DEBUG", "1") not in (
    "0",
    "false",
    "False",
)

_extra_hosts = [
    h.strip()
    for h in os.environ.get("ISOQUANT_ALLOWED_HOSTS", "").split(",")
    if h.strip()
]
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "testserver", *_extra_hosts]

_csrf_origins = [
    o.strip()
    for o in os.environ.get("ISOQUANT_CSRF_TRUSTED_ORIGINS", "").split(",")
    if o.strip()
]
if _csrf_origins:
    CSRF_TRUSTED_ORIGINS = _csrf_origins

# Installed Django applications
INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "rest_framework",
    "chain",
    "options_store.apps.OptionsStoreConfig",
    "prediction_store.apps.PredictionStoreConfig",
    "rl_prediction.apps.RlPredictionConfig",
    "historical_options_store.apps.HistoricalOptionsStoreConfig",
    "nifty_suite.apps.NiftySuiteConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
]
try:
    import whitenoise  # noqa: F401
    MIDDLEWARE.append("whitenoise.middleware.WhiteNoiseMiddleware")
except ImportError:
    pass
MIDDLEWARE += [
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "isoquant_django.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
            ],
        },
    },
]

WSGI_APPLICATION = "isoquant_django.wsgi.application"

# Existing database configuration: preserve as the default.
_aws_lite_mode = os.environ.get("ISOQUANT_AWS_LITE", "0") in (
    "1",
    "true",
    "True",
)
_required_db_vars = ("PGDATABASE", "PGUSER", "PGPASSWORD")
_missing_db_vars = [
    name for name in _required_db_vars
    if not os.environ.get(name)
]

if _missing_db_vars and _aws_lite_mode:
    _lite_db_dir = Path(
        os.environ.get(
            "ISOQUANT_DATA_DIR",
            str(Path.home() / ".local" / "share" / "isoquant"),
        )
    )
    _lite_db_dir.mkdir(parents=True, exist_ok=True)
    DATABASES = {
        alias: {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": str(_lite_db_dir / f"aws_lite_{alias}.sqlite3"),
        }
        for alias in (
            "default",
            "options",
            "prediction",
            "rl",
            "historical_options",
            "backtest",
            "nifty",
        )
    }
else:
    if _missing_db_vars:
        raise RuntimeError(
            "Missing PostgreSQL environment variables: "
            + ", ".join(_missing_db_vars)
            + ". Check the local .env file."
        )

    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ["PGDATABASE"],
            "USER": os.environ["PGUSER"],
            "PASSWORD": os.environ["PGPASSWORD"],
            "HOST": os.environ.get("PGHOST", "127.0.0.1"),
            "PORT": os.environ.get("PGPORT", "5432"),
            "CONN_MAX_AGE": 60,
        },
        # Independent options database; defaults to existing DB credentials.
        "options": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get(
                "OPTIONS_PGDATABASE", "isoquant_options"
            ),
            "USER": os.environ.get(
                "OPTIONS_PGUSER", os.environ["PGUSER"]
            ),
            "PASSWORD": os.environ.get(
                "OPTIONS_PGPASSWORD", os.environ["PGPASSWORD"]
            ),
            "HOST": os.environ.get(
                "OPTIONS_PGHOST",
                os.environ.get("PGHOST", "127.0.0.1"),
            ),
            "PORT": os.environ.get(
                "OPTIONS_PGPORT",
                os.environ.get("PGPORT", "5432"),
            ),
            "CONN_MAX_AGE": 60,
        },
        # Independent prediction database.
        "prediction": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get(
                "PREDICTION_PGDATABASE", "isoquant_prediction"
            ),
            "USER": os.environ.get(
                "PREDICTION_PGUSER", os.environ["PGUSER"]
            ),
            "PASSWORD": os.environ.get(
                "PREDICTION_PGPASSWORD", os.environ["PGPASSWORD"]
            ),
            "HOST": os.environ.get(
                "PREDICTION_PGHOST",
                os.environ.get("PGHOST", "127.0.0.1"),
            ),
            "PORT": os.environ.get(
                "PREDICTION_PGPORT",
                os.environ.get("PGPORT", "5432"),
            ),
            "CONN_MAX_AGE": 60,
        },

        "rl": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("RL_PGDATABASE", "isoquant_rl"),
            "USER": os.environ.get("RL_PGUSER", os.environ["PGUSER"]),
            "PASSWORD": os.environ.get("RL_PGPASSWORD", os.environ["PGPASSWORD"]),
            "HOST": os.environ.get("RL_PGHOST", os.environ.get("PGHOST", "127.0.0.1")),
            "PORT": os.environ.get("RL_PGPORT", os.environ.get("PGPORT", "5432")),
            "CONN_MAX_AGE": 60,
        },

        # Independent historical options recovery database.
        "historical_options": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get(
                "HISTORICAL_OPTIONS_PGDATABASE",
                "isoquant_historical_options",
            ),
            "USER": os.environ.get(
                "HISTORICAL_OPTIONS_PGUSER", os.environ["PGUSER"]
            ),
            "PASSWORD": os.environ.get(
                "HISTORICAL_OPTIONS_PGPASSWORD", os.environ["PGPASSWORD"]
            ),
            "HOST": os.environ.get(
                "HISTORICAL_OPTIONS_PGHOST",
                os.environ.get("PGHOST", "127.0.0.1"),
            ),
            "PORT": os.environ.get(
                "HISTORICAL_OPTIONS_PGPORT",
                os.environ.get("PGPORT", "5432"),
            ),
            "CONN_MAX_AGE": 60,
        },

        # Independent backtesting results database (`isoquant_backtest`).
        "backtest": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("BACKTEST_PGDATABASE", "isoquant_backtest"),
            "USER": os.environ.get("BACKTEST_PGUSER", os.environ["PGUSER"]),
            "PASSWORD": os.environ.get("BACKTEST_PGPASSWORD", os.environ["PGPASSWORD"]),
            "HOST": os.environ.get("BACKTEST_PGHOST", os.environ.get("PGHOST", "127.0.0.1")),
            "PORT": os.environ.get("BACKTEST_PGPORT", os.environ.get("PGPORT", "5432")),
            "CONN_MAX_AGE": 60,
        },

        # Completely isolated NIFTY 50 database (`nifty`: Spot, Futures, Options, India VIX).
        "nifty": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("NIFTY_PGDATABASE", "nifty"),
            "USER": os.environ.get("NIFTY_PGUSER", os.environ["PGUSER"]),
            "PASSWORD": os.environ.get("NIFTY_PGPASSWORD", os.environ["PGPASSWORD"]),
            "HOST": os.environ.get("NIFTY_PGHOST", os.environ.get("PGHOST", "127.0.0.1")),
            "PORT": os.environ.get("NIFTY_PGPORT", os.environ.get("PGPORT", "5432")),
            "CONN_MAX_AGE": 60,
        },

    }

# Each independent data app is routed to its own database.
DATABASE_ROUTERS = [
    "isoquant_django.db_routers.OptionsStoreRouter",
    "isoquant_django.db_routers.PredictionStoreRouter",
    "isoquant_django.db_routers.RLAgentRouter",
    "isoquant_django.db_routers.HistoricalOptionsRouter",
    "isoquant_django.db_routers.NiftySuiteRouter",
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "webapp" / "staticfiles"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
    "DEFAULT_PARSER_CLASSES": [
        "rest_framework.parsers.JSONParser",
    ],
}
