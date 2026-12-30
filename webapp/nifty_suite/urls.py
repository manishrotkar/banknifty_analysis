"""URL routing for the completely isolated NIFTY 50 Suite (`/nifty/...`)."""

from django.urls import path
from . import views

urlpatterns = [
    # Core NIFTY 50 Subpages (Mirroring all BankNifty pages)
    path("", views.nifty_overview_page, name="nifty-overview"),
    path("futures/", views.nifty_futures_page, name="nifty-futures"),
    path("options/", views.nifty_options_page, name="nifty-options"),
    path("indicators/", views.nifty_indicators_page, name="nifty-indicators"),
    path("strategy/", views.nifty_strategy_page, name="nifty-strategy"),
    path("backtesting/", views.nifty_backtesting_page, name="nifty-backtesting"),
    path("option-backtesting/", views.nifty_option_backtesting_page, name="nifty-option-backtesting"),
    path("paper-trading/", views.nifty_paper_trading_page, name="nifty-paper-trading"),
    path("data-centre/", views.nifty_data_centre_page, name="nifty-data-centre"),
    path("rl-agent/", views.nifty_rl_agent_page, name="nifty-rl-agent"),
    path("rl-prediction/", views.nifty_rl_prediction_page, name="nifty-rl-prediction"),
    # Isolated JSON APIs (strictly querying `DATABASES['nifty']`)
    path("api/overview/", views.api_nifty_overview, name="nifty-api-overview"),
    path("api/candles/", views.api_nifty_candles, name="nifty-api-candles"),
    path("api/options/", views.api_nifty_options, name="nifty-api-options"),
    path("api/indicators/", views.api_nifty_indicators, name="nifty-api-indicators"),
    path("api/data-centre/", views.api_nifty_data_centre, name="nifty-api-data-centre"),
    path("api/refresh/", views.api_nifty_refresh, name="nifty-api-refresh"),
    path("api/export.csv", views.api_nifty_export_csv, name="nifty-api-export-csv"),
]
