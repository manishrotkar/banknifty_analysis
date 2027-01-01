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
    # Phase 2 APIs — Strategy Builder, Payoff, Paper Portfolio & Backtesting
    path("api/strategy/analytics/", views.api_nifty_strategy_analytics, name="nifty-api-strategy-analytics"),
    path("api/strategy/payoff/", views.api_nifty_strategy_payoff, name="nifty-api-strategy-payoff"),
    path("api/paper/portfolio/", views.api_nifty_paper_portfolio, name="nifty-api-paper-portfolio"),
    path("api/paper/open/", views.api_nifty_paper_open, name="nifty-api-paper-open"),
    path("api/paper/close/", views.api_nifty_paper_close, name="nifty-api-paper-close"),
    path("api/paper/delete/", views.api_nifty_paper_delete, name="nifty-api-paper-delete"),
    path("api/paper/export.csv", views.api_nifty_paper_export_csv, name="nifty-api-paper-export-csv"),
    path("api/backtest/technical/run/", views.api_nifty_backtest_technical_run, name="nifty-api-bt-tech-run"),
    path("api/backtest/technical/optimize/", views.api_nifty_backtest_technical_optimize, name="nifty-api-bt-tech-opt"),
    path("api/backtest/option/run/", views.api_nifty_backtest_option_run, name="nifty-api-bt-opt-run"),
    path("api/backtest/option/optimize/", views.api_nifty_backtest_option_optimize, name="nifty-api-bt-opt-opt"),
    path("api/backtest/history/", views.api_nifty_backtest_history, name="nifty-api-bt-history"),
    path("api/backtest/export/<int:run_id>.csv", views.api_nifty_backtest_export_csv, name="nifty-api-bt-export-csv"),
    # Phase 3 APIs — VIX-Aware RL Agent, PPO Prediction & Adaptive Paper Trading
    path("api/rl-agent/", views.api_nifty_rl_agent, name="nifty-api-rl-agent"),
    path("api/rl-prediction/status/", views.api_nifty_rl_prediction_status, name="nifty-api-rl-pred-status"),
    path("api/rl-prediction/train/", views.api_nifty_rl_prediction_train, name="nifty-api-rl-pred-train"),
    path("api/paper-trading/board/", views.api_nifty_paper_trading_board, name="nifty-api-paper-board"),
]
