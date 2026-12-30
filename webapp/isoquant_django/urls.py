
"""URL configuration for the dashboard and API."""

from django.urls import include, path
from chain import views
from chain import analysis_views
from chain import backtesting_views
from chain import option_backtesting_views
from chain import data_centre_views
from chain import rl_agent_views
from chain import advanced_strategy_views
try:
    from rl_prediction import views as rl_prediction_views
except ImportError:
    rl_prediction_views = None

urlpatterns = [
    path("", views.futures_dashboard, name="futures-dashboard"),
    path("options/", views.options_dashboard, name="options-dashboard"),
    path("indicators/", views.indicators_dashboard, name="indicators-dashboard"),

    path("strategy/", views.strategy_builder_dashboard, name="strategy-builder"),
    path(
        "strategy/<slug:strategy_slug>/",
        views.strategy_skeleton_page,
        name="strategy-skeleton",
    ),
    path("api/", include("chain.urls")),
    # Completely Isolated NIFTY 50 Suite (separate `nifty` PostgreSQL database)
    path("nifty/", include("nifty_suite.urls")),

    # Broad-based 5-Second Market Overview
    path(
        "overview/",
        analysis_views.overview_dashboard,
        name="overview-dashboard",
    ),
    path(
        "overview/api/summary/",
        analysis_views.overview_summary_api,
        name="overview-summary-api",
    ),
    # Multi-Scenario Backtesting Engine (isolated `isoquant_backtest` DB)
    path("backtesting/", backtesting_views.backtesting_dashboard, name="backtesting-dashboard"),
    path("backtesting/api/run/", backtesting_views.backtesting_run_api, name="backtesting-run-api"),
    path("backtesting/api/optimize/", backtesting_views.backtesting_optimize_api, name="backtesting-optimize-api"),
    path("backtesting/api/history/", backtesting_views.backtesting_history_api, name="backtesting-history-api"),
    path("backtesting/api/run/<int:run_id>/", backtesting_views.backtesting_detail_api, name="backtesting-detail-api"),
    path("backtesting/api/export/<int:run_id>.csv", backtesting_views.backtesting_export_csv_api, name="backtesting-export-csv"),
    # Dedicated Option Strategy Backtesting & Auto-Optimizer (completely separate from Technical/Futures!)
    path("option-backtesting/", option_backtesting_views.option_backtesting_dashboard, name="option-backtesting-dashboard"),
    path("option-backtesting/api/run/", option_backtesting_views.option_backtesting_run_api, name="option-backtesting-run-api"),
    path("option-backtesting/api/compare/", option_backtesting_views.option_backtesting_compare_api, name="option-backtesting-compare-api"),
    path("option-backtesting/api/optimize/", option_backtesting_views.option_backtesting_optimize_api, name="option-backtesting-optimize-api"),
    path("option-backtesting/api/sr-levels/", option_backtesting_views.option_backtesting_sr_levels_api, name="option-backtesting-sr-levels-api"),
    path("option-backtesting/api/history/", option_backtesting_views.option_backtesting_history_api, name="option-backtesting-history-api"),
    # Unified Data Centre (all PostgreSQL & SQLite DBs integrated)
    path("data-centre/", data_centre_views.data_centre_dashboard, name="data-centre-dashboard"),
    path("data-centre/api/health/", data_centre_views.data_centre_health_api, name="data-centre-health-api"),
    path("data-centre/api/query/", data_centre_views.data_centre_query_api, name="data-centre-query-api"),
    path("data-centre/api/export.csv", data_centre_views.data_centre_export_csv_api, name="data-centre-export-csv"),
    path(
        "rl-agent/",
        rl_agent_views.rl_agent_dashboard,
        name="rl-agent-dashboard",
    ),
    # Isolated Advanced Option Strategy Suite (Paper / Manual Analysis Only)
    path("advanced-strategy/", advanced_strategy_views.advanced_strategy_dashboard, name="advanced-strategy-dashboard"),
    path("advanced-strategy/api/chain/", advanced_strategy_views.adv_option_chain_api, name="adv-strategy-chain"),
    path("advanced-strategy/api/payoff/", advanced_strategy_views.adv_payoff_api, name="adv-strategy-payoff"),
    path("advanced-strategy/api/wizard/", advanced_strategy_views.adv_wizard_api, name="adv-strategy-wizard"),
    path("advanced-strategy/api/expiry-trades/", advanced_strategy_views.adv_expiry_trades_api, name="adv-strategy-expiry-trades"),
    path("advanced-strategy/api/oi-charts/", advanced_strategy_views.adv_oi_charts_api, name="adv-strategy-oi-charts"),
    path("advanced-strategy/api/multistrike-oi/", advanced_strategy_views.adv_multistrike_oi_api, name="adv-strategy-multistrike-oi"),
    path("advanced-strategy/api/straddle-strangle/", advanced_strategy_views.adv_straddle_strangle_api, name="adv-strategy-straddle-strangle"),
    path("advanced-strategy/api/iv-charts/", advanced_strategy_views.adv_iv_charts_api, name="adv-strategy-iv-charts"),
    path("advanced-strategy/api/stocks-overview/", advanced_strategy_views.adv_stocks_overview_api, name="adv-strategy-stocks-overview"),
    path("advanced-strategy/api/screener/", advanced_strategy_views.adv_screener_api, name="adv-strategy-screener"),
    path("advanced-strategy/api/technical-signals/", advanced_strategy_views.adv_technical_signals_api, name="adv-strategy-technical-signals"),
    path("advanced-strategy/api/nse-fii-dii/", advanced_strategy_views.adv_nse_fii_dii_api, name="adv-strategy-nse-fii-dii"),
    path("advanced-strategy/api/paper-portfolio/", advanced_strategy_views.adv_paper_portfolio_api, name="adv-strategy-paper-portfolio"),
    path("advanced-strategy/api/paper-portfolio/open/", advanced_strategy_views.adv_paper_open_api, name="adv-strategy-paper-open"),
    path("advanced-strategy/api/paper-portfolio/close/", advanced_strategy_views.adv_paper_close_api, name="adv-strategy-paper-close"),
    path("advanced-strategy/api/paper-portfolio/sl-target/", advanced_strategy_views.adv_paper_sl_target_api, name="adv-strategy-paper-sl-target"),
    path("advanced-strategy/api/paper-portfolio/settings/", advanced_strategy_views.adv_paper_settings_api, name="adv-strategy-paper-settings"),
    path("advanced-strategy/api/paper-portfolio/auto-sd1/", advanced_strategy_views.adv_paper_auto_sd1_api, name="adv-strategy-paper-auto-sd1"),
    path("advanced-strategy/api/paper-portfolio/auto-sd1/config/", advanced_strategy_views.adv_paper_auto_sd1_config_api, name="adv-strategy-paper-auto-sd1-config"),
    path("advanced-strategy/api/paper-portfolio/playbook/", advanced_strategy_views.adv_paper_playbook_list_api, name="adv-strategy-paper-playbook-list"),
    path("advanced-strategy/api/paper-portfolio/playbook/save/", advanced_strategy_views.adv_paper_playbook_save_api, name="adv-strategy-paper-playbook-save"),
    path("advanced-strategy/api/paper-portfolio/playbook/activate/", advanced_strategy_views.adv_paper_playbook_activate_api, name="adv-strategy-paper-playbook-activate"),
    path("advanced-strategy/api/paper-portfolio/playbook/delete/", advanced_strategy_views.adv_paper_playbook_delete_api, name="adv-strategy-paper-playbook-delete"),
    path("advanced-strategy/api/paper-portfolio/cashflows/", advanced_strategy_views.adv_paper_cashflows_api, name="adv-strategy-paper-cashflows"),
    path("advanced-strategy/api/paper-portfolio/cashflows/add/", advanced_strategy_views.adv_paper_cashflow_add_api, name="adv-strategy-paper-cashflow-add"),
    path("advanced-strategy/api/paper-portfolio/cashflows/delete/", advanced_strategy_views.adv_paper_cashflow_delete_api, name="adv-strategy-paper-cashflow-delete"),
    path("advanced-strategy/api/paper-portfolio/cashflows/export.csv", advanced_strategy_views.adv_paper_cashflows_csv_api, name="adv-strategy-paper-cashflows-csv"),
    path("advanced-strategy/api/paper-portfolio/telegram/", advanced_strategy_views.adv_paper_telegram_api, name="adv-strategy-paper-telegram"),
    path("advanced-strategy/api/paper-portfolio/telegram/save/", advanced_strategy_views.adv_paper_telegram_save_api, name="adv-strategy-paper-telegram-save"),
    path("advanced-strategy/api/paper-portfolio/telegram/test/", advanced_strategy_views.adv_paper_telegram_test_api, name="adv-strategy-paper-telegram-test"),
    path("advanced-strategy/api/paper-portfolio/delete/", advanced_strategy_views.adv_paper_delete_api, name="adv-strategy-paper-delete"),
    path("advanced-strategy/api/paper-portfolio/export-positions.csv", advanced_strategy_views.adv_paper_export_positions_csv_api, name="adv-strategy-paper-export-pos"),
    path("advanced-strategy/api/paper-portfolio/export-pnl.csv", advanced_strategy_views.adv_paper_export_pnl_csv_api, name="adv-strategy-paper-export-pnl"),
    path("advanced-strategy/api/straddle-monthly/", advanced_strategy_views.adv_straddle_monthly_api, name="adv-strategy-straddle-monthly"),
    path("advanced-strategy/api/straddle-monthly/sync/", advanced_strategy_views.adv_straddle_monthly_sync_api, name="adv-strategy-straddle-monthly-sync"),
    path("advanced-strategy/api/straddle-monthly/export.csv", advanced_strategy_views.adv_straddle_monthly_csv_api, name="adv-strategy-straddle-monthly-csv"),
]

if rl_prediction_views is not None:
    urlpatterns += [
        path("rl-prediction/", rl_prediction_views.dashboard, name="rl-prediction-dashboard"),
        path("rl-prediction/api/features/", rl_prediction_views.feature_api, name="rl-prediction-features"),
        path("rl-prediction/api/refresh/", rl_prediction_views.refresh_data_api, name="rl-prediction-refresh"),
        path("rl-prediction/api/refresh/status/", rl_prediction_views.refresh_status_api, name="rl-prediction-refresh-status"),
        path("rl-prediction/api/training/start/", rl_prediction_views.start_training_api, name="rl-prediction-training-start"),
        path("rl-prediction/api/training/status/", rl_prediction_views.training_status_api, name="rl-prediction-training-status"),
        path("rl-prediction/api/predict/", rl_prediction_views.predict_api, name="rl-prediction-predict"),
        path("rl-prediction/paper-trading/", rl_prediction_views.paper_trading_dashboard, name="rl-prediction-paper-trading"),
        path("rl-prediction/api/paper-trading/board/", rl_prediction_views.paper_trading_board_api, name="rl-prediction-paper-board"),
        path("rl-prediction/api/paper-trading/sync/", rl_prediction_views.paper_trading_sync_api, name="rl-prediction-paper-sync"),
        path("rl-prediction/api/paper-trading/retrain-brain/", rl_prediction_views.paper_trading_retrain_brain_api, name="rl-prediction-paper-retrain-brain"),
        path("rl-prediction/api/paper-trading/timeframe-accuracy/", rl_prediction_views.paper_trading_timeframe_accuracy_api, name="rl-prediction-paper-tf-accuracy"),
        path("rl-prediction/api/paper-trading/export.csv", rl_prediction_views.paper_trading_export_csv_api, name="rl-prediction-paper-export-csv"),
    ]
