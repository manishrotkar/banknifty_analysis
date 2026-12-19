from django.urls import path
from . import views

urlpatterns = [
    path("", views.dashboard, name="rl-prediction-dashboard"),
    path("api/features/", views.feature_api, name="rl-prediction-features"),
    path("api/refresh/", views.refresh_data_api, name="rl-prediction-refresh"),
    path("api/refresh/status/", views.refresh_status_api, name="rl-prediction-refresh-status"),
    path("api/training/start/", views.start_training_api, name="rl-prediction-training-start"),
    path("api/training/status/", views.training_status_api, name="rl-prediction-training-status"),
    path("api/predict/", views.predict_api, name="rl-prediction-predict"),
    path("paper-trading/", views.paper_trading_dashboard, name="rl-prediction-paper-trading"),
    path("api/paper-trading/board/", views.paper_trading_board_api, name="rl-prediction-paper-board"),
    path("api/paper-trading/sync/", views.paper_trading_sync_api, name="rl-prediction-paper-sync"),
    path("api/paper-trading/retrain-brain/", views.paper_trading_retrain_brain_api, name="rl-prediction-paper-retrain-brain"),
    path("api/paper-trading/timeframe-accuracy/", views.paper_trading_timeframe_accuracy_api, name="rl-prediction-paper-tf-accuracy"),
    path("api/paper-trading/export.csv", views.paper_trading_export_csv_api, name="rl-prediction-paper-export-csv"),
]
