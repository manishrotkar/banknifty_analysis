
"""URL routes for dashboard and JSON APIs."""

from django.urls import path

from . import views
from . import indicator_views
from .strategy_builder_data import strategy_builder_data

urlpatterns = [
    path("", views.api_index, name="api-index"),
    path("futures/", views.futures_instruments, name="futures-instruments"),
    path("futures/candles/", views.futures_candles, name="futures-candles"),
    path("futures/refresh/", views.refresh_futures, name="futures-refresh"),
    path("option-chain/", views.option_chain, name="option-chain"),
    path("options/refresh/", views.refresh_options, name="options-refresh"),
    path("strategy/", views.strategy, name="strategy"),
    path("strategy-builder/data/", strategy_builder_data, name="strategy-builder-data"),
    path(
        "indicators/instruments/",
        indicator_views.indicator_instruments,
        name="indicator-instruments",
    ),
    path(
        "indicators/candles/",
        indicator_views.indicator_candles,
        name="indicator-candles",
    ),
    path(
        "indicators/refresh/",
        indicator_views.refresh_indicator_candles,
        name="indicator-refresh",
    ),
]
