from django.http import HttpRequest, HttpResponse
from django.shortcuts import render

from .rl_scoring_service import get_rl_dashboard_data


def rl_agent_dashboard(request: HttpRequest) -> HttpResponse:
    """Read-only RL Agent dashboard backed by stored market data."""

    mode = (request.GET.get("mode") or "intraday").strip().lower()
    symbol = (request.GET.get("symbol") or "SBIN").strip().upper()
    timeframe = (request.GET.get("timeframe") or "").strip().lower()

    if mode not in ("intraday", "positional"):
        mode = "intraday"

    allowed_timeframes = {
        "intraday": ("1m", "5m", "15m"),
        "positional": ("15m", "1h", "1d"),
    }

    if not timeframe:
        timeframe = "1m" if mode == "intraday" else "15m"

    if timeframe not in allowed_timeframes[mode]:
        timeframe = "1m" if mode == "intraday" else "15m"

    error_message = None
    dashboard = None
    selected_analysis = None

    try:
        dashboard = get_rl_dashboard_data(
            selected_symbol=symbol,
            mode=mode,
            timeframe=timeframe,
        )
        selected_analysis = dashboard["analyses"][
            dashboard["selected_symbol"]
        ]
    except (ValueError, KeyError) as exc:
        error_message = str(exc)

    return render(
        request,
        "chain/rl_agent_dashboard.html",
        {
            "dashboard": dashboard,
            "selected_analysis": selected_analysis,
            "error_message": error_message,
            "selected_mode": mode,
            "selected_timeframe": timeframe,
        },
    )