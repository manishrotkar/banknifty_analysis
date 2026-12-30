"""Completely isolated data models stored exclusively in the `nifty` PostgreSQL database."""

from __future__ import annotations

from django.db import models


class NiftyInstrument(models.Model):
    ROLE_SPOT = "SPOT"
    ROLE_VIX = "VIX"
    ROLE_FUT_CURRENT = "FUT_CURRENT"
    ROLE_FUT_NEXT = "FUT_NEXT"
    ROLE_FUT_ARCHIVED = "FUT_ARCHIVED"

    ROLE_CHOICES = [
        (ROLE_SPOT, "NIFTY 50 Spot Index"),
        (ROLE_VIX, "India VIX Index"),
        (ROLE_FUT_CURRENT, "NIFTY Current-Month Futures"),
        (ROLE_FUT_NEXT, "NIFTY Next-Month Futures"),
        (ROLE_FUT_ARCHIVED, "NIFTY Archived Futures"),
    ]

    role = models.CharField(max_length=24, choices=ROLE_CHOICES, db_index=True)
    symbol = models.CharField(max_length=32, default="NIFTY", db_index=True)
    fyers_symbol = models.CharField(max_length=64, unique=True)
    expiry_date = models.DateField(null=True, blank=True, db_index=True)
    lot_size = models.PositiveIntegerField(default=75)
    is_active = models.BooleanField(default=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "nifty_instrument"
        ordering = ["role", "expiry_date", "fyers_symbol"]

    def __str__(self) -> str:
        return f"{self.role}:{self.fyers_symbol}"


class NiftyCandle1m(models.Model):
    instrument = models.ForeignKey(
        NiftyInstrument,
        on_delete=models.CASCADE,
        related_name="candles_1m",
    )
    timestamp = models.DateTimeField(db_index=True)
    open = models.DecimalField(max_digits=14, decimal_places=4)
    high = models.DecimalField(max_digits=14, decimal_places=4)
    low = models.DecimalField(max_digits=14, decimal_places=4)
    close = models.DecimalField(max_digits=14, decimal_places=4)
    volume = models.BigIntegerField(default=0)
    open_interest = models.BigIntegerField(default=0)

    class Meta:
        db_table = "nifty_candle_1m"
        ordering = ["timestamp"]
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "timestamp"],
                name="uq_nifty_candle_1m_inst_ts",
            )
        ]
        indexes = [
            models.Index(fields=["instrument", "-timestamp"], name="idx_nifty_1m_inst_ts_desc"),
        ]


class NiftyAggregateCandle(models.Model):
    TF_5M = "5m"
    TF_15M = "15m"
    TF_1H = "1h"
    TF_1D = "1d"
    TF_CHOICES = [
        (TF_5M, "5 Minute"),
        (TF_15M, "15 Minute"),
        (TF_1H, "1 Hour"),
        (TF_1D, "1 Day"),
    ]

    instrument = models.ForeignKey(
        NiftyInstrument,
        on_delete=models.CASCADE,
        related_name="aggregate_candles",
    )
    timeframe = models.CharField(max_length=8, choices=TF_CHOICES, db_index=True)
    timestamp = models.DateTimeField(db_index=True)
    open = models.DecimalField(max_digits=14, decimal_places=4)
    high = models.DecimalField(max_digits=14, decimal_places=4)
    low = models.DecimalField(max_digits=14, decimal_places=4)
    close = models.DecimalField(max_digits=14, decimal_places=4)
    volume = models.BigIntegerField(default=0)
    open_interest = models.BigIntegerField(default=0)

    class Meta:
        db_table = "nifty_aggregate_candle"
        ordering = ["timestamp"]
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "timeframe", "timestamp"],
                name="uq_nifty_agg_inst_tf_ts",
            )
        ]
        indexes = [
            models.Index(
                fields=["instrument", "timeframe", "-timestamp"],
                name="idx_nifty_agg_inst_tf_ts_desc",
            ),
        ]


class NiftyOptionSnapshot(models.Model):
    captured_at = models.DateTimeField(db_index=True)
    expiry_date = models.DateField(db_index=True)
    expiry_type = models.CharField(max_length=16, default="WEEKLY")
    spot_price = models.DecimalField(max_digits=14, decimal_places=4)
    futures_price = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    india_vix = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    strike_price = models.DecimalField(max_digits=12, decimal_places=2, db_index=True)
    option_type = models.CharField(max_length=4)  # CE or PE
    fyers_symbol = models.CharField(max_length=64, db_index=True)
    ltp = models.DecimalField(max_digits=12, decimal_places=2, default=0)
    ltp_change = models.DecimalField(max_digits=12, decimal_places=2, default=0)
    ltp_change_pct = models.DecimalField(max_digits=10, decimal_places=2, default=0)
    bid = models.DecimalField(max_digits=12, decimal_places=2, default=0)
    ask = models.DecimalField(max_digits=12, decimal_places=2, default=0)
    oi = models.BigIntegerField(default=0)
    oi_change = models.BigIntegerField(default=0)
    prev_oi = models.BigIntegerField(default=0)
    volume = models.BigIntegerField(default=0)
    iv = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    delta = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    gamma = models.DecimalField(max_digits=10, decimal_places=6, null=True, blank=True)
    theta = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    vega = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)

    class Meta:
        db_table = "nifty_option_snapshot"
        ordering = ["expiry_date", "strike_price", "option_type"]
        indexes = [
            models.Index(fields=["expiry_date", "-captured_at"], name="idx_nifty_opt_exp_cap"),
            models.Index(fields=["-captured_at", "expiry_date", "strike_price"], name="idx_nifty_opt_cap_exp_str"),
        ]


class NiftyOptionChainSummary(models.Model):
    captured_at = models.DateTimeField(db_index=True)
    expiry_date = models.DateField(db_index=True)
    expiry_type = models.CharField(max_length=16, default="WEEKLY")
    spot_price = models.DecimalField(max_digits=14, decimal_places=4)
    futures_price = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    india_vix = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    atm_strike = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    atm_straddle_price = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    ce_total_oi = models.BigIntegerField(default=0)
    pe_total_oi = models.BigIntegerField(default=0)
    ce_oi_change = models.BigIntegerField(default=0)
    pe_oi_change = models.BigIntegerField(default=0)
    pcr_oi = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    pcr_volume = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    max_pain_strike = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    ce_max_oi_strike = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    pe_max_oi_strike = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    avg_atm_iv = models.DecimalField(max_digits=10, decimal_places=4, null=True, blank=True)
    contract_count = models.PositiveIntegerField(default=0)

    class Meta:
        db_table = "nifty_option_chain_summary"
        ordering = ["-captured_at", "expiry_date"]
        indexes = [
            models.Index(fields=["expiry_date", "-captured_at"], name="idx_nifty_optsum_exp_cap"),
        ]


class NiftyRefreshRun(models.Model):
    STATUS_RUNNING = "RUNNING"
    STATUS_OK = "OK"
    STATUS_ERROR = "ERROR"

    started_at = models.DateTimeField(auto_now_add=True, db_index=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=16, default=STATUS_RUNNING, db_index=True)
    trigger = models.CharField(max_length=24, default="MANUAL")
    candles_1m_saved = models.IntegerField(default=0)
    aggregates_saved = models.IntegerField(default=0)
    options_saved = models.IntegerField(default=0)
    current_fut_symbol = models.CharField(max_length=64, blank=True, default="")
    next_fut_symbol = models.CharField(max_length=64, blank=True, default="")
    message = models.TextField(blank=True, default="")

    class Meta:
        db_table = "nifty_refresh_run"
        ordering = ["-started_at"]


class NiftyBacktestRun(models.Model):
    """Isolated NIFTY backtesting runs (Phase 2 — Futures/Tech & Option Strategies)."""

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    engine = models.CharField(max_length=32, default="TECHNICAL", db_index=True)  # TECHNICAL / OPTION
    strategy_name = models.CharField(max_length=128)
    timeframe = models.CharField(max_length=16, default="15m")
    params_json = models.JSONField(default=dict)
    metrics_json = models.JSONField(default=dict)
    trades_json = models.JSONField(default=list)

    class Meta:
        db_table = "nifty_backtest_run"
        ordering = ["-created_at"]


class NiftyPaperPosition(models.Model):
    """Isolated NIFTY paper-only trade log (Phase 2/3 — ZERO live broker orders)."""

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)
    source = models.CharField(max_length=32, default="STRATEGY", db_index=True)
    strategy_name = models.CharField(max_length=128, default="Manual Paper")
    instrument_symbol = models.CharField(max_length=64)
    side = models.CharField(max_length=8)  # BUY / SELL
    lots = models.PositiveIntegerField(default=1)
    lot_size = models.PositiveIntegerField(default=75)
    entry_price = models.DecimalField(max_digits=14, decimal_places=4)
    exit_price = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    stop_loss = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    target_price = models.DecimalField(max_digits=14, decimal_places=4, null=True, blank=True)
    status = models.CharField(max_length=16, default="OPEN", db_index=True)  # OPEN / CLOSED
    realized_pnl = models.DecimalField(max_digits=14, decimal_places=2, default=0)
    notes = models.TextField(blank=True, default="")

    class Meta:
        db_table = "nifty_paper_position"
        ordering = ["-created_at"]


class NiftyRlRun(models.Model):
    """Isolated NIFTY VIX+Options-Aware RL training & prediction runs (Phase 3)."""

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    timeframe = models.CharField(max_length=16, default="1h")
    mode = models.CharField(max_length=32, default="long_only")
    timesteps = models.IntegerField(default=50000)
    status = models.CharField(max_length=24, default="PENDING", db_index=True)
    model_path = models.CharField(max_length=255, blank=True, default="")
    metrics_json = models.JSONField(default=dict)

    class Meta:
        db_table = "nifty_rl_run"
        ordering = ["-created_at"]
