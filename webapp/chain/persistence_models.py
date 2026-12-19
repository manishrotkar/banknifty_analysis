"""Persistent market-data models.

These Django ORM models are separate from models.py, which contains
the existing strategy-builder dataclasses. No broker order functionality.
"""

from django.db import models
from django.db.models import Q


class MarketInstrument(models.Model):
    """Verified instrument metadata from a market-data provider."""

    symbol = models.CharField(max_length=64)
    exchange = models.CharField(max_length=16, default="NSE")
    instrument_type = models.CharField(max_length=24)
    provider = models.CharField(max_length=32, default="FYERS")
    provider_symbol = models.CharField(max_length=128, blank=True, default="")
    provider_token = models.CharField(max_length=128, blank=True, default="")
    underlying_symbol = models.CharField(max_length=64, blank=True, default="")
    expiry_date = models.DateField(null=True, blank=True)
    strike_price = models.DecimalField(
        max_digits=14, decimal_places=4, null=True, blank=True
    )
    option_type = models.CharField(max_length=2, blank=True, default="")
    lot_size = models.PositiveIntegerField(null=True, blank=True)
    strike_step = models.DecimalField(
        max_digits=12, decimal_places=4, null=True, blank=True
    )
    is_active = models.BooleanField(default=True)
    metadata_verified = models.BooleanField(default=False)
    metadata_source = models.CharField(max_length=255, blank=True, default="")
    metadata_updated_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "market_instrument"
        constraints = [
            models.UniqueConstraint(
                fields=["provider", "exchange", "provider_symbol"],
                name="uq_instrument_provider_symbol",
            ),
            models.CheckConstraint(
                condition=Q(lot_size__isnull=True) | Q(lot_size__gt=0),
                name="ck_instrument_lot_positive",
            ),
            models.CheckConstraint(
                condition=Q(strike_step__isnull=True) | Q(strike_step__gt=0),
                name="ck_instrument_step_positive",
            ),
        ]
        indexes = [
            models.Index(fields=["symbol", "instrument_type"]),
            models.Index(fields=["underlying_symbol", "expiry_date"]),
        ]

    def __str__(self):
        return f"{self.exchange}:{self.symbol} ({self.instrument_type})"


class HistoricalCandle(models.Model):
    """One OHLCV/OI candle for an instrument and timeframe."""

    instrument = models.ForeignKey(
        MarketInstrument, on_delete=models.PROTECT, related_name="candles"
    )
    timeframe = models.CharField(max_length=12)
    timestamp = models.DateTimeField()
    open_price = models.DecimalField(max_digits=18, decimal_places=6)
    high_price = models.DecimalField(max_digits=18, decimal_places=6)
    low_price = models.DecimalField(max_digits=18, decimal_places=6)
    close_price = models.DecimalField(max_digits=18, decimal_places=6)
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    source = models.CharField(max_length=32, default="FYERS")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "historical_candle"
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "timeframe", "timestamp"],
                name="uq_candle_instrument_tf_time",
            ),
            models.CheckConstraint(
                condition=(
                    Q(high_price__gte=models.F("low_price"))
                    & Q(high_price__gte=models.F("open_price"))
                    & Q(high_price__gte=models.F("close_price"))
                    & Q(low_price__lte=models.F("open_price"))
                    & Q(low_price__lte=models.F("close_price"))
                ),
                name="ck_candle_ohlc_valid",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="ck_candle_volume_nonnegative",
            ),
            models.CheckConstraint(
                condition=Q(open_interest__isnull=True) | Q(open_interest__gte=0),
                name="ck_candle_oi_nonnegative",
            ),
        ]
        indexes = [
            models.Index(fields=["instrument", "timeframe", "timestamp"]),
        ]

    def __str__(self):
        return f"{self.instrument.symbol} {self.timeframe} {self.timestamp}"


class OptionChainSnapshot(models.Model):
    """One option contract observation at a specific market timestamp."""

    instrument = models.ForeignKey(
        MarketInstrument, on_delete=models.PROTECT, related_name="option_snapshots"
    )
    underlying_symbol = models.CharField(max_length=64)
    expiry_date = models.DateField()
    observed_at = models.DateTimeField()
    strike_price = models.DecimalField(max_digits=14, decimal_places=4)
    option_type = models.CharField(max_length=2)
    underlying_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )
    last_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )
    bid_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )
    ask_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    oi_change = models.BigIntegerField(null=True, blank=True)
    implied_volatility = models.DecimalField(
        max_digits=12, decimal_places=6, null=True, blank=True
    )
    delta = models.DecimalField(
        max_digits=12, decimal_places=8, null=True, blank=True
    )
    gamma = models.DecimalField(
        max_digits=12, decimal_places=8, null=True, blank=True
    )
    theta = models.DecimalField(
        max_digits=12, decimal_places=8, null=True, blank=True
    )
    vega = models.DecimalField(
        max_digits=12, decimal_places=8, null=True, blank=True
    )
    source = models.CharField(max_length=32, default="FYERS")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "option_chain_snapshot"
        constraints = [
            models.UniqueConstraint(
                fields=[
                    "instrument",
                    "observed_at",
                    "strike_price",
                    "option_type",
                ],
                name="uq_option_snapshot_contract_time",
            ),
            models.CheckConstraint(
                condition=Q(option_type__in=["CE", "PE"]),
                name="ck_option_snapshot_type",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="ck_option_snapshot_volume_nonnegative",
            ),
            models.CheckConstraint(
                condition=Q(open_interest__isnull=True) | Q(open_interest__gte=0),
                name="ck_option_snapshot_oi_nonnegative",
            ),
        ]
        indexes = [
            models.Index(fields=["underlying_symbol", "expiry_date", "observed_at"]),
            models.Index(fields=["instrument", "observed_at"]),
        ]

    def __str__(self):
        return (
            f"{self.underlying_symbol} {self.expiry_date} "
            f"{self.strike_price} {self.option_type} {self.observed_at}"
        )


class DataUpdateRun(models.Model):
    """Audit trail for manual or scheduled data update attempts."""

    DATASETS = [
        ("instruments", "Instruments"),
        ("candles", "Historical candles"),
        ("options", "Option chain"),
        ("all", "All datasets"),
    ]
    STATUSES = [
        ("running", "Running"),
        ("success", "Success"),
        ("partial", "Partial success"),
        ("failed", "Failed"),
    ]

    dataset = models.CharField(max_length=20, choices=DATASETS)
    provider = models.CharField(max_length=32, default="FYERS")
    status = models.CharField(max_length=12, choices=STATUSES, default="running")
    started_at = models.DateTimeField()
    finished_at = models.DateTimeField(null=True, blank=True)
    records_seen = models.PositiveIntegerField(default=0)
    records_inserted = models.PositiveIntegerField(default=0)
    records_updated = models.PositiveIntegerField(default=0)
    records_skipped = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, default="")
    details = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "data_update_run"
        indexes = [
            models.Index(fields=["dataset", "started_at"]),
            models.Index(fields=["status", "started_at"]),
        ]

    def __str__(self):
        return f"{self.dataset}: {self.status} at {self.started_at}"
