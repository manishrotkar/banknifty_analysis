from django.db import models
from django.db.models import Q


class PredictionInstrument(models.Model):
    """Underlying index or stock used by the prediction system."""

    INDEX = "INDEX"
    STOCK = "STOCK"

    INSTRUMENT_TYPES = [
        (INDEX, "Index"),
        (STOCK, "Stock"),
    ]

    symbol = models.CharField(max_length=32, unique=True)
    exchange = models.CharField(max_length=16, default="NSE")
    instrument_type = models.CharField(
        max_length=10, choices=INSTRUMENT_TYPES
    )
    provider_symbol = models.CharField(max_length=80, blank=True)
    is_active = models.BooleanField(default=True)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_instrument"
        ordering = ["symbol"]

    def __str__(self):
        return self.symbol


class PredictionFutureContract(models.Model):
    """One specific futures expiry; never merge different expiries."""

    underlying = models.ForeignKey(
        PredictionInstrument,
        on_delete=models.PROTECT,
        related_name="future_contracts",
    )
    symbol = models.CharField(max_length=80, unique=True)
    provider_symbol = models.CharField(max_length=100)
    provider_token = models.CharField(max_length=64, blank=True)
    expiry_date = models.DateField()
    lot_size = models.PositiveIntegerField(null=True, blank=True)
    is_active = models.BooleanField(default=True)
    is_current = models.BooleanField(default=False)
    is_next = models.BooleanField(default=False)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_future_contract"
        ordering = ["underlying__symbol", "expiry_date"]
        constraints = [
            models.UniqueConstraint(
                fields=["underlying", "expiry_date"],
                name="pred_future_under_exp_uniq",
            ),
            models.CheckConstraint(
                condition=~(Q(is_current=True) & Q(is_next=True)),
                name="pred_future_role_exclusive",
            ),
            models.UniqueConstraint(
                fields=["underlying"],
                condition=Q(is_current=True),
                name="pred_one_current_future",
            ),
            models.UniqueConstraint(
                fields=["underlying"],
                condition=Q(is_next=True),
                name="pred_one_next_future",
            ),
        ]
        indexes = [
            models.Index(
                fields=["underlying", "expiry_date"],
                name="pred_future_exp_idx",
            ),
        ]

    def __str__(self):
        return f"{self.symbol} ({self.expiry_date})"


class PredictionFutureCandle(models.Model):
    """Raw completed or provisional futures candle."""

    contract = models.ForeignKey(
        PredictionFutureContract,
        on_delete=models.PROTECT,
        related_name="candles",
    )
    timestamp = models.DateTimeField()
    open = models.DecimalField(max_digits=20, decimal_places=6)
    high = models.DecimalField(max_digits=20, decimal_places=6)
    low = models.DecimalField(max_digits=20, decimal_places=6)
    close = models.DecimalField(max_digits=20, decimal_places=6)
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    source = models.CharField(max_length=24, default="FYERS")
    is_complete = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_future_candle"
        ordering = ["contract_id", "timestamp"]
        constraints = [
            models.UniqueConstraint(
                fields=["contract", "timestamp"],
                name="pred_future_candle_uniq",
            ),
            models.CheckConstraint(
                condition=Q(high__gte=models.F("low")),
                name="pred_future_candle_hl",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="pred_future_candle_vol",
            ),
            models.CheckConstraint(
                condition=Q(open_interest__isnull=True)
                | Q(open_interest__gte=0),
                name="pred_future_candle_oi",
            ),
        ]


class PredictionFutureCandle1m(models.Model):
    """Dedicated raw 1-minute futures candles."""

    contract = models.ForeignKey(
        PredictionFutureContract,
        on_delete=models.PROTECT,
        related_name="candles_1m",
    )
    timestamp = models.DateTimeField()
    open = models.DecimalField(max_digits=20, decimal_places=6)
    high = models.DecimalField(max_digits=20, decimal_places=6)
    low = models.DecimalField(max_digits=20, decimal_places=6)
    close = models.DecimalField(max_digits=20, decimal_places=6)
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    source = models.CharField(max_length=24, default="FYERS")
    is_complete = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_future_candle_1m"
        ordering = ["contract_id", "timestamp"]
        constraints = [
            models.UniqueConstraint(
                fields=["contract", "timestamp"],
                name="pred_future_1m_uniq",
            ),
            models.CheckConstraint(
                condition=Q(high__gte=models.F("low")),
                name="pred_future_1m_hl",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="pred_future_1m_vol",
            ),
            models.CheckConstraint(
                condition=(
                    Q(open_interest__isnull=True)
                    | Q(open_interest__gte=0)
                ),
                name="pred_future_1m_oi",
            ),
        ]


class PredictionIndexCandle(models.Model):
    """BANKNIFTY index candles, independent of futures contracts."""

    instrument = models.ForeignKey(
        PredictionInstrument,
        on_delete=models.PROTECT,
        related_name="index_candles",
    )
    timestamp = models.DateTimeField()
    open = models.DecimalField(max_digits=20, decimal_places=6)
    high = models.DecimalField(max_digits=20, decimal_places=6)
    low = models.DecimalField(max_digits=20, decimal_places=6)
    close = models.DecimalField(max_digits=20, decimal_places=6)
    volume = models.BigIntegerField(null=True, blank=True)
    source = models.CharField(max_length=24, default="FYERS")
    is_complete = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_index_candle"
        ordering = ["instrument_id", "timestamp"]
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "timestamp"],
                name="pred_index_candle_uniq",
            ),
            models.CheckConstraint(
                condition=Q(high__gte=models.F("low")),
                name="pred_index_candle_hl",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="pred_index_candle_vol",
            ),
        ]



class PredictionOptionContract(models.Model):
    """One CE or PE contract for a particular expiry and strike."""

    CALL = "CE"
    PUT = "PE"

    OPTION_TYPES = [
        (CALL, "Call"),
        (PUT, "Put"),
    ]

    underlying = models.ForeignKey(
        PredictionInstrument,
        on_delete=models.PROTECT,
        related_name="option_contracts",
    )
    expiry_date = models.DateField()
    strike_price = models.DecimalField(max_digits=16, decimal_places=4)
    option_type = models.CharField(max_length=2, choices=OPTION_TYPES)
    option_symbol = models.CharField(max_length=128, unique=True)
    provider_token = models.CharField(max_length=64, blank=True)
    lot_size = models.PositiveIntegerField(null=True, blank=True)
    is_active = models.BooleanField(default=True)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_option_contract"
        ordering = [
            "underlying__symbol", "expiry_date",
            "strike_price", "option_type",
        ]
        constraints = [
            models.UniqueConstraint(
                fields=[
                    "underlying", "expiry_date",
                    "strike_price", "option_type",
                ],
                name="pred_option_contract_uniq",
            ),
        ]
        indexes = [
            models.Index(
                fields=["underlying", "expiry_date", "option_type"],
                name="pred_option_lookup_idx",
            ),
        ]


class PredictionOptionSnapshot(models.Model):
    """Timestamped option market data used by historical predictions."""

    contract = models.ForeignKey(
        PredictionOptionContract,
        on_delete=models.PROTECT,
        related_name="snapshots",
    )
    observed_at = models.DateTimeField()
    underlying_price = models.DecimalField(
        max_digits=20, decimal_places=6, null=True, blank=True
    )
    last_price = models.DecimalField(
        max_digits=20, decimal_places=6, null=True, blank=True
    )
    bid_price = models.DecimalField(
        max_digits=20, decimal_places=6, null=True, blank=True
    )
    ask_price = models.DecimalField(
        max_digits=20, decimal_places=6, null=True, blank=True
    )
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    previous_open_interest = models.BigIntegerField(null=True, blank=True)
    oi_change = models.BigIntegerField(null=True, blank=True)
    implied_volatility = models.DecimalField(
        max_digits=14, decimal_places=6, null=True, blank=True
    )
    delta = models.DecimalField(
        max_digits=14, decimal_places=8, null=True, blank=True
    )
    gamma = models.DecimalField(
        max_digits=14, decimal_places=8, null=True, blank=True
    )
    theta = models.DecimalField(
        max_digits=14, decimal_places=8, null=True, blank=True
    )
    vega = models.DecimalField(
        max_digits=14, decimal_places=8, null=True, blank=True
    )
    source = models.CharField(max_length=24, default="FYERS")
    raw_data = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "prediction_option_snapshot"
        ordering = ["contract_id", "observed_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["contract", "observed_at"],
                name="pred_option_snapshot_uniq",
            ),
            models.CheckConstraint(
                condition=Q(volume__isnull=True) | Q(volume__gte=0),
                name="pred_option_snapshot_vol",
            ),
            models.CheckConstraint(
                condition=Q(open_interest__isnull=True)
                | Q(open_interest__gte=0),
                name="pred_option_snapshot_oi",
            ),
        ]


class PredictionAggregateCandle(models.Model):
    """Resampled candle for a futures contract or index instrument."""

    timeframe = models.CharField(
        max_length=4,
        choices=[
            ("5m", "5 Minutes"),
            ("15m", "15 Minutes"),
            ("1h", "1 Hour"),
            ("2h", "2 Hours"),
            ("1d", "Daily"),
        ],
    )
    instrument = models.ForeignKey(
        PredictionInstrument,
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="aggregate_candles",
    )
    future_contract = models.ForeignKey(
        PredictionFutureContract,
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="aggregate_candles",
    )
    timestamp = models.DateTimeField()
    open = models.DecimalField(max_digits=20, decimal_places=6)
    high = models.DecimalField(max_digits=20, decimal_places=6)
    low = models.DecimalField(max_digits=20, decimal_places=6)
    close = models.DecimalField(max_digits=20, decimal_places=6)
    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)
    source_candle_count = models.PositiveSmallIntegerField(default=0)
    is_complete = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_aggregate_candle"
        constraints = [
            models.CheckConstraint(
                condition=(
                    Q(instrument__isnull=False, future_contract__isnull=True)
                    | Q(instrument__isnull=True, future_contract__isnull=False)
                ),
                name="pred_aggregate_one_source",
            ),
            models.UniqueConstraint(
                fields=["instrument", "timeframe", "timestamp"],
                condition=Q(instrument__isnull=False),
                name="pred_aggregate_index_uniq",
            ),
            models.UniqueConstraint(
                fields=["future_contract", "timeframe", "timestamp"],
                condition=Q(future_contract__isnull=False),
                name="pred_aggregate_future_uniq",
            ),
        ]
        indexes = [
            models.Index(
                fields=["timeframe", "timestamp"],
                name="pred_aggregate_time_idx",
            ),
        ]


class PredictionCollectionCheckpoint(models.Model):
    """Durable recovery state for each independently collected stream."""

    stream_key = models.CharField(max_length=160, unique=True)
    last_completed_at = models.DateTimeField(null=True, blank=True)
    last_reconciled_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=24, default="PENDING")
    last_error = models.TextField(blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "prediction_collection_checkpoint"


class PredictionSnapshot(models.Model):
    """Immutable record of the inputs and weighted forecast at one time."""

    HORIZONS = [
        ("5m", "5 Minutes"),
        ("15m", "15 Minutes"),
        ("1h", "1 Hour"),
        ("2h", "2 Hours"),
        ("1d", "Daily"),
    ]

    instrument = models.ForeignKey(
        PredictionInstrument,
        on_delete=models.PROTECT,
        related_name="predictions",
    )
    observed_at = models.DateTimeField()
    horizon = models.CharField(max_length=3, choices=HORIZONS)
    score = models.DecimalField(max_digits=7, decimal_places=3)
    direction = models.CharField(max_length=12)
    feature_values = models.JSONField(default=dict)
    component_scores = models.JSONField(default=dict)
    component_weights = models.JSONField(default=dict)
    model_version = models.CharField(max_length=64, default="baseline")
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "prediction_snapshot"
        constraints = [
            models.UniqueConstraint(
                fields=["instrument", "observed_at", "horizon"],
                name="pred_snapshot_time_uniq",
            ),
            models.CheckConstraint(
                condition=Q(score__gte=-100, score__lte=100),
                name="pred_snapshot_score_range",
            ),
        ]
        indexes = [
            models.Index(
                fields=["instrument", "horizon", "observed_at"],
                name="pred_snapshot_lookup_idx",
            ),
        ]


class PredictionOutcome(models.Model):
    """Actual result measured after a forecast horizon has elapsed."""

    prediction = models.OneToOneField(
        PredictionSnapshot,
        on_delete=models.PROTECT,
        related_name="outcome",
    )
    reference_price = models.DecimalField(
        max_digits=20, decimal_places=6
    )
    actual_price = models.DecimalField(
        max_digits=20, decimal_places=6
    )
    actual_return_pct = models.DecimalField(
        max_digits=14, decimal_places=6
    )
    actual_direction = models.CharField(max_length=12)
    evaluated_at = models.DateTimeField()
    metadata = models.JSONField(default=dict, blank=True)

    class Meta:
        db_table = "prediction_outcome"
