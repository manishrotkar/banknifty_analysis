from django.db import models


class HistoricalOptionContract(models.Model):
    """Inventory and recovery status for one expired option contract."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        DOWNLOADED = "downloaded", "Downloaded"
        NO_DATA = "no_data", "No data"
        FAILED = "failed", "Failed"

    underlying_symbol = models.CharField(max_length=64, db_index=True)
    expiry_date = models.DateField(db_index=True)
    option_symbol = models.CharField(max_length=128, unique=True)
    fy_token = models.CharField(max_length=64)
    strike_price = models.DecimalField(max_digits=14, decimal_places=4)
    option_type = models.CharField(
        max_length=2,
        choices=[("CE", "Call"), ("PE", "Put")],
    )

    first_snapshot_at = models.DateTimeField(null=True, blank=True)
    last_snapshot_at = models.DateTimeField(null=True, blank=True)

    request_from = models.DateField()
    request_to = models.DateField()
    resolution = models.CharField(max_length=5, default="5")

    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )
    attempts = models.PositiveIntegerField(default=0)
    candles_received = models.PositiveIntegerField(default=0)
    last_attempt_at = models.DateTimeField(null=True, blank=True)
    last_error = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "historical_option_contract"
        ordering = ["underlying_symbol", "expiry_date", "option_symbol"]
        indexes = [
            models.Index(
                fields=["status", "underlying_symbol"],
                name="hist_contract_status_idx",
            ),
            models.Index(
                fields=["underlying_symbol", "expiry_date"],
                name="hist_contract_under_exp_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(option_type__in=["CE", "PE"]),
                name="hist_contract_type_valid",
            ),
            models.CheckConstraint(
                condition=models.Q(request_from__lte=models.F("request_to")),
                name="hist_contract_date_range_valid",
            ),
        ]

    def __str__(self):
        return f"{self.option_symbol} ({self.expiry_date})"


class HistoricalOptionCandle(models.Model):
    """Historical OHLCV, OI, IV and Greeks for one option contract."""

    contract = models.ForeignKey(
        HistoricalOptionContract,
        on_delete=models.CASCADE,
        related_name="candles",
    )
    resolution = models.CharField(max_length=5, default="5")

    # Preserve the exact provider epoch and its timezone-aware interpretation.
    timestamp_epoch = models.BigIntegerField()
    timestamp = models.DateTimeField()

    open = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    high = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    low = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    close = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    volume = models.BigIntegerField(null=True, blank=True)
    open_interest = models.BigIntegerField(null=True, blank=True)

    implied_volatility = models.DecimalField(
        max_digits=16, decimal_places=8, null=True, blank=True
    )
    delta = models.DecimalField(
        max_digits=16, decimal_places=10, null=True, blank=True
    )
    gamma = models.DecimalField(
        max_digits=16, decimal_places=10, null=True, blank=True
    )
    theta = models.DecimalField(
        max_digits=16, decimal_places=10, null=True, blank=True
    )
    vega = models.DecimalField(
        max_digits=16, decimal_places=10, null=True, blank=True
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "historical_option_candle"
        ordering = ["contract_id", "timestamp_epoch"]
        constraints = [
            models.UniqueConstraint(
                fields=["contract", "resolution", "timestamp_epoch"],
                name="uq_hist_option_candle_time",
            ),
            models.CheckConstraint(
                condition=models.Q(volume__isnull=True) | models.Q(volume__gte=0),
                name="hist_candle_volume_nonneg",
            ),
            models.CheckConstraint(
                condition=models.Q(open_interest__isnull=True)
                | models.Q(open_interest__gte=0),
                name="hist_candle_oi_nonneg",
            ),
        ]
        indexes = [
            models.Index(
                fields=["contract", "timestamp"],
                name="hist_candle_contract_time_idx",
            ),
            models.Index(
                fields=["timestamp"],
                name="hist_candle_time_idx",
            ),
        ]

    def __str__(self):
        return f"{self.contract.option_symbol} @ {self.timestamp}"


class HistoricalOptionRequest(models.Model):
    """Audit trail for every historical F&O API request attempt."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        SUCCEEDED = "succeeded", "Succeeded"
        NO_DATA = "no_data", "No data"
        FAILED = "failed", "Failed"

    contract = models.ForeignKey(
        HistoricalOptionContract,
        on_delete=models.CASCADE,
        related_name="requests",
    )

    resolution = models.CharField(max_length=5, default="5")
    range_from = models.DateField()
    range_to = models.DateField()

    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )

    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    candles_received = models.PositiveIntegerField(default=0)
    candles_inserted = models.PositiveIntegerField(default=0)
    candles_duplicated = models.PositiveIntegerField(default=0)

    response_code = models.CharField(max_length=32, blank=True, default="")
    response_message = models.TextField(blank=True, default="")
    error_details = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "historical_option_request"
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["contract", "created_at"],
                name="hist_request_contract_idx",
            ),
            models.Index(
                fields=["status", "created_at"],
                name="hist_request_status_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(range_from__lte=models.F("range_to")),
                name="hist_request_date_range_valid",
            ),
        ]

    def __str__(self):
        return (
            f"{self.contract.option_symbol} "
            f"{self.range_from}–{self.range_to} [{self.status}]"
        )
