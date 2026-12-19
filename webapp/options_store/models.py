
from django.db import models


class OptionChainSnapshot(models.Model):
    """Immutable snapshot of one Fyers option contract at an observation time."""

    underlying_symbol = models.CharField(max_length=64)
    underlying_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )

    expiry_date = models.DateField()
    observed_at = models.DateTimeField()
    option_symbol = models.CharField(max_length=128)
    fy_token = models.CharField(max_length=64, blank=True, default="")

    strike_price = models.DecimalField(max_digits=14, decimal_places=4)
    option_type = models.CharField(max_length=2)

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
    previous_open_interest = models.BigIntegerField(null=True, blank=True)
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
        db_table = "options_chain_snapshot"
        indexes = [
            models.Index(
                fields=["underlying_symbol", "expiry_date", "observed_at"],
                name="opts_under_exp_time_idx",
            ),
            models.Index(
                fields=["underlying_symbol", "observed_at"],
                name="opts_under_time_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(option_type__in=["CE", "PE"]),
                name="opts_snapshot_type_valid",
            ),
            models.CheckConstraint(
                condition=models.Q(volume__isnull=True) | models.Q(volume__gte=0),
                name="opts_snapshot_volume_nonneg",
            ),
            models.CheckConstraint(
                condition=models.Q(open_interest__isnull=True)
                | models.Q(open_interest__gte=0),
                name="opts_snapshot_oi_nonneg",
            ),
            models.UniqueConstraint(
                fields=[
                    "underlying_symbol",
                    "expiry_date",
                    "observed_at",
                    "strike_price",
                    "option_type",
                ],
                name="uq_opts_contract_snapshot",
            ),
        ]

    def __str__(self):
        return (
            f"{self.underlying_symbol} {self.expiry_date} "
            f"{self.strike_price} {self.option_type} @ {self.observed_at}"
        )


class OptionChainAggregateSnapshot(models.Model):
    """FYERS aggregate OI snapshot for one underlying and expiry."""

    underlying_symbol = models.CharField(max_length=64)
    underlying_price = models.DecimalField(
        max_digits=18, decimal_places=6, null=True, blank=True
    )
    expiry_date = models.DateField()
    observed_at = models.DateTimeField()
    call_oi = models.BigIntegerField()
    put_oi = models.BigIntegerField()
    source = models.CharField(max_length=32, default="FYERS")

    class Meta:
        db_table = "options_chain_aggregate_snapshot"
        constraints = [
            models.UniqueConstraint(
                fields=["underlying_symbol", "expiry_date", "observed_at"],
                name="uq_opts_aggregate_snapshot",
            ),
            models.CheckConstraint(
                condition=models.Q(call_oi__gte=0),
                name="opts_aggregate_call_oi_nonneg",
            ),
            models.CheckConstraint(
                condition=models.Q(put_oi__gte=0),
                name="opts_aggregate_put_oi_nonneg",
            ),
        ]
        indexes = [
            models.Index(
                fields=["underlying_symbol", "expiry_date", "observed_at"],
                name="opts_agg_under_exp_time_idx",
            ),
        ]

    def __str__(self):
        return (
            f"{self.underlying_symbol} {self.expiry_date} "
            f"aggregate @ {self.observed_at}"
        )
