from datetime import datetime, time, timezone as dt_timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.db.models import Q

from prediction_store.models import (
    PredictionInstrument,
    PredictionFutureContract,
    PredictionFutureCandle1m,
    PredictionIndexCandle,
    PredictionAggregateCandle,
)


DB = "prediction"
IST = ZoneInfo("Asia/Kolkata")
SESSION_START = 9 * 60 + 15
SESSION_END = 15 * 60 + 40
DAILY_EXPECTED = 385
PRICE_QUANTUM = Decimal("0.000001")

TIMEFRAMES = {
    "5m": ("5min", 5),
    "15m": ("15min", 15),
    "1h": ("1h", 60),
}


def decimal_value(value):
    if pd.isna(value):
        return None
    return Decimal(str(value)).quantize(PRICE_QUANTUM)


def aggregate_group(group):
    oi = group["open_interest"].dropna()
    volume = group["volume"].sum(min_count=1)

    return {
        "open": group["open"].iloc[0],
        "high": group["high"].max(),
        "low": group["low"].min(),
        "close": group["close"].iloc[-1],
        "volume": volume,
        "open_interest": oi.iloc[-1] if not oi.empty else None,
        "source_candle_count": len(group),
    }


def build_rows(contract, df):
    rows = []

    for timeframe, (rule, expected_count) in TIMEFRAMES.items():
        result = df.resample(
            rule,
            origin="start_day",
            offset="9h15min",
            label="left",
            closed="left",
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": lambda s: s.sum(min_count=1),
            "open_interest": "last",
        })

        counts = df["close"].resample(
            rule,
            origin="start_day",
            offset="9h15min",
            label="left",
            closed="left",
        ).count()

        for timestamp, values in result.iterrows():
            count = int(counts.loc[timestamp])
            if count == 0:
                continue

            if timeframe == "15m" and timestamp.hour == 15 and timestamp.minute == 30:
                complete = count == 10
            elif timeframe == "1h" and timestamp.hour == 15 and timestamp.minute == 15:
                complete = count == 25
            else:
                complete = count == expected_count

            rows.append((
                timeframe,
                timestamp,
                values,
                count,
                complete,
            ))

    # Daily bars are grouped by Indian trading date and labelled 09:15 IST.
    for session_day, group in df.groupby(df.index.normalize(), sort=True):
        values = aggregate_group(group)
        timestamp = session_day + pd.Timedelta(
            minutes=SESSION_START
        )
        count = values["source_candle_count"]

        rows.append((
            "1d",
            timestamp,
            values,
            count,
            count == DAILY_EXPECTED,
        ))

    objects = []

    for timeframe, timestamp, values, count, complete in rows:
        ts_utc = timestamp.tz_convert("UTC").to_pydatetime()

        objects.append(
            PredictionAggregateCandle(
                future_contract=contract,
                timeframe=timeframe,
                timestamp=ts_utc,
                open=decimal_value(values["open"]),
                high=decimal_value(values["high"]),
                low=decimal_value(values["low"]),
                close=decimal_value(values["close"]),
                volume=(
                    int(values["volume"])
                    if not pd.isna(values["volume"])
                    else None
                ),
                open_interest=(
                    int(values["open_interest"])
                    if not pd.isna(values["open_interest"])
                    else None
                ),
                source_candle_count=count,
                is_complete=complete,
            )
        )

    return objects


INDEX_PROVIDER_SYMBOL = "NSE:NIFTYBANK-INDEX"
INDEX_SESSION_END = 15 * 60 + 30
INDEX_DAILY_EXPECTED = 75

INDEX_TIMEFRAMES = {
    "5m": ("5min", 1),
    "15m": ("15min", 3),
    "1h": ("1h", 12),
}


def build_index_rows(instrument, df):
    """Build 5m, 15m, 1h and daily aggregates from index 5m candles."""
    rows = []

    for timeframe, (rule, expected_count) in INDEX_TIMEFRAMES.items():
        resampler = df.resample(
            rule,
            origin="start_day",
            offset="9h15min",
            label="left",
            closed="left",
        )

        result = resampler.agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": lambda series: series.sum(min_count=1),
        })
        counts = resampler["close"].count()

        for timestamp, values in result.iterrows():
            count = int(counts.loc[timestamp])
            if count == 0:
                continue

            if (
                timeframe == "1h"
                and timestamp.hour == 15
                and timestamp.minute == 15
            ):
                complete = count == 3
            else:
                complete = count == expected_count

            rows.append((timeframe, timestamp, values, count, complete))

    for session_day, group in df.groupby(df.index.normalize(), sort=True):
        count = len(group)
        values = {
            "open": group["open"].iloc[0],
            "high": group["high"].max(),
            "low": group["low"].min(),
            "close": group["close"].iloc[-1],
            "volume": group["volume"].sum(min_count=1),
        }
        timestamp = session_day + pd.Timedelta(minutes=SESSION_START)

        rows.append((
            "1d",
            timestamp,
            values,
            count,
            count == INDEX_DAILY_EXPECTED,
        ))

    objects = []
    for timeframe, timestamp, values, count, complete in rows:
        objects.append(
            PredictionAggregateCandle(
                instrument=instrument,
                timeframe=timeframe,
                timestamp=timestamp.tz_convert("UTC").to_pydatetime(),
                open=decimal_value(values["open"]),
                high=decimal_value(values["high"]),
                low=decimal_value(values["low"]),
                close=decimal_value(values["close"]),
                volume=(
                    int(values["volume"])
                    if not pd.isna(values["volume"])
                    else None
                ),
                open_interest=None,
                source_candle_count=count,
                is_complete=complete,
            )
        )

    return objects


def persist_index_aggregates(instrument, candidates, apply):
    """Insert missing aggregates and refresh incomplete ones only."""
    existing_rows = list(
        PredictionAggregateCandle.objects.using(DB)
        .filter(instrument_id=instrument.pk)
    )

    existing_map = {
        (
            obj.timeframe,
            obj.timestamp.astimezone(dt_timezone.utc),
        ): obj
        for obj in existing_rows
    }

    missing = []
    refresh_incomplete = []

    for obj in candidates:
        key = (obj.timeframe, obj.timestamp)
        current = existing_map.get(key)

        if current is None:
            missing.append(obj)
        elif not current.is_complete:
            current.open = obj.open
            current.high = obj.high
            current.low = obj.low
            current.close = obj.close
            current.volume = obj.volume
            current.open_interest = None
            current.source_candle_count = obj.source_candle_count
            current.is_complete = obj.is_complete
            refresh_incomplete.append(current)

    if apply and (missing or refresh_incomplete):
        with transaction.atomic(using=DB):
            if missing:
                PredictionAggregateCandle.objects.using(DB).bulk_create(
                    missing,
                    batch_size=2000,
                    ignore_conflicts=True,
                )

            if refresh_incomplete:
                PredictionAggregateCandle.objects.using(DB).bulk_update(
                    refresh_incomplete,
                    fields=[
                        "open", "high", "low", "close",
                        "volume", "open_interest",
                        "source_candle_count", "is_complete",
                    ],
                    batch_size=2000,
                )

    return missing, refresh_incomplete, len(candidates) - len(missing)



class Command(BaseCommand):
    help = "Resample futures and BANKNIFTY index candles into prediction timeframes."

    def add_arguments(self, parser):
        parser.add_argument(
            "--contracts",
            choices=["all", "active"],
            default="all",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Insert missing aggregate candles.",
        )

    def handle(self, *args, **options):
        contracts_qs = PredictionFutureContract.objects.using(DB).all()

        if options["contracts"] == "active":
            contracts_qs = contracts_qs.filter(
                is_active=True
            ).filter(
                Q(is_current=True) | Q(is_next=True)
            )

        contracts = list(contracts_qs.order_by("provider_symbol"))

        self.stdout.write(f"Contracts selected: {len(contracts)}")
        self.stdout.write(
            "Mode: " + ("APPLY" if options["apply"] else "DRY RUN")
        )

        total_source = 0
        total_candidates = 0
        total_existing = 0
        total_incomplete = 0

        for contract in contracts:
            source_rows = list(
                PredictionFutureCandle1m.objects.using(DB)
                .filter(
                    contract_id=contract.pk,
                    is_complete=True,
                )
                .order_by("timestamp")
                .values(
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "open_interest",
                )
            )

            if not source_rows:
                continue

            df = pd.DataFrame(source_rows)
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], utc=True
            )
            df = df.set_index("timestamp").tz_convert("Asia/Kolkata")

            minute_of_day = df.index.hour * 60 + df.index.minute
            df = df[
                (minute_of_day >= SESSION_START)
                & (minute_of_day < SESSION_END)
            ]

            if df.empty:
                continue

            candidates = build_rows(contract, df)

            existing_rows = list(
                PredictionAggregateCandle.objects.using(DB)
                .filter(future_contract_id=contract.pk)
            )
            existing_map = {
                (
                    obj.timeframe,
                    obj.timestamp.astimezone(dt_timezone.utc),
                ): obj
                for obj in existing_rows
            }

            missing = []
            refresh_incomplete = []

            for obj in candidates:
                key = (obj.timeframe, obj.timestamp)
                current = existing_map.get(key)

                if current is None:
                    missing.append(obj)
                elif not current.is_complete:
                    current.open = obj.open
                    current.high = obj.high
                    current.low = obj.low
                    current.close = obj.close
                    current.volume = obj.volume
                    current.open_interest = obj.open_interest
                    current.source_candle_count = obj.source_candle_count
                    current.is_complete = obj.is_complete
                    refresh_incomplete.append(current)

            incomplete = sum(
                1 for obj in missing if not obj.is_complete
            )

            total_source += len(df)
            total_candidates += len(missing)
            total_existing += len(candidates) - len(missing)
            total_incomplete += incomplete

            if options["apply"] and (missing or refresh_incomplete):
                with transaction.atomic(using=DB):
                    if missing:
                        PredictionAggregateCandle.objects.using(DB).bulk_create(
                            missing,
                            batch_size=2000,
                            ignore_conflicts=True,
                        )
                    if refresh_incomplete:
                        PredictionAggregateCandle.objects.using(DB).bulk_update(
                            refresh_incomplete,
                            fields=[
                                "open", "high", "low", "close",
                                "volume", "open_interest",
                                "source_candle_count", "is_complete",
                            ],
                            batch_size=2000,
                        )

            counts = {}
            for obj in candidates:
                counts[obj.timeframe] = counts.get(obj.timeframe, 0) + 1

            self.stdout.write(
                f"{contract.provider_symbol}: "
                f"1m={len(df)}, "
                f"5m={counts.get('5m', 0)}, "
                f"15m={counts.get('15m', 0)}, "
                f"1h={counts.get('1h', 0)}, "
                f"1d={counts.get('1d', 0)}, "
                f"new={len(missing)}"
            )



        self.stdout.write("\n--- BANKNIFTY INDEX RESAMPLING ---")

        instrument = (
            PredictionInstrument.objects.using(DB)
            .filter(
                symbol="BANKNIFTY",
                provider_symbol=INDEX_PROVIDER_SYMBOL,
                instrument_type=PredictionInstrument.INDEX,
                is_active=True,
            )
            .first()
        )

        if instrument is None:
            raise CommandError(
                "Active BANKNIFTY index instrument not found "
                "for NSE:NIFTYBANK-INDEX."
            )

        index_source_rows = list(
            PredictionIndexCandle.objects.using(DB)
            .filter(
                instrument_id=instrument.pk,
                is_complete=True,
            )
            .order_by("timestamp")
            .values(
                "timestamp", "open", "high", "low", "close", "volume",
            )
        )

        index_source_count = 0
        index_new_count = 0
        index_refreshed_count = 0
        index_existing_count = 0
        index_incomplete_count = 0

        if index_source_rows:
            index_df = pd.DataFrame(index_source_rows)
            index_df["timestamp"] = pd.to_datetime(
                index_df["timestamp"], utc=True
            )
            index_df = index_df.set_index("timestamp").tz_convert(IST)

            minute_of_day = (
                index_df.index.hour * 60 + index_df.index.minute
            )
            index_df = index_df[
                (minute_of_day >= SESSION_START)
                & (minute_of_day < INDEX_SESSION_END)
            ]

            index_source_count = len(index_df)

            if not index_df.empty:
                index_candidates = build_index_rows(instrument, index_df)

                (
                    index_missing,
                    index_refreshed,
                    index_existing_count,
                ) = persist_index_aggregates(
                    instrument,
                    index_candidates,
                    options["apply"],
                )

                index_new_count = len(index_missing)
                index_refreshed_count = len(index_refreshed)
                index_incomplete_count = sum(
                    1 for obj in index_missing if not obj.is_complete
                )

                index_counts = {}
                for obj in index_candidates:
                    index_counts[obj.timeframe] = (
                        index_counts.get(obj.timeframe, 0) + 1
                    )

                self.stdout.write(
                    f"BANKNIFTY INDEX: 5m source={index_source_count}, "
                    f"5m={index_counts.get('5m', 0)}, "
                    f"15m={index_counts.get('15m', 0)}, "
                    f"1h={index_counts.get('1h', 0)}, "
                    f"1d={index_counts.get('1d', 0)}, "
                    f"new={index_new_count}, "
                    f"refreshed={index_refreshed_count}"
                )
            else:
                self.stdout.write(
                    "No completed BANKNIFTY index candles inside "
                    "the 09:15-15:30 IST session."
                )
        else:
            self.stdout.write(
                "No completed BANKNIFTY index source candles found."
            )

        self.stdout.write(
            f"Index source 5m candles: {index_source_count}"
        )
        self.stdout.write(
            f"Index existing aggregates: {index_existing_count}"
        )
        self.stdout.write(
            f"Index new aggregate candidates: {index_new_count}"
        )
        self.stdout.write(
            f"Index incomplete new aggregates: {index_incomplete_count}"
        )
        self.stdout.write(
            f"Index incomplete aggregates refreshed: {index_refreshed_count}"
        )

        self.stdout.write("\n--- SUMMARY ---")
        self.stdout.write(f"Source 1m candles: {total_source}")
        self.stdout.write(f"Existing aggregate candles: {total_existing}")
        self.stdout.write(f"New aggregate candidates: {total_candidates}")
        self.stdout.write(f"Incomplete new candles: {total_incomplete}")

        if not options["apply"]:
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN: no database records were inserted or updated. "
                    "Use --apply to insert missing candles."
                )
            )
        else:
            self.stdout.write(
                self.style.SUCCESS("Resampling insertion completed.")
            )
