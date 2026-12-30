from datetime import datetime
from zoneinfo import ZoneInfo

from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from chain.persistence_models import MarketInstrument
from prediction_store.models import (
    PredictionInstrument,
    PredictionFutureContract,
)


TARGETS = {
    "BANKNIFTY": {
        "instrument_type": "INDEX",
        "provider_symbol": "NSE:NIFTYBANK-INDEX",
    },
    "SBIN": {"instrument_type": "STOCK", "provider_symbol": "NSE:SBIN-EQ"},
    "PNB": {"instrument_type": "STOCK", "provider_symbol": "NSE:PNB-EQ"},
    "KOTAKBANK": {"instrument_type": "STOCK", "provider_symbol": "NSE:KOTAKBANK-EQ"},
    "INDUSINDBK": {"instrument_type": "STOCK", "provider_symbol": "NSE:INDUSINDBK-EQ"},
    "IDFCFIRSTB": {"instrument_type": "STOCK", "provider_symbol": "NSE:IDFCFIRSTB-EQ"},
    "ICICIBANK": {"instrument_type": "STOCK", "provider_symbol": "NSE:ICICIBANK-EQ"},
    "HDFCBANK": {"instrument_type": "STOCK", "provider_symbol": "NSE:HDFCBANK-EQ"},
    "FEDERALBNK": {"instrument_type": "STOCK", "provider_symbol": "NSE:FEDERALBNK-EQ"},
    "CANBK": {"instrument_type": "STOCK", "provider_symbol": "NSE:CANBK-EQ"},
    "BANKBARODA": {"instrument_type": "STOCK", "provider_symbol": "NSE:BANKBARODA-EQ"},
    "AXISBANK": {"instrument_type": "STOCK", "provider_symbol": "NSE:AXISBANK-EQ"},
}


def india_today():
    return timezone.now().astimezone(ZoneInfo("Asia/Kolkata")).date()


def build_selection(source_records, today):
    """Keep all expired contracts and only the nearest two unexpired contracts."""
    selected = []
    summary = {}

    for underlying in TARGETS:
        records = [
            item for item in source_records
            if item.underlying_symbol == underlying
        ]
        records.sort(key=lambda item: (item.expiry_date, item.pk))

        expired = [item for item in records if item.expiry_date < today]
        upcoming = [item for item in records if item.expiry_date >= today]

        if len(upcoming) < 1:
            raise CommandError(
                f"{underlying}: expected at least one unexpired future; "
                f"found 0."
            )

        if len(upcoming) >= 2 and upcoming[0].expiry_date == upcoming[1].expiry_date:
            raise CommandError(
                f"{underlying}: duplicate expiry records need manual review."
            )

        current = upcoming[0]
        next_contract = upcoming[1] if len(upcoming) >= 2 else None

        for item in expired:
            selected.append((item, False, False, False))

        selected.append((current, True, True, False))
        if next_contract is not None:
            selected.append((next_contract, True, False, True))

        summary[underlying] = {
            "expired": len(expired),
            "current": current,
            "next": next_contract,
            "excluded_far": max(0, len(upcoming) - 2),
        }

    return selected, summary


class Command(BaseCommand):
    help = (
        "Synchronize prediction instruments and futures contracts. "
        "Dry-run by default; use --apply to write to the prediction database."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Apply synchronization to the prediction database.",
        )

    def handle(self, *args, **options):
        today = india_today()

        def _load_source_records():
            return list(
                MarketInstrument.objects.using("default").filter(
                    provider="FYERS",
                    exchange="NSE",
                    instrument_type="FUTURE",
                    underlying_symbol__in=TARGETS.keys(),
                    expiry_date__isnull=False,
                ).order_by("underlying_symbol", "expiry_date", "pk")
            )

        source_records = _load_source_records()

        # Auto-heal after monthly expiry: if any target script has <2 unexpired futures,
        # pull the newly listed next-month futures from FYERS symbol master automatically!
        missing_next = [
            u for u in TARGETS
            if sum(1 for r in source_records if r.underlying_symbol == u and r.expiry_date >= today) < 2
        ]
        if missing_next and options["apply"]:
            self.stdout.write(
                self.style.WARNING(
                    f"Post-expiry rollover detected ({len(missing_next)} underlyings have <2 unexpired futures); "
                    "auto-running refresh_fyers_instrument_master --apply..."
                )
            )
            try:
                call_command("refresh_fyers_instrument_master", apply=True, stdout=self.stdout)
                source_records = _load_source_records()
            except Exception as exc:
                self.stdout.write(
                    self.style.WARNING(
                        f"Auto refresh_fyers_instrument_master warning: {exc}; continuing with available unexpired contracts."
                    )
                )

        selected, summary = build_selection(source_records, today)

        provider_symbols = [
            item.provider_symbol for item, *_ in selected
        ]
        if any(not symbol for symbol in provider_symbols):
            raise CommandError("A selected source contract has no provider symbol.")

        if len(provider_symbols) != len(set(provider_symbols)):
            raise CommandError("Duplicate provider symbols found in selected contracts.")

        self.stdout.write(f"India date: {today}")
        self.stdout.write(f"Underlying instruments: {len(TARGETS)}")
        self.stdout.write(f"Selected future records: {len(selected)}")
        self.stdout.write("")

        for underlying, details in summary.items():
            current = details["current"]
            next_contract = details["next"]
            next_str = (
                f"{next_contract.expiry_date} ({next_contract.provider_symbol})"
                if next_contract is not None
                else "NONE"
            )
            self.stdout.write(
                f"{underlying}: expired retained={details['expired']}, "
                f"current={current.expiry_date} ({current.provider_symbol}), "
                f"next={next_str}, "
                f"far excluded={details['excluded_far']}"
            )

        if not options["apply"]:
            self.stdout.write("")
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: no database records were written."
                )
            )
            self.stdout.write(
                "Review the selection, then rerun with --apply to save it."
            )
            return

        with transaction.atomic(using="prediction"):
            prediction_instruments = {}

            for symbol, config in TARGETS.items():
                instrument, created = (
                    PredictionInstrument.objects.using("prediction").get_or_create(
                        symbol=symbol,
                        defaults={
                            "exchange": "NSE",
                            "instrument_type": config["instrument_type"],
                            "provider_symbol": config["provider_symbol"],
                            "is_active": True,
                            "metadata": {"sync_source": "prediction instrument sync"},
                        },
                    )
                )

                if instrument.instrument_type != config["instrument_type"]:
                    raise CommandError(
                        f"{symbol}: existing instrument type conflicts with target."
                    )

                if (
                    instrument.provider_symbol
                    and instrument.provider_symbol != config["provider_symbol"]
                ):
                    raise CommandError(
                        f"{symbol}: existing provider symbol conflicts with target. "
                        "No changes applied."
                    )

                if not instrument.provider_symbol:
                    instrument.provider_symbol = config["provider_symbol"]

                instrument.exchange = "NSE"
                instrument.is_active = True
                instrument.save(using="prediction")
                prediction_instruments[symbol] = instrument

            # Clear role flags first to avoid conditional unique-constraint conflicts.
            (
                PredictionFutureContract.objects.using("prediction")
                .filter(underlying__symbol__in=TARGETS.keys())
                .update(is_current=False, is_next=False)
            )

            selected_symbols = set()

            for source, is_active, is_current, is_next in selected:
                underlying = prediction_instruments[source.underlying_symbol]
                selected_symbols.add(source.provider_symbol)

                existing = (
                    PredictionFutureContract.objects.using("prediction")
                    .filter(symbol=source.provider_symbol)
                    .first()
                )

                if existing and existing.underlying_id != underlying.pk:
                    raise CommandError(
                        f"{source.provider_symbol}: existing contract belongs "
                        "to a different underlying. No changes applied."
                    )

                metadata = dict(existing.metadata or {}) if existing else {}
                metadata.setdefault("source_market_instrument_id", source.pk)
                metadata.setdefault("source_metadata_source", source.metadata_source)
                metadata.setdefault("source_metadata_verified", source.metadata_verified)
                metadata["sync_source"] = "prediction instrument sync"

                defaults = {
                    "underlying": underlying,
                    "provider_symbol": source.provider_symbol,
                    "expiry_date": source.expiry_date,
                    "is_active": is_active,
                    "is_current": is_current,
                    "is_next": is_next,
                    "metadata": metadata,
                }

                # Never replace populated target metadata with blank source values.
                if source.provider_token:
                    defaults["provider_token"] = source.provider_token
                if source.lot_size is not None:
                    defaults["lot_size"] = source.lot_size

                PredictionFutureContract.objects.using("prediction").update_or_create(
                    symbol=source.provider_symbol,
                    defaults=defaults,
                )

            # Keep older/farther target contracts, but make them ineligible for collection.
            (
                PredictionFutureContract.objects.using("prediction")
                .filter(underlying__symbol__in=TARGETS.keys())
                .exclude(symbol__in=selected_symbols)
                .update(is_active=False, is_current=False, is_next=False)
            )

        self.stdout.write("")
        self.stdout.write(
            self.style.SUCCESS(
                "Synchronization completed in isoquant_prediction only."
            )
        )
        self.stdout.write(
            "Expired contracts were retained as inactive; only current and next "
            "contracts are active."
        )
