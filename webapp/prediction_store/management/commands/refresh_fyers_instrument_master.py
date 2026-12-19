import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from chain.persistence_models import MarketInstrument


FO_URL = "https://public.fyers.in/sym_details/NSE_FO_sym_master.json"

ARCHIVE_ROOT = Path.home() / "fyers_symbol_master_archive"
INDIA_TZ = ZoneInfo("Asia/Kolkata")

TARGETS = {
    "BANKNIFTY", "SBIN", "PNB", "KOTAKBANK",
    "INDUSINDBK", "IDFCFIRSTB", "ICICIBANK",
    "HDFCBANK", "FEDERALBNK", "CANBK",
    "BANKBARODA", "AXISBANK",
}

SOURCE_FO = "FYERS official NSE_FO symbol master"


def download_master(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    try:
        data = response.json()
    except ValueError as exc:
        raise CommandError(f"Invalid JSON from {url}") from exc

    if not isinstance(data, dict) or not data:
        raise CommandError(f"Unexpected or empty master response: {url}")

    if not all(isinstance(v, dict) for v in data.values()):
        raise CommandError(f"Invalid record structure in {url}")

    return data


def archive_masters(fo_data):
    stamp = datetime.now(INDIA_TZ).strftime("%Y%m%d_%H%M%S")
    archive_dir = ARCHIVE_ROOT / stamp
    archive_dir.mkdir(parents=True, exist_ok=False)

    target = archive_dir / "NSE_FO_sym_master.json"
    temporary = archive_dir / "NSE_FO_sym_master.json.tmp"
    temporary.write_text(
        json.dumps(fo_data, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(target)

    return archive_dir


def india_today():
    return timezone.now().astimezone(INDIA_TZ).date()


def expiry_date_ist(value):
    if value in (None, "", 0, "0"):
        return None
    return datetime.fromtimestamp(
        float(value), INDIA_TZ
    ).date()


def positive_int(value, field, ticker, required=False):
    if value in (None, ""):
        if required:
            raise CommandError(f"{ticker}: missing {field}")
        return None
    try:
        result = int(float(value))
    except (TypeError, ValueError):
        raise CommandError(f"{ticker}: invalid {field}={value!r}")
    if result <= 0:
        raise CommandError(f"{ticker}: non-positive {field}={value!r}")
    return result



def build_records(fo_data, output):
    today = india_today()
    futures = {symbol: [] for symbol in TARGETS}

    for ticker, row in fo_data.items():
        underlying = row.get("underSym")
        if underlying not in TARGETS:
            continue
        if row.get("exInstType") not in (11, 13):
            continue
        if row.get("tradeStatus") != 1:
            continue

        expiry = expiry_date_ist(row.get("expiryDate"))
        if expiry is None or expiry < today:
            continue

        token = row.get("fyToken")
        if not ticker or not token:
            raise CommandError(f"{ticker}: missing ticker or fyToken")

        futures[underlying].append({
            "ticker": ticker,
            "row": row,
            "expiry": expiry,
        })

    selected_expiries = {}
    for underlying, items in futures.items():
        expiries = sorted({item["expiry"] for item in items})
        if len(expiries) < 2:
            raise CommandError(
                f"{underlying}: fewer than two upcoming active futures expiries."
            )
        selected_expiries[underlying] = set(expiries[:2])

    records = []

    def make_record(ticker, row, underlying, expiry, kind,
                    strike=None, option_type=""):
        token = row.get("fyToken")
        if not ticker or not token:
            raise CommandError(f"{ticker}: missing ticker or fyToken")

        return {
            "symbol": underlying,
            "exchange": "NSE",
            "instrument_type": kind,
            "provider": "FYERS",
            "provider_symbol": ticker,
            "provider_token": str(token),
            "underlying_symbol": underlying,
            "expiry_date": expiry,
            "strike_price": strike,
            "option_type": option_type,
            "lot_size": positive_int(
                row.get("minLotSize"), "minLotSize", ticker, required=True
            ),
            "is_active": True,
            "metadata_verified": True,
            "metadata_source": SOURCE_FO,
            "metadata_updated_at": timezone.now(),
        }

    for underlying, items in futures.items():
        for item in items:
            if item["expiry"] not in selected_expiries[underlying]:
                continue
            records.append(make_record(
                item["ticker"], item["row"], underlying,
                item["expiry"], "FUTURE",
            ))

    option_types = {
        "BANKNIFTY": 14,
    }
    expected_option_code = lambda symbol: option_types.get(symbol, 15)
    option_groups = {}

    for ticker, row in fo_data.items():
        underlying = row.get("underSym")
        if underlying not in TARGETS:
            continue
        if row.get("exInstType") != expected_option_code(underlying):
            continue
        if row.get("tradeStatus") != 1:
            continue

        expiry = expiry_date_ist(row.get("expiryDate"))
        if expiry not in selected_expiries[underlying]:
            continue

        option_type = str(row.get("optType", "")).upper()
        if option_type not in ("CE", "PE"):
            raise CommandError(f"{ticker}: invalid option type {option_type!r}")

        try:
            strike = Decimal(str(row.get("strikePrice")))
        except (InvalidOperation, TypeError, ValueError):
            raise CommandError(
                f"{ticker}: invalid strike price {row.get('strikePrice')!r}"
            )

        if not strike.is_finite() or strike <= 0:
            raise CommandError(f"{ticker}: non-positive or invalid strike.")

        record = make_record(
            ticker, row, underlying, expiry, "OPTION",
            strike=strike, option_type=option_type,
        )
        records.append(record)
        option_groups.setdefault((underlying, expiry), set()).add(option_type)

    for underlying in sorted(TARGETS):
        for expiry in sorted(selected_expiries[underlying]):
            found = option_groups.get((underlying, expiry), set())
            if found != {"CE", "PE"}:
                raise CommandError(
                    f"{underlying} {expiry}: expected both CE and PE; "
                    f"found {sorted(found)}."
                )

    provider_symbols = [item["provider_symbol"] for item in records]
    if len(provider_symbols) != len(set(provider_symbols)):
        raise CommandError("Duplicate provider symbols in selected FO records.")

    option_keys = [
        (
            item["underlying_symbol"], item["expiry_date"],
            item["strike_price"], item["option_type"],
        )
        for item in records if item["instrument_type"] == "OPTION"
    ]
    if len(option_keys) != len(set(option_keys)):
        raise CommandError("Duplicate underlying/expiry/strike/option records.")

    option_pairs = {}
    for item in records:
        if item["instrument_type"] != "OPTION":
            continue
        key = (
            item["underlying_symbol"],
            item["expiry_date"],
            item["strike_price"],
        )
        option_pairs.setdefault(key, set()).add(item["option_type"])

    unmatched = [
        (key, sorted(types))
        for key, types in option_pairs.items()
        if types != {"CE", "PE"}
    ]
    if unmatched:
        unmatched_keys = {key for key, _ in unmatched}
        records = [
            item
            for item in records
            if item["instrument_type"] != "OPTION"
            or (
                item["underlying_symbol"],
                item["expiry_date"],
                item["strike_price"],
            ) not in unmatched_keys
        ]
        output.write(
            "Skipping "
            f"{len(unmatched)} unmatched option strike(s) from the "
            f"FYERS master. Examples: {unmatched[:10]}"
        )

    for underlying in sorted(TARGETS):
        dates = sorted(selected_expiries[underlying])
        self_count = sum(
            1 for item in records
            if item["instrument_type"] == "FUTURE"
            and item["underlying_symbol"] == underlying
        )
        if self_count != 2:
            raise CommandError(
                f"{underlying}: expected two selected futures; found {self_count}."
            )
        output.write(
            f"{underlying}: futures expiries "
            + ", ".join(str(date) for date in dates)
        )

    return records


class Command(BaseCommand):
    help = (
        "Refresh verified FYERS instrument metadata. "
        "Dry-run by default; use --apply to update the default database."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Apply validated metadata changes to the default database.",
        )

    def handle(self, *args, **options):
        self.stdout.write("Downloading official FYERS FO symbol master...")

        try:
            fo_data = download_master(FO_URL)
            records = build_records(fo_data, self.stdout)
            archive_dir = archive_masters(fo_data)
        except requests.RequestException as exc:
            raise CommandError(f"FYERS download failed: {exc}") from exc

        future_count = sum(
            row["instrument_type"] == "FUTURE" for row in records
        )
        option_count = sum(
            row["instrument_type"] == "OPTION" for row in records
        )

        if future_count != 24 or option_count == 0:
            raise CommandError(
                f"Unexpected selection: futures={future_count}, "
                f"options={option_count}. No database changes made."
            )

        self.stdout.write(f"Archived original masters: {archive_dir}")
        self.stdout.write(f"FO master records: {len(fo_data)}")
        self.stdout.write(f"Selected futures: {future_count}")
        self.stdout.write(f"Selected options: {option_count}")
        self.stdout.write(f"Selected records: {len(records)}")

        existing = {
            (item.provider, item.exchange, item.provider_symbol): item
            for item in MarketInstrument.objects.using("default").filter(
                provider="FYERS",
                exchange="NSE",
                provider_symbol__in=[
                    row["provider_symbol"] for row in records
                ],
            )
        }

        create_count = 0
        update_count = 0
        unchanged_count = 0

        for row in records:
            key = ("FYERS", "NSE", row["provider_symbol"])
            old = existing.get(key)

            if old is None:
                create_count += 1
                status = "NEW"
            else:
                identity_fields = (
                    "instrument_type", "underlying_symbol",
                    "expiry_date", "strike_price", "option_type",
                )
                conflicts = [
                    field for field in identity_fields
                    if getattr(old, field) != row[field]
                ]
                if conflicts:
                    raise CommandError(
                        f"Identity conflict for {row['provider_symbol']}: "
                        + ", ".join(conflicts)
                    )

                changed = any(
                    getattr(old, field) != value
                    for field, value in row.items()
                    if field != "metadata_updated_at"
                )
                if changed:
                    row["metadata_updated_at"] = timezone.now()
                if changed:
                    update_count += 1
                    status = "UPDATE"
                else:
                    unchanged_count += 1
                    status = "UNCHANGED"

            self.stdout.write(
                f"{status:10} {row['instrument_type']:7} "
                f"{row['provider_symbol']:32} "
                f"expiry={row['expiry_date']} "
                f"lot={row['lot_size']} "
                f"token={row['provider_token']}"
            )

        self.stdout.write("")
        self.stdout.write(
            f"Summary: new={create_count}, update={update_count}, "
            f"unchanged={unchanged_count}"
        )

        if not options["apply"]:
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: no database records were changed."
                )
            )
            self.stdout.write(
                "Review the preview before rerunning with --apply."
            )
            return

        fields = [
            "symbol", "exchange", "instrument_type", "provider",
            "provider_symbol", "provider_token", "underlying_symbol",
            "expiry_date", "strike_price", "option_type", "lot_size",
            "is_active", "metadata_verified", "metadata_source",
            "metadata_updated_at",
        ]

        with transaction.atomic(using="default"):
            for row in records:
                key = {
                    "provider": "FYERS",
                    "exchange": "NSE",
                    "provider_symbol": row["provider_symbol"],
                }
                MarketInstrument.objects.using("default").update_or_create(
                    **key,
                    defaults={
                        field: row[field]
                        for field in fields
                        if field not in key
                    },
                )

        self.stdout.write(
            self.style.SUCCESS(
                "FYERS master refresh completed in the default database."
            )
        )
        self.stdout.write(
            "No historical records were deleted. "
            "No prediction database records were modified."
        )
