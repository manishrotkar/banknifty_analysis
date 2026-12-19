
from __future__ import annotations

import fcntl
import os
import time

from datetime import datetime
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

from django.db import transaction
from django.utils import timezone

from chain.fyers_client import DataSourceError, FyersReadOnlyClient
from .models import (
    OptionChainSnapshot,
    OptionChainAggregateSnapshot,
)


IST = ZoneInfo("Asia/Kolkata")


class OptionsRefreshAlreadyRunning(RuntimeError):
    """Raised when another Option Chain refresh holds the process lock."""


def refresh_all_options(strike_count: int = 50) -> dict:
    """Refresh options while preventing concurrent manual/scheduled runs."""

    lock_path = "/tmp/isoquant_options_refresh.lock"

    with open(lock_path, "w") as lock_file:
        try:
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise OptionsRefreshAlreadyRunning(
                "An Option Chain refresh is already running."
            ) from exc

        return _refresh_all_options_unlocked(strike_count)


# Fyers symbols for BANKNIFTY and the 11 banking stocks.
UNDERLYING_SYMBOLS = {
    "BANKNIFTY": "NSE:NIFTYBANK-INDEX",
    "SBIN": "NSE:SBIN-EQ",
    "PNB": "NSE:PNB-EQ",
    "KOTAKBANK": "NSE:KOTAKBANK-EQ",
    "INDUSINDBK": "NSE:INDUSINDBK-EQ",
    "IDFCFIRSTB": "NSE:IDFCFIRSTB-EQ",
    "ICICIBANK": "NSE:ICICIBANK-EQ",
    "HDFCBANK": "NSE:HDFCBANK-EQ",
    "FEDERALBNK": "NSE:FEDERALBNK-EQ",
    "CANBK": "NSE:CANBK-EQ",
    "BANKBARODA": "NSE:BANKBARODA-EQ",
    "AXISBANK": "NSE:AXISBANK-EQ",
}


def _decimal(value):
    if value is None or value == "":
        return None

    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _integer(value):
    if value is None or value == "":
        return None

    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def _expiry_date(expiry_entry):
    """Parse the provider's displayed expiry date."""
    raw = expiry_entry.get("date", "")

    try:
        return datetime.strptime(raw, "%d-%m-%Y").date()
    except (ValueError, TypeError):
        return None


def _quote_underlying_price(response, expected_symbol):
    """Extract and validate one common underlying LTP from Fyers quotes."""
    entries = response.get("d", [])

    if not isinstance(entries, list):
        raise DataSourceError(
            "Fyers quotes response has no valid data list"
        )

    for entry in entries:
        if not isinstance(entry, dict) or entry.get("s") != "ok":
            continue

        values = entry.get("v", {})

        if not isinstance(values, dict):
            continue

        returned_symbol = str(
            values.get("symbol") or entry.get("n") or ""
        ).strip()

        if returned_symbol.upper() != expected_symbol.strip().upper():
            continue

        price = _decimal(values.get("lp"))

        if price is None or price <= 0:
            raise DataSourceError(
                f"Fyers returned an invalid LTP for {expected_symbol}"
            )

        return price

    raise DataSourceError(
        f"Fyers quote missing or symbol mismatch for {expected_symbol}"
    )


def _upcoming_monthly_expiries(expiry_entries, today, limit=2):
    """Return the first upcoming monthly expiries explicitly marked by Fyers."""
    candidates = {}

    for entry in expiry_entries:
        if not isinstance(entry, dict):
            continue

        expiry = _expiry_date(entry)
        timestamp = str(entry.get("expiry", "")).strip()
        flag = str(entry.get("expiry_flag", "")).strip().upper()

        if expiry and expiry >= today and timestamp and flag == "M":
            candidates[expiry] = timestamp

    return [
        (expiry, candidates[expiry])
        for expiry in sorted(candidates)[:limit]
    ]


def _greek(item, name):
    greeks = item.get("greeks")

    if not isinstance(greeks, dict):
        return None

    return _decimal(greeks.get(name))


def refresh_underlying(
    client: FyersReadOnlyClient,
    underlying_symbol: str,
    provider_symbol: str,
    strike_count: int = 50,
) -> dict:
    """Fetch and persist the next two upcoming Fyers monthly expiries."""

    now = timezone.now()
    today = now.astimezone(IST).date()

    response = client.option_chain(
        symbol=provider_symbol,
        strike_count=strike_count,
    )

    data = response.get("data", {})

    if not isinstance(data, dict):
        raise DataSourceError(
            "Unexpected Fyers option-chain response format"
        )

    expiry_entries = data.get("expiryData", [])

    if not isinstance(expiry_entries, list):
        raise DataSourceError("Missing expiryData list")

    selected_expiries = _upcoming_monthly_expiries(
        expiry_entries,
        today,
        limit=2,
    )

    if not selected_expiries:
        return {
            "underlying": underlying_symbol,
            "status": "skipped",
            "reason": "Fyers returned no upcoming monthly expiry marked M",
            "expiries": [],
            "expiry_results": [],
            "inserted": 0,
        }

    # Fetch one common underlying spot for every expiry in this refresh.
    quote_response = client.quotes([provider_symbol])

    spot = _quote_underlying_price(
        quote_response,
        provider_symbol,
    )

    expiry_results = []
    total_inserted = 0
    successful_expiries = 0

    try:
        delay = max(
            0.0,
            float(
                os.environ.get(
                    "OPTIONS_REFRESH_REQUEST_DELAY_SECONDS",
                    "1.0",
                )
            ),
        )
    except (TypeError, ValueError):
        delay = 1.0

    for expiry_date, expiry_timestamp in selected_expiries:

        expiry_result = {
            "expiry": expiry_date.isoformat(),
            "status": "failed",
            "inserted": 0,
        }

        try:
            if delay:
                time.sleep(delay)

            expiry_response = client.option_chain(
                symbol=provider_symbol,
                timestamp=expiry_timestamp,
                strike_count=strike_count,
            )

            expiry_data = expiry_response.get("data", {})

            if not isinstance(expiry_data, dict):
                raise DataSourceError(
                    "Unexpected Fyers expiry-specific response"
                )

            options = expiry_data.get("optionsChain", [])

            if not isinstance(options, list):
                raise DataSourceError(
                    "Missing option contracts in expiry response"
                )

            # -------------------------------------------------
            # FYERS aggregate OI for this specific expiry.
            # -------------------------------------------------

            aggregate_call_oi = _integer(
                expiry_data.get("callOi")
            )

            aggregate_put_oi = _integer(
                expiry_data.get("putOi")
            )

            # Validate each aggregate value independently.
            if (
                aggregate_call_oi is not None
                and aggregate_call_oi < 0
            ):
                aggregate_call_oi = None

            if (
                aggregate_put_oi is not None
                and aggregate_put_oi < 0
            ):
                aggregate_put_oi = None

            records = []

            # -------------------------------------------------
            # Existing individual contract processing.
            # -------------------------------------------------

            for item in options:

                if not isinstance(item, dict):
                    continue

                option_type = str(
                    item.get("option_type", "")
                ).upper()

                strike = _decimal(
                    item.get("strike_price")
                )

                if (
                    option_type not in {"CE", "PE"}
                    or strike is None
                    or strike <= 0
                ):
                    continue

                option_symbol = str(
                    item.get("symbol", "")
                ).strip()

                if not option_symbol:
                    continue

                expiry_code = expiry_date.strftime(
                    "%y%b"
                ).upper()

                if expiry_code not in option_symbol.upper():
                    continue

                volume = _integer(item.get("volume"))
                open_interest = _integer(item.get("oi"))
                previous_oi = _integer(item.get("prev_oi"))

                if volume is not None and volume < 0:
                    volume = None

                if (
                    open_interest is not None
                    and open_interest < 0
                ):
                    open_interest = None

                if (
                    previous_oi is not None
                    and previous_oi < 0
                ):
                    previous_oi = None

                records.append(
                    OptionChainSnapshot(
                        underlying_symbol=underlying_symbol,
                        underlying_price=spot,
                        expiry_date=expiry_date,
                        observed_at=now,
                        option_symbol=option_symbol,
                        fy_token=str(item.get("fyToken", "")),
                        strike_price=str(strike),
                        option_type=option_type,
                        last_price=_decimal(item.get("ltp")),
                        bid_price=_decimal(item.get("bid")),
                        ask_price=_decimal(item.get("ask")),
                        volume=volume,
                        open_interest=open_interest,
                        previous_open_interest=previous_oi,
                        oi_change=_integer(item.get("oich")),
                        implied_volatility=_greek(item, "iv"),
                        delta=_greek(item, "delta"),
                        gamma=_greek(item, "gamma"),
                        theta=_greek(item, "theta"),
                        vega=_greek(item, "vega"),
                        source="FYERS",
                    )
                )

            if not records:
                expiry_result.update({
                    "status": "skipped",
                    "reason": (
                        "No valid CE/PE contracts returned for this expiry"
                    ),
                    "contracts_seen": 0,
                })

                expiry_results.append(expiry_result)
                continue

            # -------------------------------------------------
            # Persist contract and aggregate snapshots together.
            # -------------------------------------------------

            with transaction.atomic(using="options"):

                existing_keys = set(
                    OptionChainSnapshot.objects.using("options")
                    .filter(
                        underlying_symbol=underlying_symbol,
                        expiry_date=expiry_date,
                        observed_at=now,
                    )
                    .values_list(
                        "strike_price",
                        "option_type",
                    )
                )

                pending_records = [
                    record
                    for record in records
                    if (
                        record.strike_price,
                        record.option_type,
                    ) not in existing_keys
                ]

                # Save individual option contracts once.
                OptionChainSnapshot.objects.using(
                    "options"
                ).bulk_create(
                    pending_records,
                    batch_size=500,
                    ignore_conflicts=True,
                )

                # Save FYERS aggregate OI separately.
                # Both values must be valid to create an aggregate snapshot.
                if (
                    aggregate_call_oi is not None
                    and aggregate_put_oi is not None
                ):
                    OptionChainAggregateSnapshot.objects.using(
                        "options"
                    ).update_or_create(
                        underlying_symbol=underlying_symbol,
                        expiry_date=expiry_date,
                        observed_at=now,
                        defaults={
                            "underlying_price": spot,
                            "call_oi": aggregate_call_oi,
                            "put_oi": aggregate_put_oi,
                            "source": "FYERS",
                        },
                    )

            inserted = len(pending_records)

            total_inserted += inserted
            successful_expiries += 1

            expiry_result.update({
                "status": "success",
                "contracts_seen": len(records),
                "inserted": inserted,
                "skipped": len(records) - inserted,
                "aggregate_oi_saved": (
                    aggregate_call_oi is not None
                    and aggregate_put_oi is not None
                ),
                "observed_at": now.isoformat(),
            })

        except Exception as exc:
            expiry_result.update({
                "status": "failed",
                "reason": (
                    f"{type(exc).__name__}: {str(exc)[:200]}"
                ),
            })

        expiry_results.append(expiry_result)

    if successful_expiries == len(selected_expiries):
        status = "success"

    elif successful_expiries:
        status = "partial"

    elif any(
        item["status"] == "failed"
        for item in expiry_results
    ):
        status = "failed"

    else:
        status = "skipped"

    return {
        "underlying": underlying_symbol,
        "status": status,
        "expiries": [
            item[0].isoformat()
            for item in selected_expiries
        ],
        "expiry_results": expiry_results,
        "inserted": total_inserted,
        "observed_at": now.isoformat(),
    }


def _refresh_all_options_unlocked(strike_count: int = 50) -> dict:
    """Refresh the next two monthly expiries for all 12 underlyings."""

    client = FyersReadOnlyClient()

    if not client.available:
        raise DataSourceError(
            "Fyers credentials are not configured"
        )

    # Fail early if the authenticated session is invalid.
    client.profile()

    results = []

    for underlying, provider_symbol in UNDERLYING_SYMBOLS.items():

        try:
            try:
                delay = max(
                    0.0,
                    float(
                        os.environ.get(
                            "OPTIONS_REFRESH_REQUEST_DELAY_SECONDS",
                            "1.0",
                        )
                    ),
                )
            except (TypeError, ValueError):
                delay = 1.0

            if delay:
                time.sleep(delay)

            result = refresh_underlying(
                client=client,
                underlying_symbol=underlying,
                provider_symbol=provider_symbol,
                strike_count=strike_count,
            )

        except Exception as exc:
            result = {
                "underlying": underlying,
                "status": "failed",
                "reason": (
                    f"{type(exc).__name__}: {str(exc)[:200]}"
                ),
                "inserted": 0,
            }

        results.append(result)

    return {
        "database": "isoquant_options",
        "source": "FYERS",
        "expiry_policy": (
            "first two upcoming Fyers expiries explicitly marked M"
        ),
        "observed_at": timezone.now().astimezone(IST).isoformat(),
        "total_underlyings": len(UNDERLYING_SYMBOLS),
        "succeeded": sum(
            r["status"] == "success" for r in results
        ),
        "partial": sum(
            r["status"] == "partial" for r in results
        ),
        "skipped": sum(
            r["status"] == "skipped" for r in results
        ),
        "failed": sum(
            r["status"] == "failed" for r in results
        ),
        "inserted": sum(
            r.get("inserted", 0) for r in results
        ),
        "results": results,
    }
