from datetime import timedelta, time
from time import sleep
from zoneinfo import ZoneInfo

from django.db.models import Count, Max, Q
from django.utils import timezone

from chain.fyers_client import FyersReadOnlyClient
from chain.futures_refresh import _refresh_contract
from chain.persistence_models import HistoricalCandle, MarketInstrument

DB = "default"
IST = ZoneInfo("Asia/Kolkata")
today = timezone.now().astimezone(IST).date()

# Select only the three non-expired BANKNIFTY futures contracts.
contracts = list(
    MarketInstrument.objects.using(DB).filter(
        underlying_symbol="BANKNIFTY",
        instrument_type="FUTURE",
        provider="FYERS",
        exchange="NSE",
        expiry_date__gte=today,
    ).order_by("expiry_date", "pk")[:3]
)

print("\n=== BANKNIFTY-ONLY REFRESH TEST ===")
print("Date (IST):", today)
print("Database alias:", DB)
print("Contracts selected:", len(contracts))

if not contracts:
    raise SystemExit(
        "STOP: No eligible BANKNIFTY futures contracts found."
    )

if len(contracts) != 3:
    raise SystemExit(
        "STOP: Expected 3 contracts; found "
        f"{len(contracts)}. No refresh performed."
    )

for instrument in contracts:
    latest = (
        HistoricalCandle.objects.using(DB)
        .filter(instrument_id=instrument.pk, timeframe="1m")
        .aggregate(latest=Max("timestamp"))["latest"]
    )
    print(
        f"\nExpiry: {instrument.expiry_date}"
        f"\nSymbol: {instrument.provider_symbol}"
        f"\nLatest stored candle: "
        f"{timezone.localtime(latest) if latest else 'None'}"
    )

client = FyersReadOnlyClient()
print("\nFYERS available:", client.available)
print("FYERS status:", client.status.reason)

if not client.available:
    raise SystemExit("STOP: FYERS unavailable. No refresh performed.")

print(
    "\nWARNING: Confirming will request FYERS data and write "
    "BANKNIFTY candle updates to the futures database."
)
print("No other underlying or options database will be refreshed.")

confirmation = input(
    "\nType REFRESH BANKNIFTY to continue: "
).strip()

if confirmation != "REFRESH BANKNIFTY":
    raise SystemExit("Cancelled. No refresh performed.")

try:
    client.profile()
except Exception as exc:
    raise SystemExit(
        f"STOP: FYERS profile check failed: "
        f"{type(exc).__name__}: {exc}"
    )

results = []

for index, instrument in enumerate(contracts):
    if index:
        print("\nWaiting 5 seconds before the next request...")
        sleep(5)

    print(
        f"\nRefreshing {instrument.provider_symbol} "
        f"(expiry {instrument.expiry_date})..."
    )
    result = _refresh_contract(client, instrument)
    results.append(result)
    print(result)

print("\n=== VERIFY STORED DATABASE RESULTS ===")

for instrument in contracts:
    qs = HistoricalCandle.objects.using(DB).filter(
        instrument_id=instrument.pk,
        timeframe="1m",
    )

    summary = qs.aggregate(
        total=Count("pk"),
        latest=Max("timestamp"),
        oi_present=Count("pk", filter=Q(open_interest__isnull=False)),
        oi_missing=Count("pk", filter=Q(open_interest__isnull=True)),
    )

    print("\n" + "=" * 65)
    print("Expiry:", instrument.expiry_date)
    print("Symbol:", instrument.provider_symbol)
    print("Total candles:", summary["total"])
    print("Latest stored timestamp (IST):",
          timezone.localtime(summary["latest"])
          if summary["latest"] else None)
    print("All-history OI present:", summary["oi_present"])
    print("All-history OI NULL:", summary["oi_missing"])

    if not summary["latest"]:
        continue

    latest_local = timezone.localtime(summary["latest"])
    day_start = latest_local.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    day_end = day_start + timedelta(days=1)

    day_rows = list(
        qs.filter(timestamp__gte=day_start, timestamp__lt=day_end)
        .order_by("timestamp")
    )

    late_rows = []
    for row in day_rows:
        local_ts = timezone.localtime(row.timestamp)
        local_time = local_ts.time().replace(tzinfo=None)
        if time(15, 30) <= local_time <= time(15, 39):
            late_rows.append((local_ts, row))

    print("Latest stored date (IST):", latest_local.date())
    print("Candles from 15:30 through 15:39:", len(late_rows))
    print("Late candles with OI:",
          sum(row.open_interest is not None for _, row in late_rows))
    print("Late candles with OI NULL:",
          sum(row.open_interest is None for _, row in late_rows))

    for local_ts, row in late_rows:
        print(
            f"  {local_ts:%Y-%m-%d %H:%M:%S %Z}"
            f" | close={row.close_price}"
            f" | volume={row.volume}"
            f" | OI={row.open_interest}"
        )

print("\n=== REFRESH SUMMARY ===")
for result in results:
    print(result)

print("\nTest complete. No options database was accessed.")
