from datetime import datetime
from zoneinfo import ZoneInfo

from webapp.chain.fyers_client import FyersReadOnlyClient

IST = ZoneInfo("Asia/Kolkata")
SYMBOL = "NSE:BANKNIFTY26OCTFUT"

client = FyersReadOnlyClient()

print("=== FYERS READ-ONLY DIAGNOSTIC ===")
print("Symbol:", SYMBOL)
print("FYERS available:", client.available)
print("Status:", client.status.reason)

if not client.available:
    raise SystemExit("STOP: FYERS credentials are unavailable.")

# Read-only request only. No Django models or database writes are used.
response = client.history(
    symbol=SYMBOL,
    resolution="1",
    range_from="2026-10-22",
    range_to="2026-10-24",
    date_format="1",
    cont_flag="0",
)

candles = response.get("candles", [])
if not candles:
    raise SystemExit("FYERS returned no candles.")

# FYERS candle format:
# [timestamp, open, high, low, close, volume, open_interest]
daily = {}

for candle in candles:
    if len(candle) < 7:
        continue

    timestamp = datetime.fromtimestamp(candle[0], tz=IST)
    day = timestamp.date().isoformat()
    daily.setdefault(day, []).append((timestamp, candle))

print("\nRaw candle count:", len(candles))

for day in sorted(daily):
    rows = sorted(daily[day], key=lambda item: item[0])
    print(f"\n--- {day} ---")
    print("Candle count:", len(rows))

    for timestamp, c in rows[-3:]:
        print(
            f"{timestamp:%Y-%m-%d %H:%M:%S %Z}"
            f" | O={c[1]} H={c[2]} L={c[3]} C={c[4]}"
            f" | Volume={c[5]} OI={c[6]}"
        )

    # Daily OHLC is derived from the intraday candles returned by FYERS.
    values = [c for _, c in rows]
    print("Derived daily open:", values[0][1])
    print("Derived daily high:", max(c[2] for c in values))
    print("Derived daily low:", min(c[3] for c in values))
    print("Derived daily close:", values[-1][4])
    print("First-candle OI:", values[0][6])
    print("Last-candle OI:", values[-1][6])

dates = sorted(daily)
if len(dates) >= 2:
    previous = sorted(daily[dates[-2]], key=lambda item: item[0])[-1][1][6]
    latest = sorted(daily[dates[-1]], key=lambda item: item[0])[-1][1][6]

    print("\n=== DAILY OI COMPARISON ===")
    print("Previous session:", dates[-2], "closing OI:", previous)
    print("Latest session:", dates[-1], "closing OI:", latest)

    if previous is not None and latest is not None:
        print("OI change:", latest - previous)
        if previous:
            print("OI change %:", round((latest - previous) / previous * 100, 4))
else:
    print("\nNot enough trading dates returned to calculate OI change.")

print("\nCompleted. No database models were imported or modified.")
