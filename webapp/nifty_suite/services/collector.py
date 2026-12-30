"""Read-only Fyers data collector for the isolated `nifty` database.

Collects strictly into `DATABASES['nifty']`:
- NIFTY 50 Spot (`NSE:NIFTY50-INDEX`)
- India VIX (`NSE:INDIAVIX-INDEX`)
- NIFTY Current & Next Month Futures (automatic post-expiry rollover!)
- NIFTY Weekly + Monthly Option Chains with Black-Scholes IV & Greeks
- Exact IST-aligned 5m / 15m / 1h / 1d aggregate candles

STRICTLY READ-ONLY MARKET DATA — NO BROKER ORDER PLACEMENT!
"""

from __future__ import annotations

import csv
import io
import math
import os
import time
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from django.db import transaction
from django.utils import timezone as dj_tz
from zoneinfo import ZoneInfo

from nifty_suite.models import (
    NiftyAggregateCandle,
    NiftyCandle1m,
    NiftyInstrument,
    NiftyOptionChainSummary,
    NiftyOptionSnapshot,
    NiftyRefreshRun,
)

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc

SPOT_FYERS_SYMBOL = "NSE:NIFTY50-INDEX"
VIX_FYERS_SYMBOL = "NSE:INDIAVIX-INDEX"
FYERS_NSE_FO_CSV_URL = "https://public.fyers.in/sym_details/NSE_FO.csv"
RISK_FREE_RATE = 0.065

_FO_CACHE: dict[str, Any] = {"fetched_at": 0.0, "futures": []}


# ---------------------------------------------------------------------------
# Read-Only Fyers Client Loader
# ---------------------------------------------------------------------------
def _load_fyers_client():
    from fyers_apiv3 import fyersModel

    env_map: dict[str, str] = {}
    for p in (
        Path("/home/manish/trading_project/.env"),
        Path("/home/manish/trading_project/banknifty_analysis/.env"),
    ):
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env_map.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    client_id = (
        os.environ.get("FYERS_CLIENT_ID")
        or os.environ.get("FYERS_APP_ID")
        or env_map.get("FYERS_CLIENT_ID")
        or env_map.get("FYERS_APP_ID")
        or env_map.get("CLIENT_ID")
        or env_map.get("APP_ID")
    )
    token = None
    for tp in (
        Path("/home/manish/trading_project/access.txt"),
        Path("/home/manish/trading_project/banknifty_analysis/access.txt"),
    ):
        if tp.exists():
            txt = tp.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                token = txt
                break

    if not client_id or not token:
        raise RuntimeError(
            "Missing Fyers client_id or access.txt token for NIFTY data refresh."
        )

    return fyersModel.FyersModel(
        client_id=client_id,
        token=token,
        is_async=False,
        log_path="",
    )


# ---------------------------------------------------------------------------
# Automatic NIFTY Futures Discovery & Post-Expiry Rollover
# ---------------------------------------------------------------------------
def discover_nifty_futures(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Fetch unexpired NIFTY FUTIDX contracts from Fyers public NSE_FO symbol master."""
    now_ts = time.time()
    today_ist = datetime.now(IST).date()

    if not force_refresh and _FO_CACHE["futures"] and (now_ts - _FO_CACHE["fetched_at"] < 21600):
        cached = [f for f in _FO_CACHE["futures"] if f["expiry_date"] >= today_ist]
        if len(cached) >= 2:
            return cached

    futures: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(
            FYERS_NSE_FO_CSV_URL,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="ignore")

        reader = csv.reader(io.StringIO(text))
        for row in reader:
            if len(row) < 15:
                continue
            # Fyers NSE_FO.csv layout:
            # col[3]=lot_size, col[8]=expiry_epoch, col[9]=fyers_symbol, col[13]=underlying
            sym = row[9].strip()
            underlying = row[13].strip()
            if underlying != "NIFTY" or not sym.startswith("NSE:NIFTY") or not sym.endswith("FUT"):
                continue
            try:
                exp_epoch = int(float(row[8]))
                exp_date = datetime.fromtimestamp(exp_epoch, tz=IST).date()
            except Exception:
                continue
            if exp_date < today_ist:
                continue
            try:
                lot_size = int(float(row[3]))
            except Exception:
                lot_size = 75
            futures.append(
                {
                    "fyers_symbol": sym,
                    "expiry_date": exp_date,
                    "lot_size": lot_size if lot_size > 0 else 75,
                }
            )
    except Exception:
        pass

    # Deduplicate & sort by expiry date
    by_sym = {f["fyers_symbol"]: f for f in futures}
    ordered = sorted(by_sym.values(), key=lambda x: x["expiry_date"])
    if ordered:
        _FO_CACHE["fetched_at"] = now_ts
        _FO_CACHE["futures"] = ordered
    return ordered


def sync_nifty_instruments(force_master: bool = False) -> dict[str, NiftyInstrument | None]:
    """Ensure SPOT, VIX, FUT_CURRENT, and FUT_NEXT exist & auto-roll expired futures."""
    today_ist = datetime.now(IST).date()

    spot, _ = NiftyInstrument.objects.using("nifty").update_or_create(
        fyers_symbol=SPOT_FYERS_SYMBOL,
        defaults={
            "role": NiftyInstrument.ROLE_SPOT,
            "symbol": "NIFTY",
            "expiry_date": None,
            "lot_size": 1,
            "is_active": True,
        },
    )
    vix, _ = NiftyInstrument.objects.using("nifty").update_or_create(
        fyers_symbol=VIX_FYERS_SYMBOL,
        defaults={
            "role": NiftyInstrument.ROLE_VIX,
            "symbol": "INDIAVIX",
            "expiry_date": None,
            "lot_size": 1,
            "is_active": True,
        },
    )

    # Check if existing active futures need rollover
    existing_active = list(
        NiftyInstrument.objects.using("nifty")
        .filter(
            role__in=[NiftyInstrument.ROLE_FUT_CURRENT, NiftyInstrument.ROLE_FUT_NEXT],
            expiry_date__gte=today_ist,
        )
        .order_by("expiry_date")
    )
    need_master = force_master or len(existing_active) < 2
    discovered = discover_nifty_futures(force_refresh=need_master)

    fut_current = None
    fut_next = None

    if discovered:
        active_syms: set[str] = set()
        cur_meta = discovered[0]
        fut_current, _ = NiftyInstrument.objects.using("nifty").update_or_create(
            fyers_symbol=cur_meta["fyers_symbol"],
            defaults={
                "role": NiftyInstrument.ROLE_FUT_CURRENT,
                "symbol": "NIFTY",
                "expiry_date": cur_meta["expiry_date"],
                "lot_size": cur_meta["lot_size"],
                "is_active": True,
            },
        )
        active_syms.add(fut_current.fyers_symbol)

        if len(discovered) >= 2:
            nxt_meta = discovered[1]
            fut_next, _ = NiftyInstrument.objects.using("nifty").update_or_create(
                fyers_symbol=nxt_meta["fyers_symbol"],
                defaults={
                    "role": NiftyInstrument.ROLE_FUT_NEXT,
                    "symbol": "NIFTY",
                    "expiry_date": nxt_meta["expiry_date"],
                    "lot_size": nxt_meta["lot_size"],
                    "is_active": True,
                },
            )
            active_syms.add(fut_next.fyers_symbol)

        # Archive any old or expired futures
        (
            NiftyInstrument.objects.using("nifty")
            .filter(
                role__in=[NiftyInstrument.ROLE_FUT_CURRENT, NiftyInstrument.ROLE_FUT_NEXT]
            )
            .exclude(fyers_symbol__in=active_syms)
            .update(role=NiftyInstrument.ROLE_FUT_ARCHIVED, is_active=False)
        )
    elif existing_active:
        fut_current = existing_active[0]
        fut_next = existing_active[1] if len(existing_active) > 1 else None

    return {
        "spot": spot,
        "vix": vix,
        "fut_current": fut_current,
        "fut_next": fut_next,
    }


# ---------------------------------------------------------------------------
# Historical 1-Minute Candle Collection (Chunked & Idempotent)
# ---------------------------------------------------------------------------
def collect_1m_candles(
    fyers,
    instrument: NiftyInstrument,
    days: int = 5,
    chunk_days: int = 15,
) -> int:
    """Fetch 1m OHLCV(+OI) candles in safe chunks and upsert into `nifty` DB."""
    today_ist = datetime.now(IST).date()
    start_date = today_ist - timedelta(days=max(1, int(days)))
    end_date = today_ist

    saved_total = 0
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_date)
        payload = {
            "symbol": instrument.fyers_symbol,
            "resolution": "1",
            "date_format": "1",
            "range_from": cursor.strftime("%Y-%m-%d"),
            "range_to": chunk_end.strftime("%Y-%m-%d"),
            "cont_flag": "1",
            "oi_flag": "1",
        }
        try:
            resp = fyers.history(payload)
        except Exception:
            resp = {}

        candles = resp.get("candles") if isinstance(resp, dict) else None
        if candles:
            objs: list[NiftyCandle1m] = []
            seen_ts: set[int] = set()
            for row in candles:
                if not row or len(row) < 6:
                    continue
                epoch = int(row[0])
                if epoch in seen_ts:
                    continue
                seen_ts.add(epoch)
                dt_utc = datetime.fromtimestamp(epoch, tz=UTC)
                oi_val = int(row[6]) if len(row) > 6 and row[6] is not None else 0
                objs.append(
                    NiftyCandle1m(
                        instrument=instrument,
                        timestamp=dt_utc,
                        open=Decimal(str(round(float(row[1]), 4))),
                        high=Decimal(str(round(float(row[2]), 4))),
                        low=Decimal(str(round(float(row[3]), 4))),
                        close=Decimal(str(round(float(row[4]), 4))),
                        volume=max(0, int(row[5] or 0)),
                        open_interest=max(0, oi_val),
                    )
                )
            if objs:
                NiftyCandle1m.objects.using("nifty").bulk_create(
                    objs,
                    batch_size=1000,
                    update_conflicts=True,
                    unique_fields=["instrument", "timestamp"],
                    update_fields=["open", "high", "low", "close", "volume", "open_interest"],
                )
                saved_total += len(objs)

        cursor = chunk_end + timedelta(days=1)
        if cursor <= end_date:
            time.sleep(0.18)

    return saved_total


# ---------------------------------------------------------------------------
# Exact IST-Aligned Aggregation (5m, 15m, 1h, 1d)
# ---------------------------------------------------------------------------
def _bucket_start_utc(ts_utc: datetime, timeframe: str) -> datetime:
    dt_ist = ts_utc.astimezone(IST)
    session_start = dt_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    if timeframe == "1d":
        return session_start.astimezone(UTC)
    mins_since_open = int((dt_ist - session_start).total_seconds() // 60)
    if mins_since_open < 0:
        mins_since_open = 0
    step = {"5m": 5, "15m": 15, "1h": 60}[timeframe]
    bucket_min = (mins_since_open // step) * step
    return (session_start + timedelta(minutes=bucket_min)).astimezone(UTC)


def rebuild_aggregates(instrument: NiftyInstrument, lookback_days: int = 10) -> int:
    """Resample 1m candles into exact NSE-session 5m, 15m, 1h, and 1d bars."""
    cutoff = datetime.now(UTC) - timedelta(days=max(2, int(lookback_days) + 2))
    rows = list(
        NiftyCandle1m.objects.using("nifty")
        .filter(instrument=instrument, timestamp__gte=cutoff)
        .order_by("timestamp")
        .values("timestamp", "open", "high", "low", "close", "volume", "open_interest")
    )
    if not rows:
        return 0

    total_saved = 0
    for tf in (
        NiftyAggregateCandle.TF_5M,
        NiftyAggregateCandle.TF_15M,
        NiftyAggregateCandle.TF_1H,
        NiftyAggregateCandle.TF_1D,
    ):
        buckets: dict[datetime, dict[str, Any]] = {}
        for r in rows:
            b_ts = _bucket_start_utc(r["timestamp"], tf)
            b = buckets.get(b_ts)
            if b is None:
                buckets[b_ts] = {
                    "open": r["open"],
                    "high": r["high"],
                    "low": r["low"],
                    "close": r["close"],
                    "volume": int(r["volume"] or 0),
                    "open_interest": int(r["open_interest"] or 0),
                }
            else:
                if r["high"] > b["high"]:
                    b["high"] = r["high"]
                if r["low"] < b["low"]:
                    b["low"] = r["low"]
                b["close"] = r["close"]
                b["volume"] += int(r["volume"] or 0)
                if r["open_interest"]:
                    b["open_interest"] = int(r["open_interest"])

        objs = [
            NiftyAggregateCandle(
                instrument=instrument,
                timeframe=tf,
                timestamp=b_ts,
                open=vals["open"],
                high=vals["high"],
                low=vals["low"],
                close=vals["close"],
                volume=vals["volume"],
                open_interest=vals["open_interest"],
            )
            for b_ts, vals in sorted(buckets.items())
        ]
        if objs:
            NiftyAggregateCandle.objects.using("nifty").bulk_create(
                objs,
                batch_size=1000,
                update_conflicts=True,
                unique_fields=["instrument", "timeframe", "timestamp"],
                update_fields=["open", "high", "low", "close", "volume", "open_interest"],
            )
            total_saved += len(objs)

    return total_saved


# ---------------------------------------------------------------------------
# Exact Black-Scholes IV & Greeks Solver (for Fyers Option Chain)
# ---------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs_price(S: float, K: float, T: float, r: float, sigma: float, opt_type: str) -> float:
    if T <= 1e-8 or sigma <= 1e-8:
        return max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt_type == "CE":
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def solve_iv_and_greeks(
    spot: float,
    strike: float,
    expiry_date: date,
    ltp: float,
    opt_type: str,
    now_ist: datetime,
    r: float = RISK_FREE_RATE,
) -> dict[str, float | None]:
    if spot <= 0 or strike <= 0 or ltp <= 0:
        return {"iv": None, "delta": None, "gamma": None, "theta": None, "vega": None}

    exp_dt = datetime(expiry_date.year, expiry_date.month, expiry_date.day, 15, 30, tzinfo=IST)
    secs = max(600.0, (exp_dt - now_ist).total_seconds())
    T = secs / (365.0 * 86400.0)

    intrinsic = max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)
    if ltp <= intrinsic + 0.05:
        sigma = 0.01
    else:
        lo, hi = 0.005, 3.0
        sigma = 0.15
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            p = _bs_price(spot, strike, T, r, mid, opt_type)
            if p > ltp:
                hi = mid
            else:
                lo = mid
            sigma = mid
            if abs(p - ltp) < 0.01:
                break

    sqrt_t = math.sqrt(T)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = _norm_pdf(d1)

    delta = _norm_cdf(d1) if opt_type == "CE" else (_norm_cdf(d1) - 1.0)
    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = (spot * pdf_d1 * sqrt_t) / 100.0
    if opt_type == "CE":
        theta_yr = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * strike * math.exp(-r * T) * _norm_cdf(d2)
    else:
        theta_yr = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * strike * math.exp(-r * T) * _norm_cdf(-d2)
    theta_day = theta_yr / 365.0

    return {
        "iv": round(sigma * 100.0, 2),
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta": round(theta_day, 2),
        "vega": round(vega, 2),
    }


def _compute_max_pain(strikes_oi: dict[float, dict[str, int]]) -> float | None:
    if not strikes_oi:
        return None
    strikes = sorted(strikes_oi.keys())
    best_strike = None
    best_pain = None
    for test_k in strikes:
        pain = 0.0
        for k, vals in strikes_oi.items():
            if test_k > k:
                pain += (test_k - k) * vals.get("CE", 0)
            elif test_k < k:
                pain += (k - test_k) * vals.get("PE", 0)
        if best_pain is None or pain < best_pain:
            best_pain = pain
            best_strike = test_k
    return best_strike


# ---------------------------------------------------------------------------
# Live NIFTY Weekly + Monthly Option Chain Collector
# ---------------------------------------------------------------------------
def collect_nifty_options(fyers, vix_value: float | None = None, strike_count: int = 22) -> int:
    """Capture nearest weekly + next weekly + nearest monthly NIFTY option chains."""
    now_utc = dj_tz.now()
    now_ist = now_utc.astimezone(IST)

    base_resp = fyers.optionchain(
        {"symbol": SPOT_FYERS_SYMBOL, "strikecount": strike_count, "timestamp": ""}
    )
    if not isinstance(base_resp, dict) or base_resp.get("s") != "ok":
        return 0

    data = base_resp.get("data") or {}
    expiry_list = data.get("expiryData") or []
    if not expiry_list:
        return 0

    parsed_expiries: list[tuple[date, str]] = []
    for item in expiry_list:
        d_str = str(item.get("date") or "").strip()
        ts_str = str(item.get("expiry") or "").strip()
        if not d_str:
            continue
        try:
            exp_dt = datetime.strptime(d_str, "%d-%m-%Y").date()
            parsed_expiries.append((exp_dt, ts_str))
        except ValueError:
            continue

    parsed_expiries.sort(key=lambda x: x[0])
    if not parsed_expiries:
        return 0

    # Identify monthly expiries (last expiry in each (year, month))
    month_last: dict[tuple[int, int], date] = {}
    for exp_dt, _ in parsed_expiries:
        ym = (exp_dt.year, exp_dt.month)
        if ym not in month_last or exp_dt > month_last[ym]:
            month_last[ym] = exp_dt

    # Pick nearest 2 expiries + nearest monthly expiry (deduplicated, up to 3 expiries)
    selected: list[tuple[date, str, str]] = []
    seen_dates: set[date] = set()
    for idx, (exp_dt, ts_str) in enumerate(parsed_expiries):
        etype = "MONTHLY" if month_last.get((exp_dt.year, exp_dt.month)) == exp_dt else "WEEKLY"
        if idx < 2 or (etype == "MONTHLY" and len(selected) < 3):
            if exp_dt not in seen_dates:
                selected.append((exp_dt, ts_str, etype))
                seen_dates.add(exp_dt)
        if len(selected) >= 3:
            break

    total_contracts = 0
    for idx, (exp_dt, ts_str, etype) in enumerate(selected):
        if idx == 0:
            resp = base_resp
        else:
            time.sleep(0.18)
            resp = fyers.optionchain(
                {"symbol": SPOT_FYERS_SYMBOL, "strikecount": strike_count, "timestamp": ts_str}
            )
        if not isinstance(resp, dict) or resp.get("s") != "ok":
            continue

        rdata = resp.get("data") or {}
        chain = rdata.get("optionsChain") or []
        if not chain:
            continue

        spot_price = 0.0
        fut_price = None
        for row in chain:
            if row.get("option_type") == "" or row.get("strike_price") == -1:
                spot_price = float(row.get("ltp") or 0)
                if row.get("fp"):
                    fut_price = float(row.get("fp"))
                break
        if spot_price <= 0:
            continue

        snaps: list[NiftyOptionSnapshot] = []
        strikes_oi: dict[float, dict[str, int]] = defaultdict(lambda: {"CE": 0, "PE": 0})
        ce_oi = pe_oi = ce_oich = pe_oich = ce_vol = pe_vol = 0
        ce_max_oi = (-1, None)
        pe_max_oi = (-1, None)
        strike_ltp_map: dict[tuple[float, str], float] = {}
        strike_iv_map: dict[float, list[float]] = defaultdict(list)

        for row in chain:
            otype = str(row.get("option_type") or "").upper()
            if otype not in ("CE", "PE"):
                continue
            strike = float(row.get("strike_price") or 0)
            if strike <= 0:
                continue
            ltp = float(row.get("ltp") or 0)
            oi = max(0, int(row.get("oi") or 0))
            oich = int(row.get("oich") or 0)
            prev_oi = max(0, int(row.get("prev_oi") or 0))
            vol = max(0, int(row.get("volume") or 0))

            greeks = solve_iv_and_greeks(
                spot=spot_price,
                strike=strike,
                expiry_date=exp_dt,
                ltp=ltp,
                opt_type=otype,
                now_ist=now_ist,
            )

            snaps.append(
                NiftyOptionSnapshot(
                    captured_at=now_utc,
                    expiry_date=exp_dt,
                    expiry_type=etype,
                    spot_price=Decimal(str(round(spot_price, 4))),
                    futures_price=Decimal(str(round(fut_price, 4))) if fut_price else None,
                    india_vix=Decimal(str(round(vix_value, 4))) if vix_value else None,
                    strike_price=Decimal(str(round(strike, 2))),
                    option_type=otype,
                    fyers_symbol=str(row.get("symbol") or ""),
                    ltp=Decimal(str(round(ltp, 2))),
                    ltp_change=Decimal(str(round(float(row.get("ltpch") or 0), 2))),
                    ltp_change_pct=Decimal(str(round(float(row.get("ltpchp") or 0), 2))),
                    bid=Decimal(str(round(float(row.get("bid") or 0), 2))),
                    ask=Decimal(str(round(float(row.get("ask") or 0), 2))),
                    oi=oi,
                    oi_change=oich,
                    prev_oi=prev_oi,
                    volume=vol,
                    iv=Decimal(str(greeks["iv"])) if greeks["iv"] is not None else None,
                    delta=Decimal(str(greeks["delta"])) if greeks["delta"] is not None else None,
                    gamma=Decimal(str(greeks["gamma"])) if greeks["gamma"] is not None else None,
                    theta=Decimal(str(greeks["theta"])) if greeks["theta"] is not None else None,
                    vega=Decimal(str(greeks["vega"])) if greeks["vega"] is not None else None,
                )
            )
            strikes_oi[strike][otype] = oi
            strike_ltp_map[(strike, otype)] = ltp
            if greeks["iv"] is not None:
                strike_iv_map[strike].append(greeks["iv"])
            if otype == "CE":
                ce_oi += oi
                ce_oich += oich
                ce_vol += vol
                if oi > ce_max_oi[0]:
                    ce_max_oi = (oi, strike)
            else:
                pe_oi += oi
                pe_oich += oich
                pe_vol += vol
                if oi > pe_max_oi[0]:
                    pe_max_oi = (oi, strike)

        if not snaps:
            continue

        # ATM strike (nearest multiple of 50)
        atm_strike = min(strikes_oi.keys(), key=lambda k: abs(k - spot_price))
        straddle_px = strike_ltp_map.get((atm_strike, "CE"), 0.0) + strike_ltp_map.get((atm_strike, "PE"), 0.0)
        atm_ivs = strike_iv_map.get(atm_strike, [])
        avg_atm_iv = sum(atm_ivs) / len(atm_ivs) if atm_ivs else None
        max_pain = _compute_max_pain(strikes_oi)
        pcr_oi = round(pe_oi / ce_oi, 4) if ce_oi > 0 else None
        pcr_vol = round(pe_vol / ce_vol, 4) if ce_vol > 0 else None

        with transaction.atomic(using="nifty"):
            NiftyOptionSnapshot.objects.using("nifty").bulk_create(snaps, batch_size=500)
            NiftyOptionChainSummary.objects.using("nifty").create(
                captured_at=now_utc,
                expiry_date=exp_dt,
                expiry_type=etype,
                spot_price=Decimal(str(round(spot_price, 4))),
                futures_price=Decimal(str(round(fut_price, 4))) if fut_price else None,
                india_vix=Decimal(str(round(vix_value, 4))) if vix_value else None,
                atm_strike=Decimal(str(round(atm_strike, 2))),
                atm_straddle_price=Decimal(str(round(straddle_px, 2))),
                ce_total_oi=ce_oi,
                pe_total_oi=pe_oi,
                ce_oi_change=ce_oich,
                pe_oi_change=pe_oich,
                pcr_oi=Decimal(str(pcr_oi)) if pcr_oi is not None else None,
                pcr_volume=Decimal(str(pcr_vol)) if pcr_vol is not None else None,
                max_pain_strike=Decimal(str(round(max_pain, 2))) if max_pain is not None else None,
                ce_max_oi_strike=Decimal(str(round(ce_max_oi[1], 2))) if ce_max_oi[1] is not None else None,
                pe_max_oi_strike=Decimal(str(round(pe_max_oi[1], 2))) if pe_max_oi[1] is not None else None,
                avg_atm_iv=Decimal(str(round(avg_atm_iv, 2))) if avg_atm_iv is not None else None,
                contract_count=len(snaps),
            )
        total_contracts += len(snaps)

    return total_contracts


# ---------------------------------------------------------------------------
# Full Orchestrated Refresh (Spot + VIX + Futures + Aggregates + Options)
# ---------------------------------------------------------------------------
def run_nifty_refresh(
    days: int = 5,
    trigger: str = "MANUAL",
    force_master: bool = False,
    include_options: bool = True,
) -> dict[str, Any]:
    run = NiftyRefreshRun.objects.using("nifty").create(
        status=NiftyRefreshRun.STATUS_RUNNING,
        trigger=trigger,
    )
    try:
        fyers = _load_fyers_client()
        instruments = sync_nifty_instruments(force_master=force_master)

        candles_saved = 0
        aggs_saved = 0
        for key in ("spot", "vix", "fut_current", "fut_next"):
            inst = instruments.get(key)
            if inst is None:
                continue
            c_cnt = collect_1m_candles(fyers, inst, days=days)
            candles_saved += c_cnt
            aggs_saved += rebuild_aggregates(inst, lookback_days=max(days, 10))

        # Read latest India VIX close for tagging option snapshots
        vix_val = None
        if instruments.get("vix"):
            latest_vix = (
                NiftyCandle1m.objects.using("nifty")
                .filter(instrument=instruments["vix"])
                .order_by("-timestamp")
                .values_list("close", flat=True)
                .first()
            )
            if latest_vix is not None:
                vix_val = float(latest_vix)

        options_saved = 0
        if include_options:
            options_saved = collect_nifty_options(fyers, vix_value=vix_val)

        cur_sym = instruments["fut_current"].fyers_symbol if instruments.get("fut_current") else ""
        nxt_sym = instruments["fut_next"].fyers_symbol if instruments.get("fut_next") else ""

        run.status = NiftyRefreshRun.STATUS_OK
        run.finished_at = dj_tz.now()
        run.candles_1m_saved = candles_saved
        run.aggregates_saved = aggs_saved
        run.options_saved = options_saved
        run.current_fut_symbol = cur_sym
        run.next_fut_symbol = nxt_sym
        run.message = (
            f"Synced Spot+VIX+Futures ({cur_sym}/{nxt_sym}): "
            f"{candles_saved} 1m bars, {aggs_saved} aggs, {options_saved} option contracts."
        )
        run.save(using="nifty")

        return {
            "status": "ok",
            "run_id": run.id,
            "candles_1m_saved": candles_saved,
            "aggregates_saved": aggs_saved,
            "options_saved": options_saved,
            "current_fut": cur_sym,
            "next_fut": nxt_sym,
            "india_vix": vix_val,
            "message": run.message,
        }
    except Exception as exc:
        run.status = NiftyRefreshRun.STATUS_ERROR
        run.finished_at = dj_tz.now()
        run.message = str(exc)
        run.save(using="nifty")
        return {"status": "error", "run_id": run.id, "message": str(exc)}
