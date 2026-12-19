
"""Read-only Fyers v3 market-data adapter.

The adapter deliberately exposes no order, position, or funds methods.
Credentials are read from the environment first, then the existing local
.env and access.txt files when present; they are never logged.
"""

from __future__ import annotations

import os
import time
import threading
import fcntl
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# Shared pacing for all FYERS historical-data requests.
_HISTORY_REQUEST_LOCK = threading.Lock()
_LAST_HISTORY_REQUEST = 0.0

HISTORY_MIN_REQUEST_INTERVAL = 1.0
HISTORY_MAX_RETRIES = 4
HISTORY_RETRY_DELAYS = (2, 4, 8, 16)

# Shared FYERS API pacing across all application processes.
FYERS_MIN_REQUEST_INTERVAL = 1.0
FYERS_RATE_LIMIT_LOCK = "/tmp/isoquant_fyers_api_rate_limit.lock"
FYERS_MAX_RETRIES = 3
FYERS_RETRY_DELAYS = (2, 4, 8)


def _is_rate_limit_error(exc=None, data=None):
    """Identify FYERS HTTP/API rate-limit responses."""

    response = getattr(exc, "response", None) if exc else None

    if getattr(response, "status_code", None) == 429:
        return True

    if isinstance(data, dict):
        if str(data.get("code", "")) == "429":
            return True

        message = str(
            data.get("message") or data.get("errmsg") or ""
        ).lower()

        if "rate limit" in message or "too many requests" in message:
            return True

    return False


def _wait_for_fyers_request_slot():
    """Coordinate FYERS request starts across processes."""

    with open(FYERS_RATE_LIMIT_LOCK, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

        try:
            lock_file.seek(0)
            raw_value = lock_file.read().strip()

            try:
                last_request = float(raw_value) if raw_value else 0.0
            except ValueError:
                last_request = 0.0

            now = time.time()
            remaining = FYERS_MIN_REQUEST_INTERVAL - (now - last_request)

            if remaining > 0:
                time.sleep(remaining)

            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(str(time.time()))
            lock_file.flush()

        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

# Read-only market-data symbols. INDEX remains as a compatibility alias.
SYMBOL_MAP = {
    "INDEX": "NSE:NIFTYBANK-INDEX",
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

# Fyers documents strikecount values from 1 through 50.
MAX_OPTION_CHAIN_STRIKE_COUNT = 50


class DataSourceError(Exception):
    """Raised when the live provider cannot be reached or rejects a request."""


@dataclass(frozen=True)
class ProviderStatus:
    available: bool
    reason: str


def _read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines without exporting secret values globally."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values

    for line in lines:
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        if item.startswith("export "):
            item = item[7:].lstrip()
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            continue
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _read_access_token(paths: Iterable[Path]) -> str:
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue

        for line in lines:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if "=" in value:
                key, value = value.split("=", 1)
                if key.strip() not in {"FYERS_ACCESS_TOKEN", "access_token"}:
                    continue
                value = value.strip()
            if value:
                return value.strip('"').strip("'")
    return ""


class FyersReadOnlyClient:
    """Thin wrapper around Fyers v3 read-only profile, quotes, and chain calls."""

    READ_ONLY = True
    ORDER_CAPABLE = False

    def __init__(
        self,
        token: str | None = None,
        client_id: str | None = None,
        *,
        env_files: Iterable[Path] | None = None,
        token_files: Iterable[Path] | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        shared_root = project_root.parent
        env_paths = tuple(
            env_files or (shared_root / ".env", project_root / ".env")
        )
        token_paths = tuple(
            token_files or (shared_root / "access.txt", project_root / "access.txt")
        )

        file_values: dict[str, str] = {}
        for path in env_paths:
            file_values.update(_read_env_file(path))

        self._token = (
            token
            or os.environ.get("FYERS_ACCESS_TOKEN")
            or _read_access_token(token_paths)
        )
        self._client_id = (
            client_id
            or os.environ.get("FYERS_CLIENT_ID")
            or os.environ.get("FYERS_APP_ID")
            or file_values.get("FYERS_CLIENT_ID")
            or file_values.get("FYERS_APP_ID")
            or ""
        )
        self._status = self._build_status()

    def _build_status(self) -> ProviderStatus:
        if not self._token or not self._client_id:
            return ProviderStatus(
                available=False,
                reason="Missing Fyers app ID or access token. Running in DEMO mode.",
            )
        return ProviderStatus(
            available=True,
            reason="Credentials configured (read-only).",
        )

    @property
    def status(self) -> ProviderStatus:
        return self._status

    @property
    def available(self) -> bool:
        return self._status.available

    def _client(self) -> Any:
        if not self.available:
            raise DataSourceError(self._status.reason)

        try:
            from fyers_apiv3 import fyersModel  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise DataSourceError(
                f"Fyers SDK unavailable: {type(exc).__name__}"
            ) from exc

        return fyersModel.FyersModel(
            client_id=self._client_id,
            token=self._token,
            is_async=False,
            log_path="",
        )

    @staticmethod
    def _require_ok(data: Any, operation: str) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise DataSourceError(
                f"Fyers {operation} returned invalid response: "
                f"{type(data).__name__}"
            )

        if data.get("s") != "ok":
            error_code = data.get("code", "unknown")
            error_message = (
                data.get("message")
                or data.get("errmsg")
                or "No error message"
            )
            error_type = data.get("type", "unknown")
            response_keys = sorted(str(key) for key in data.keys())
            safe_response = {
                key: value
                for key, value in data.items()
                if key in {"s", "code", "type", "message", "errmsg"}
            }

            raise DataSourceError(
                f"Fyers {operation} rejected: "
                f"code={error_code}, "
                f"type={error_type}, "
                f"message={error_message}, "
                f"response_keys={response_keys}, "
                f"response_summary={safe_response}"
            )

        return data
    
    
    def quotes(self, symbols: list[str]) -> dict[str, Any]:
        for attempt in range(FYERS_MAX_RETRIES + 1):
            try:
                _wait_for_fyers_request_slot()

                data = self._client().quotes(
                    {"symbols": ",".join(symbols)}
                )

                if _is_rate_limit_error(data=data):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers quotes rate limit: retries exhausted"
                        )

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                return self._require_ok(data, "quotes")

            except DataSourceError as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers quotes rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise

            except Exception as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers quotes rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise DataSourceError(
                    f"Fyers quotes request failed: {type(exc).__name__}"
                ) from exc

        raise DataSourceError("Fyers quotes request failed")


    
    def profile(self) -> dict[str, Any]:
        for attempt in range(FYERS_MAX_RETRIES + 1):
            try:
                _wait_for_fyers_request_slot()
                data = self._client().get_profile()

                if _is_rate_limit_error(data=data):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers profile rate limit: retries exhausted"
                        )

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                return self._require_ok(data, "profile")

            except DataSourceError as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers profile rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise

            except Exception as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers profile rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise DataSourceError(
                    f"Fyers profile request failed: {type(exc).__name__}"
                ) from exc

        raise DataSourceError("Fyers profile request failed")


    def history(
        self,
        *,
        symbol: str,
        resolution: str,
        range_from: str,
        range_to: str,
        date_format: str = "1",
        cont_flag: str = "1",
    ) -> dict[str, Any]:
        """Fetch historical candles with pacing and bounded 429 retries."""
        global _LAST_HISTORY_REQUEST

        if not all((symbol, resolution, range_from, range_to)):
            raise ValueError("History request fields cannot be empty")

        request = {
            "symbol": symbol,
            "resolution": resolution,
            "date_format": date_format,
            "range_from": range_from,
            "range_to": range_to,
            "cont_flag": cont_flag,
            "oi_flag": "1",
        }

        with _HISTORY_REQUEST_LOCK:
            for attempt in range(HISTORY_MAX_RETRIES + 1):

                # Enforce minimum spacing between actual API attempts.
                elapsed = time.monotonic() - _LAST_HISTORY_REQUEST
                remaining = HISTORY_MIN_REQUEST_INTERVAL - elapsed

                if remaining > 0:
                    time.sleep(remaining)

                _LAST_HISTORY_REQUEST = time.monotonic()

                try:
                    _wait_for_fyers_request_slot()
                    data = self._client().history(request)

                except DataSourceError:
                    raise

                except Exception as exc:
                    response = getattr(exc, "response", None)
                    status_code = getattr(response, "status_code", None)

                    if status_code != 429:
                        raise DataSourceError(
                            "Fyers history request failed: "
                            f"{type(exc).__name__}"
                        ) from exc

                    data = {
                        "code": 429,
                        "message": "HTTP 429 Too Many Requests",
                    }

                # SDK may return HTTP errors as dictionaries instead
                # of raising exceptions.
                error_code = (
                    data.get("code")
                    if isinstance(data, dict)
                    else None
                )

                if str(error_code) == "429":
                    if attempt >= HISTORY_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers history rate limit: maximum retries "
                            f"({HISTORY_MAX_RETRIES}) exhausted"
                        )

                    delay = HISTORY_RETRY_DELAYS[attempt]
                    time.sleep(delay)
                    continue

                # FYERS uses s="no_data" when a valid history request
                # has no candles in the requested date range.
                # Normalize this to an empty successful response so the
                # collector can handle it without treating it as an API error.
                if isinstance(data, dict) and str(data.get("s", "")).lower() == "no_data":
                    return {"s": "ok", "candles": []}

                return self._require_ok(data, "history")

        raise DataSourceError("Fyers history request failed")
    
    def option_chain(
        self,
        *,
        symbol: str = SYMBOL_MAP["INDEX"],
        timestamp: str | None = None,
        strike_count: int = 5,
    ) -> dict[str, Any]:
        if not symbol or not symbol.strip():
            raise DataSourceError("Option-chain symbol is required")

        if strike_count < 1:
            raise DataSourceError("strike_count must be at least 1")

        request: dict[str, Any] = {
            "symbol": symbol.strip(),
            "strikecount": strike_count,
            "greeks": "1",
        }

        if timestamp:
            request["timestamp"] = str(timestamp)

        for attempt in range(FYERS_MAX_RETRIES + 1):
            try:
                _wait_for_fyers_request_slot()
                data = self._client().optionchain(request)

                if _is_rate_limit_error(data=data):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers option-chain rate limit: retries exhausted"
                        )

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                return self._require_ok(data, "option-chain")

            except DataSourceError as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers option-chain rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise

            except Exception as exc:
                if _is_rate_limit_error(exc=exc):
                    if attempt >= FYERS_MAX_RETRIES:
                        raise DataSourceError(
                            "Fyers option-chain rate limit: retries exhausted"
                        ) from exc

                    time.sleep(FYERS_RETRY_DELAYS[attempt])
                    continue

                raise DataSourceError(
                    f"Fyers option-chain request failed: {type(exc).__name__}"
                ) from exc

        raise DataSourceError("Fyers option-chain request failed")
