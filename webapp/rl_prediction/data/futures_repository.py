"""Read-only access to contract-scoped prediction futures candles."""

from django.core.exceptions import ValidationError

from prediction_store.models import (
    PredictionFutureCandle,
    PredictionFutureContract,
)

PREDICTION_DB = "prediction"

SUPPORTED_SYMBOLS = (
    "BANKNIFTY",
    "SBIN",
    "PNB",
    "KOTAKBANK",
    "INDUSINDBK",
    "IDFCFIRSTB",
    "ICICIBANK",
    "HDFCBANK",
    "FEDERALBNK",
    "CANBK",
    "BANKBARODA",
    "AXISBANK",
)


class FuturesRepositoryError(Exception):
    """Base error for prediction futures data access."""


class UnsupportedSymbolError(FuturesRepositoryError):
    """Requested underlying is not supported."""


class ContractNotFoundError(FuturesRepositoryError):
    """Requested futures contract is not registered."""


class InvalidContractSelectionError(FuturesRepositoryError):
    """Invalid current/next contract selection."""


def _validate_symbol(symbol):
    if symbol not in SUPPORTED_SYMBOLS:
        raise UnsupportedSymbolError(
            f"Unsupported underlying symbol: {symbol}"
        )


def get_contracts(symbol, selection="both"):
    """
    Return registered contracts for one underlying.

    selection: current, next, both, or historical.
    Historical contracts are returned only when explicitly requested.
    """
    _validate_symbol(symbol)

    if selection not in ("current", "next", "both", "historical"):
        raise InvalidContractSelectionError(
            f"Invalid contract selection: {selection}"
        )

    contracts = (
        PredictionFutureContract.objects.using(PREDICTION_DB)
        .filter(underlying__symbol=symbol)
        .select_related("underlying")
    )

    if selection == "current":
        contracts = contracts.filter(is_active=True, is_current=True)
    elif selection == "next":
        contracts = contracts.filter(is_active=True, is_next=True)
    elif selection == "historical":
        contracts = contracts.filter(
            is_active=False,
            is_current=False,
            is_next=False,
        )

    return contracts.order_by("expiry_date")


def get_contract(symbol, provider_symbol):
    """Return one explicitly registered contract, including expired ones."""
    _validate_symbol(symbol)

    contract = (
        PredictionFutureContract.objects.using(PREDICTION_DB)
        .filter(
            underlying__symbol=symbol,
            provider_symbol=provider_symbol,
        )
        .select_related("underlying")
        .first()
    )

    if contract is None:
        raise ContractNotFoundError(
            f"Contract {provider_symbol!r} is not registered "
            f"for {symbol}."
        )

    return contract


def get_candles(
    symbol,
    selection="current",
    provider_symbol=None,
    start=None,
    end=None,
    limit=1000,
):
    """
    Return completed 5-minute candles for exactly one futures contract.

    Explicit provider_symbol takes precedence over current/next selection.
    The returned queryset retains contract and underlying identity.
    """
    _validate_symbol(symbol)

    if limit is not None and limit <= 0:
        raise ValidationError("limit must be a positive integer.")

    if start is not None and end is not None and start > end:
        raise ValidationError("start cannot be later than end.")

    if provider_symbol:
        contract = get_contract(symbol, provider_symbol)
    else:
        if selection not in ("current", "next"):
            raise InvalidContractSelectionError(
                "Candle retrieval requires current, next, "
                "or an explicit provider_symbol."
            )

        contracts = get_contracts(symbol, selection)
        contract = contracts.first()

        if contract is None:
            raise ContractNotFoundError(
                f"No {selection} futures contract registered for {symbol}."
            )

    candles = (
        PredictionFutureCandle.objects.using(PREDICTION_DB)
        .filter(
            contract_id=contract.pk,
            is_complete=True,
        )
        .select_related("contract", "contract__underlying")
        .order_by("-timestamp")
    )

    if start is not None:
        candles = candles.filter(timestamp__gte=start)

    if end is not None:
        candles = candles.filter(timestamp__lte=end)

    if limit is not None:
        candles = candles[:limit]

    return candles
