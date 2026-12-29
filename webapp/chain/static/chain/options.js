
(() => {
    const { useEffect, useMemo, useRef, useState } = React;

    const number = value =>
        value == null || !Number.isFinite(Number(value))
            ? "—"
            : Number(value).toLocaleString("en-IN");

    const price = value =>
        value == null || !Number.isFinite(Number(value))
            ? "—"
            : Number(value).toLocaleString("en-IN", {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
            });

    const decimal = value =>
        value == null || !Number.isFinite(Number(value))
            ? "—"
            : Number(value).toLocaleString("en-IN", {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
            });

    const api = async url => {
        const response = await fetch(url, {
            headers: { Accept: "application/json" },
        });

        let payload;
        try {
            payload = await response.json();
        } catch (_) {
            throw new Error("The option-chain service returned an invalid response.");
        }

        if (!response.ok) {
            throw new Error(payload.detail || payload.error || "Option-chain request failed");
        }

        return payload;
    };

    const csrfToken = () =>
        document.cookie
            .split("; ")
            .find(row => row.startsWith("csrftoken="))
            ?.split("=")[1] || "";

    function formatSnapshotTime(value) {
        if (!value) return "Not available";

        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return value;

        return date.toLocaleString("en-IN", {
            timeZone: "Asia/Kolkata",
            day: "2-digit",
            month: "short",
            year: "numeric",
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
            hour12: true,
        }) + " IST";
    }

    function symbolSelector(symbol, loading, onChange) {
        const symbols = [
            ["BANKNIFTY", "BANKNIFTY"],
            ["SBIN", "State Bank of India"],
            ["PNB", "Punjab National Bank"],
            ["KOTAKBANK", "Kotak Mahindra Bank"],
            ["INDUSINDBK", "IndusInd Bank"],
            ["IDFCFIRSTB", "IDFC First Bank"],
            ["ICICIBANK", "ICICI Bank"],
            ["HDFCBANK", "HDFC Bank"],
            ["FEDERALBNK", "Federal Bank"],
            ["CANBK", "Canara Bank"],
            ["BANKBARODA", "Bank of Baroda"],
            ["AXISBANK", "Axis Bank"],
        ];

        return React.createElement(
            "select",
            {
                value: symbol,
                disabled: loading,
                "aria-label": "Underlying symbol",
                onChange: event => onChange(event.target.value),
            },
            symbols.map(([value, label]) =>
                React.createElement("option", { key: value, value }, label)
            )
        );
    }

    function App() {
        const [chain, setChain] = useState(null);
        const [symbol, setSymbol] = useState("BANKNIFTY");
        const [expiry, setExpiry] = useState("");
        const [loading, setLoading] = useState(true);
        const [error, setError] = useState("");
        const [refreshing, setRefreshing] = useState(false);
        const [refreshResult, setRefreshResult] = useState(null);
        const [refreshMessage, setRefreshMessage] = useState("");
        const [autoRefresh, setAutoRefresh] = useState(true);
        const [countdownSec, setCountdownSec] = useState(180);
        const refreshFnRef = useRef(null);

        const loadChain = async (selectedSymbol = symbol, selectedExpiry = "") => {
            setLoading(true);
            setError("");

            try {
                const params = new URLSearchParams({ symbol: selectedSymbol });
                if (selectedExpiry) params.set("expiry", selectedExpiry);

                const payload = await api(`/api/option-chain/?${params.toString()}`);

                if (payload.symbol !== selectedSymbol) {
                    throw new Error("The API returned data for a different symbol.");
                }

                if (payload.data_source !== "STORED_FYERS") {
                    throw new Error(
                        "The API did not return stored Fyers snapshots. Demo data is disabled."
                    );
                }

                setChain(payload);
                setExpiry(payload.expiry || selectedExpiry || "");
            } catch (err) {
                setChain(null);
                setExpiry("");
                setError(err.message || "Unable to load the option chain.");
            } finally {
                setLoading(false);
            }
        };

        useEffect(() => {
            loadChain("BANKNIFTY", "");
        }, []);

        const refreshAllOptions = async () => {
            if (refreshing || loading) return;
            setCountdownSec(180);

            setRefreshing(true);
            setRefreshMessage("");
            setRefreshResult(null);

            try {
                const response = await fetch("/api/options/refresh/", {
                    method: "POST",
                    headers: {
                        Accept: "application/json",
                        "X-CSRFToken": csrfToken(),
                    },
                });

                let payload;
                try {
                    payload = await response.json();
                } catch (_) {
                    throw new Error("The refresh service returned an invalid response.");
                }

                setRefreshResult(payload);

                if (!response.ok) {
                    throw new Error(payload.detail || payload.error || "Options refresh failed");
                }

                setRefreshMessage(
                    `Fyers refresh ${payload.status}. ` +
                    `${payload.succeeded || 0} underlyings completed; ` +
                    `${payload.inserted || 0} option snapshots stored.`
                );

                // No expiry parameter: load the latest saved expiry after refresh.
                await loadChain(symbol, "");
            } catch (err) {
                setRefreshMessage(
                    `Options refresh failed: ${err.message || "Unknown error"}`
                );
            } finally {
                setRefreshing(false);
            }
        };

        refreshFnRef.current = refreshAllOptions;

        useEffect(() => {
            if (!autoRefresh) return;
            const timer = setInterval(() => {
                setCountdownSec(prev => {
                    if (prev <= 1) {
                        if (!document.hidden && refreshFnRef.current) {
                            refreshFnRef.current();
                        }
                        return 180;
                    }
                    return prev - 1;
                });
            }, 1000);
            return () => clearInterval(timer);
        }, [autoRefresh]);

        const fmtCountdown = sec => {
            const m = Math.floor(sec / 60);
            const s = String(sec % 60).padStart(2, "0");
            return `${m}:${s}`;
        };

        const summary = chain?.summary || {};
        const rows = useMemo(() => chain?.rows || [], [chain]);
        const sourceLabel = chain?.data_source === "STORED_FYERS"
            ? "STORED FYERS"
            : loading
                ? "LOADING"
                : "NO DATA";

        const sourceClass = chain?.data_source === "STORED_FYERS"
            ? "stored"
            : "";

        return React.createElement(
            "main",
            { className: "app" },

            React.createElement(
                "header",
                { className: "topbar" },
                React.createElement(
                    "div",
                    { className: "brand" },
                    React.createElement("div", { className: "brand-mark" }, "IQ"),
                    React.createElement(
                        "div",
                        null,
                        React.createElement("h1", null, "ISOQUANT"),
                        React.createElement(
                            "div",
                            { className: "eyebrow" },
                            "Quantitative research terminal"
                        )
                    )
                ),
                React.createElement(
                    "div",
                    { className: "top-actions" },
                    React.createElement(
                        "span",
                        { className: `source-badge ${sourceClass}` },
                        sourceLabel
                    ),
                    React.createElement(
                        "button",
                        {
                            type: "button",
                            className: "refresh-button",
                            onClick: () => {
                                setAutoRefresh(v => !v);
                                setCountdownSec(180);
                            },
                            title: "Toggle automatic 3-minute Fyers option-chain refresh",
                            style: {
                                marginRight: "8px",
                                opacity: autoRefresh ? 1 : 0.72,
                            },
                        },
                        autoRefresh
                            ? `⏱ Auto 3m: ON (${fmtCountdown(countdownSec)})`
                            : "⏱ Auto 3m: OFF"
                    ),
                    React.createElement(
                        "button",
                        {
                            className: "refresh-button",
                            onClick: refreshAllOptions,
                            disabled: loading || refreshing,
                        },
                        refreshing ? "Refreshing Fyers…" : "↻ Refresh data"
                    )
                )
            ),

            React.createElement(
                "section",
                { className: "hero" },
                React.createElement(
                    "div",
                    null,
                    React.createElement("div", { className: "eyebrow" }, "Market data / Options"),
                    React.createElement("h2", null, `${symbol} Option Chain`),
                    React.createElement(
                        "p",
                        null,
                        "Compare call and put activity around the nearest listed at-the-money strike."
                    )
                ),
                React.createElement(
                    "div",
                    { className: "hero-meta" },
                    React.createElement("div", null, "SAVED FYERS SNAPSHOTS"),
                    React.createElement(
                        "div",
                        null,
                        `LOT SIZE · ${chain?.lot_size ?? "—"} · STRIKE STEP · ${chain?.strike_step ?? "—"}`
                    )
                )
            ),

            nav(),

            error
                ? React.createElement(
                    "div",
                    { className: "error option-notice" },
                    React.createElement("strong", null, "Could not load the option chain"),
                    error,
                    React.createElement(
                        "div",
                        { className: "small-note" },
                        "No demo data is substituted. Check the stored snapshot or use Refresh data."
                    )
                )
                : null,

            refreshMessage
                ? React.createElement(
                    "div",
                    {
                        className:
                            refreshResult?.status === "failed" || refreshMessage.includes("failed")
                                ? "error option-notice"
                                : "notice option-notice",
                    },
                    React.createElement("strong", null, "Options refresh: "),
                    refreshMessage,
                    refreshResult?.results?.length
                        ? React.createElement(
                            "details",
                            { style: { marginTop: 8 } },
                            React.createElement("summary", null, "Show per-underlying outcomes"),
                            React.createElement(
                                "ul",
                                null,
                                refreshResult.results.map(result =>
                                    React.createElement(
                                        "li",
                                        { key: result.underlying },
                                        `${result.underlying}: ${result.status} · ` +
                                        `${result.expiry || "no current-month expiry"} · ` +
                                        `${result.inserted || 0} stored`
                                    )
                                )
                            )
                        )
                        : null
                )
                : null,

            chain
                ? React.createElement(
                    "div",
                    { className: "notice option-notice snapshot-meta" },
                    React.createElement("strong", null, "Saved snapshot"),
                    `Recorded at ${formatSnapshotTime(chain.snapshot_timestamp)}. `,
                    chain.snapshot_note ||
                    "This is the database recording time, not necessarily the original exchange quote time."
                )
                : null,

            React.createElement(
                "section",
                { className: "stats" },
                stat("UNDERLYING SPOT", price(chain?.spot), `${symbol} underlying price`),
                stat("ATM STRIKE", number(chain?.atm), "Nearest available strike to saved spot"),
                stat(
                    "PUT–CALL RATIO",
                    summary.pcr == null ? "—" : Number(summary.pcr).toFixed(3),
                    "Total put OI ÷ total call OI"
                ),
                stat("MAX PAIN", number(summary.max_pain), `Selected expiry · ${chain?.expiry || "—"}`)
            ),

            React.createElement(
                "section",
                { className: "panel" },
                React.createElement(
                    "div",
                    { className: "chain-head" },
                    React.createElement(
                        "div",
                        null,
                        React.createElement("h3", null, "Option chain"),
                        React.createElement(
                            "div",
                            { className: "subtle" },
                            "Call data on the left · put data on the right"
                        )
                    ),
                    React.createElement(
                        "div",
                        { className: "filters" },
                        symbolSelector(symbol, loading || refreshing, nextSymbol => {
                            setSymbol(nextSymbol);
                            setExpiry("");
                            loadChain(nextSymbol, "");
                        }),
                        React.createElement(
                            "select",
                            {
                                value: expiry,
                                onChange: event => loadChain(symbol, event.target.value),
                                disabled: loading || refreshing || !(chain?.expiries || []).length,
                                "aria-label": "Option expiry",
                            },
                            (chain?.expiries || (expiry ? [expiry] : [])).map(value =>
                                React.createElement("option", { key: value, value }, value)
                            )
                        )
                    )
                ),

                React.createElement(
                    "div",
                    { className: "chain-key" },
                    React.createElement("span", null, React.createElement("i", null), "CALL"),
                    React.createElement(
                        "span",
                        null,
                        React.createElement("i", { className: "pe-key" }),
                        "PUT"
                    )
                ),

                React.createElement(
                    "div",
                    { className: "table-wrap" },
                    React.createElement(
                        "table",
                        { className: "contracts chain-table" },
                        React.createElement(
                            "thead",
                            null,
                            React.createElement(
                                "tr",
                                null,
                                React.createElement("th", { className: "ce" }, "Call OI"),
                                React.createElement("th", { className: "ce" }, "Δ OI"),
                                React.createElement("th", { className: "ce" }, "Volume"),
                                React.createElement("th", { className: "ce" }, "LTP"),
                                React.createElement("th", { className: "ce" }, "IV"),
                                React.createElement("th", { className: "strike" }, "Strike"),
                                React.createElement("th", { className: "pe" }, "IV"),
                                React.createElement("th", { className: "pe" }, "LTP"),
                                React.createElement("th", { className: "pe" }, "Volume"),
                                React.createElement("th", { className: "pe" }, "Δ OI"),
                                React.createElement("th", { className: "pe" }, "Put OI")
                            ),
                            React.createElement(
                                "tr",
                                { className: "subtle" },
                                React.createElement("th", null, "Open interest"),
                                React.createElement("th", null, "Change"),
                                React.createElement("th", null, "Traded"),
                                React.createElement("th", null, "Last price"),
                                React.createElement("th", null, "%"),
                                React.createElement("th", { className: "strike" }, "ATM marked"),
                                React.createElement("th", null, "%"),
                                React.createElement("th", null, "Last price"),
                                React.createElement("th", null, "Traded"),
                                React.createElement("th", null, "Change"),
                                React.createElement("th", null, "Open interest")
                            )
                        ),
                        React.createElement(
                            "tbody",
                            null,
                            loading && !chain
                                ? React.createElement(
                                    "tr",
                                    null,
                                    React.createElement(
                                        "td",
                                        { colSpan: 11, className: "empty" },
                                        "Loading saved option-chain data…"
                                    )
                                )
                                : rows.length
                                    ? rows.map(row =>
                                        React.createElement(
                                            "tr",
                                            { key: row.strike, className: row.is_atm ? "atm" : "" },
                                            cell(number(row.ce?.open_interest)),
                                            changeCell(row.ce?.change_in_oi),
                                            cell(number(row.ce?.volume)),
                                            cell(price(row.ce?.ltp)),
                                            cell(decimal(row.ce?.iv)),
                                            React.createElement(
                                                "td",
                                                { className: "strike" },
                                                number(row.strike),
                                                row.is_atm
                                                    ? React.createElement(
                                                        "div",
                                                        { className: "pill", style: { marginTop: 5 } },
                                                        "ATM"
                                                    )
                                                    : null
                                            ),
                                            cell(decimal(row.pe?.iv)),
                                            cell(price(row.pe?.ltp)),
                                            cell(number(row.pe?.volume)),
                                            changeCell(row.pe?.change_in_oi),
                                            cell(number(row.pe?.open_interest))
                                        )
                                    )
                                    : React.createElement(
                                        "tr",
                                        null,
                                        React.createElement(
                                            "td",
                                            { colSpan: 11, className: "empty" },
                                            error
                                                ? "No saved option-chain data is available."
                                                : "No strikes were returned for this expiry."
                                        )
                                    )
                        )
                    )
                ),

                React.createElement(
                    "div",
                    { className: "table-caption" },
                    React.createElement(
                        "span",
                        null,
                        `${chain?.strike_pairs_returned ?? rows.length} strike pairs returned · Expiry ${chain?.expiry || "—"}`
                    ),
                    React.createElement(
                        "span",
                        null,
                        `Call OI ${number(summary.ce_total_oi)} · Put OI ${number(summary.pe_total_oi)}`
                    )
                )
            ),

            React.createElement(
                "footer",
                { className: "footer" },
                React.createElement("span", null, "ISOQUANT · Research environment"),
                React.createElement(
                    "span",
                    null,
                    "Stored market data · No live orders · Not investment advice"
                )
            )
        );
    }

    function nav() {
        const items = [
            ["Overview", "/overview/"],
            ["Futures", "/"],
            ["Option Chain", "/options/"],
            ["Indicators", "/indicators/"],
            ["Strategy Builder", "/advanced-strategy/"],
            ["Backtesting", "/backtesting/"],
            ["Paper Trading", "/rl-prediction/paper-trading/"],
            ["Data Centre", "/data-centre/"],
            ["RL Agent", "/rl-agent/"],
            ["RL Prediction", "/rl-prediction/"],
        ];

        return React.createElement(
            "nav",
            { className: "nav" },
            items.map(([label, href]) =>
                React.createElement(
                    "a",
                    {
                        key: label,
                        href,
                        className: label === "Option Chain" ? "active" : "",
                    },
                    label
                )
            )
        );
    }

    function stat(label, value, sub) {
        return React.createElement(
            "div",
            { className: "stat", key: label },
            React.createElement("div", { className: "stat-label" }, label),
            React.createElement("div", { className: "stat-value metric-value" }, value),
            React.createElement("div", { className: "stat-sub" }, sub)
        );
    }

    function cell(value) {
        return React.createElement("td", null, value);
    }

    function changeCell(value) {
        const amount = Number(value);
        const css =
            Number.isFinite(amount) && amount > 0
                ? "positive"
                : Number.isFinite(amount) && amount < 0
                    ? "negative"
                    : "muted-cell";

        return React.createElement(
            "td",
            { className: css },
            Number.isFinite(amount) && amount > 0
                ? `+${number(amount)}`
                : number(value)
        );
    }

    ReactDOM.createRoot(document.getElementById("root")).render(
        React.createElement(App)
    );
})();
