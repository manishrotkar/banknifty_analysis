
(() => {
    const { useState, useEffect, useMemo, useRef } = React;

    const money = n =>
        n == null ? "—" : Number(n).toLocaleString("en-IN", {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        });

    const integer = n =>
        n == null ? "—" : Number(n).toLocaleString("en-IN");

    const dateTime = v =>
        v ? new Date(v).toLocaleString("en-IN", {
            dateStyle: "medium",
            timeStyle: "short",
            timeZone: "Asia/Kolkata"
        }) + " IST" : "—";

    const dateOnly = v => {
        if (!v) return "—";
        const date = String(v).slice(0, 10);
        const parsed = new Date(`${date}T00:00:00Z`);
        return Number.isNaN(parsed.getTime())
            ? date
            : parsed.toLocaleDateString("en-IN", {
                day: "2-digit",
                month: "short",
                year: "numeric",
                timeZone: "UTC"
            });
    };

    // Use the Indian market date, not the browser's local date.
    const istToday = () => {
        const parts = new Intl.DateTimeFormat("en-CA", {
            timeZone: "Asia/Kolkata",
            year: "numeric",
            month: "2-digit",
            day: "2-digit"
        }).formatToParts(new Date());

        const p = Object.fromEntries(parts.map(x => [x.type, x.value]));
        return `${p.year}-${p.month}-${p.day}`;
    };

    const isCurrentContract = instrument =>
        Boolean(instrument.expiry) &&
        String(instrument.expiry).slice(0, 10) >= istToday();

    const api = async url => {
        const response = await fetch(url, {
            headers: { Accept: "application/json" },
            cache: "no-store"
        });

        const payload = await response.json();

        if (!response.ok) {
            throw new Error(
                payload.detail || payload.error || "API request failed"
            );
        }

        return payload;
    };

    const csrfToken = () =>
        document.cookie
            .split("; ")
            .find(row => row.startsWith("csrftoken="))
            ?.split("=")[1] || "";

    function App() {
        const [data, setData] = useState(null);
        const [symbol, setSymbol] = useState("ALL");
        const [instrumentId, setInstrumentId] = useState("");
        const [limit, setLimit] = useState("500");
        const [history, setHistory] = useState(null);
        const [busy, setBusy] = useState(true);
        const [error, setError] = useState("");
        const [refreshing, setRefreshing] = useState(false);
        const [refreshResult, setRefreshResult] = useState(null);
        const [refreshMessage, setRefreshMessage] = useState("");
        const [historyReloadKey, setHistoryReloadKey] = useState(0);
        const [autoRefresh, setAutoRefresh] = useState(true);
        const [countdownSec, setCountdownSec] = useState(180);

        const chartRef = useRef(null);
        const chartInstance = useRef(null);
        const requestVersion = useRef(0);
        const refreshFnRef = useRef(null);

        const loadInstruments = async ({ keepSelection = true } = {}) => {
            setBusy(true);

            try {
                const payload = await api("/api/futures/");
                const valid = (payload.instruments || [])
                    .filter(isCurrentContract)
                    .sort((a, b) =>
                        String(a.symbol).localeCompare(String(b.symbol)) ||
                        String(a.expiry).localeCompare(String(b.expiry))
                    );

                const filteredPayload = {
                    ...payload,
                    instruments: valid,
                    count: valid.length,
                    symbols: [...new Set(valid.map(x => x.symbol))].sort()
                };

                setData(filteredPayload);

                setInstrumentId(previous => {
                    if (
                        keepSelection &&
                        previous &&
                        valid.some(x => String(x.id) === previous)
                    ) {
                        return previous;
                    }

                    const first = valid.find(x => x.latest) || valid[0];
                    return first ? String(first.id) : "";
                });

                setError("");
            } catch (e) {
                setError(e.message);
            } finally {
                setBusy(false);
            }
        };

        useEffect(() => {
            loadInstruments({ keepSelection: false });
        }, []);

        const symbols = useMemo(
            () => data?.symbols || [],
            [data]
        );

        const filtered = useMemo(
            () => (data?.instruments || []).filter(
                x => symbol === "ALL" || x.symbol === symbol
            ),
            [data, symbol]
        );

        useEffect(() => {
            if (!filtered.length) {
                setInstrumentId("");
                return;
            }

            if (!filtered.some(x => String(x.id) === instrumentId)) {
                const first = filtered.find(x => x.latest) || filtered[0];
                setInstrumentId(String(first.id));
            }
        }, [filtered, instrumentId]);

        useEffect(() => {
            if (!instrumentId) {
                setHistory(null);
                return;
            }

            let live = true;
            const version = ++requestVersion.current;
            setHistory(null);

            api(
                `/api/futures/candles/?instrument_id=${encodeURIComponent(instrumentId)}&limit=${encodeURIComponent(limit)}`
            )
                .then(payload => {
                    if (live && version === requestVersion.current) {
                        setHistory(payload);
                        setError("");
                    }
                })
                .catch(e => {
                    if (live && version === requestVersion.current) {
                        setHistory(null);
                        setError(e.message);
                    }
                });

            return () => {
                live = false;
            };
        }, [instrumentId, limit, historyReloadKey]);

        useEffect(() => {
            if (chartInstance.current) {
                chartInstance.current.destroy();
                chartInstance.current = null;
            }

            if (!history || !chartRef.current || !history.candles.length) {
                return;
            }

            const candles = history.candles;

            chartInstance.current = new Chart(
                chartRef.current.getContext("2d"),
                {
                    type: "line",
                    data: {
                        labels: candles.map(c =>
                            new Date(c.timestamp).toLocaleString("en-IN", {
                                day: "2-digit",
                                month: "short",
                                hour: "2-digit",
                                minute: "2-digit",
                                timeZone: "Asia/Kolkata"
                            })
                        ),
                        datasets: [{
                            label: "Close",
                            data: candles.map(c =>
                                c.close == null ? null : Number(c.close)
                            ),
                            borderColor: "#68d5ce",
                            backgroundColor: "rgba(104,213,206,.08)",
                            fill: true,
                            borderWidth: 1.7,
                            pointRadius: 0,
                            tension: 0.16,
                            spanGaps: false
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {
                            intersect: false,
                            mode: "index"
                        },
                        plugins: {
                            legend: { display: false },
                            tooltip: {
                                backgroundColor: "#111925",
                                borderColor: "#263244",
                                borderWidth: 1
                            }
                        },
                        scales: {
                            x: {
                                ticks: {
                                    color: "#8c9bb0",
                                    maxTicksLimit: 8,
                                    maxRotation: 0
                                },
                                grid: { color: "rgba(140,155,176,.08)" }
                            },
                            y: {
                                ticks: {
                                    color: "#8c9bb0",
                                    callback: v => Number(v).toLocaleString("en-IN")
                                },
                                grid: { color: "rgba(140,155,176,.1)" }
                            }
                        }
                    }
                }
            );

            return () => {
                if (chartInstance.current) {
                    chartInstance.current.destroy();
                    chartInstance.current = null;
                }
            };
        }, [history]);

        const selected =
            filtered.find(x => String(x.id) === instrumentId) || null;

        const totalCandles = filtered.reduce(
            (total, item) => total + Number(item.candle_count || 0),
            0
        );

        const current = selected?.latest;

        const refresh = async () => {
            if (refreshing) return;
            setCountdownSec(180);

            setRefreshing(true);
            setRefreshMessage("");
            setRefreshResult(null);
            setError("");

            try {
                const response = await fetch("/api/futures/refresh/", {
                    method: "POST",
                    headers: {
                        Accept: "application/json",
                        "X-CSRFToken": csrfToken()
                    },
                    cache: "no-store"
                });

                const payload = await response.json();
                setRefreshResult(payload);

                if (!response.ok) {
                    throw new Error(
                        payload.detail || payload.error || "Futures refresh failed"
                    );
                }

                setRefreshMessage(
                    `Fyers refresh ${payload.status}. ` +
                    `${payload.succeeded || 0} underlyings completed; ` +
                    `${payload.inserted || 0} new and ` +
                    `${payload.updated || 0} candles updated.`
                );

                // Reload the list and force a new candle-history request.
                await loadInstruments({ keepSelection: true });
                setHistoryReloadKey(value => value + 1);
            } catch (e) {
                setRefreshMessage(`Futures refresh failed: ${e.message}`);
            } finally {
                setRefreshing(false);
            }
        };

        refreshFnRef.current = refresh;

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

        const stat = (label, value, sub) =>
            React.createElement(
                "div",
                { className: "stat", key: label },
                React.createElement("div", { className: "stat-label" }, label),
                React.createElement("div", { className: "stat-value" }, value),
                React.createElement("div", { className: "stat-sub" }, sub)
            );

        const detail = (label, value) =>
            React.createElement(
                "div",
                { className: "detail", key: label },
                React.createElement("label", null, label),
                React.createElement("strong", null, value)
            );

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
                        { className: "status" },
                        React.createElement("i", { className: "dot" }),
                        "Stored market data"
                    ),
                    React.createElement(
                        "button",
                        {
                            type: "button",
                            onClick: () => {
                                setAutoRefresh(v => !v);
                                setCountdownSec(180);
                            },
                            title: "Toggle automatic 3-minute Fyers futures refresh",
                            style: {
                                marginRight: "8px",
                                opacity: autoRefresh ? 1 : 0.72
                            }
                        },
                        autoRefresh
                            ? `⏱ Auto 3m: ON (${fmtCountdown(countdownSec)})`
                            : "⏱ Auto 3m: OFF"
                    ),
                    React.createElement(
                        "button",
                        { onClick: refresh, disabled: refreshing },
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
                    React.createElement("div", { className: "eyebrow" }, "Market data / Futures"),
                    React.createElement("h2", null, "Futures Terminal"),
                    React.createElement(
                        "p",
                        null,
                        "Explore contract-level price action, volume and open interest."
                    )
                ),
                React.createElement(
                    "div",
                    { className: "hero-meta" },
                    React.createElement("div", null, "DATASET · STORED FYERS / IMPORTED DATA"),
                    React.createElement(
                        "div",
                        null,
                        `${symbols.length || 12} underlyings · ${data?.count ?? "—"} eligible contracts`
                    )
                )
            ),

            React.createElement(
                "nav",
                { className: "nav" },
                [
                    ["Overview", "/overview/"],
                    ["Futures", "/"],
                    ["Option Chain", "/options/"],
                    ["Indicators", "/indicators/"],
                    ["Strategy Builder", "/advanced-strategy/"],
                    ["Backtesting", "/backtesting/"],
                    ["Paper Trading", "/rl-prediction/paper-trading/"],
                    ["Data Centre", "/data-centre/"],
                    ["RL Agent", "/rl-agent/"],
                    ["RL Prediction", "/rl-prediction/"]
                ].map(([label, href]) =>
                    React.createElement(
                        "a",
                        {
                            key: label,
                            href,
                            className: label === "Futures" ? "active" : ""
                        },
                        label
                    )
                )
            ),

            error
                ? React.createElement("div", { className: "error" }, `Data request issue: ${error}`)
                : null,

            refreshMessage
                ? React.createElement(
                    "div",
                    { className: refreshResult?.status === "failed" ? "error" : "notice" },
                    React.createElement("strong", null, "Futures refresh: "),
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
                                        `${result.inserted || 0} new · ${result.updated || 0} updated`
                                    )
                                )
                            )
                        )
                        : null
                )
                : null,

            React.createElement(
                "section",
                { className: "stats" },
                stat("UNDERLYINGS", symbols.length || "—", "BANKNIFTY + 11 banking stocks"),
                stat("FUTURES CONTRACTS", data?.count ?? "—", "Non-expired contracts only"),
                stat("HISTORICAL CANDLES", integer(totalCandles), "1-minute candles imported"),
                stat(
                    "SELECTED CONTRACT",
                    selected?.symbol || "Choose a contract",
                    selected?.expiry ? `Expiry ${dateOnly(selected.expiry)}` : "Select from contract table"
                )
            ),

            React.createElement(
                "div",
                { className: "filters" },
                React.createElement(
                    "select",
                    {
                        value: symbol,
                        onChange: event => setSymbol(event.target.value)
                    },
                    React.createElement("option", { value: "ALL" }, "All underlyings"),
                    symbols.map(item =>
                        React.createElement("option", { key: item, value: item }, item)
                    )
                ),
                React.createElement(
                    "select",
                    {
                        value: instrumentId,
                        onChange: event => setInstrumentId(event.target.value)
                    },
                    filtered.map(item =>
                        React.createElement(
                            "option",
                            { key: item.id, value: String(item.id) },
                            `${item.symbol} · ${item.expiry || "No expiry"}`
                        )
                    )
                ),
                React.createElement(
                    "select",
                    {
                        value: limit,
                        onChange: event => setLimit(event.target.value)
                    },
                    [250, 500, 1000, 2000].map(n =>
                        React.createElement(
                            "option",
                            { key: n, value: String(n) },
                            `Last ${n.toLocaleString()} candles`
                        )
                    )
                )
            ),

            React.createElement(
                "section",
                { className: "layout" },

                React.createElement(
                    "div",
                    { className: "panel" },
                    React.createElement(
                        "div",
                        { className: "panel-head" },
                        React.createElement(
                            "div",
                            null,
                            React.createElement("h3", null, "Close price history"),
                            React.createElement("div", { className: "subtle" }, "One-minute data · most recent candles")
                        ),
                        React.createElement(
                            "span",
                            { className: "pill" },
                            history ? `${history.returned} POINTS` : "LOADING"
                        )
                    ),
                    React.createElement(
                        "div",
                        { className: "chart-wrap" },
                        history && history.candles.length
                            ? React.createElement("canvas", { ref: chartRef })
                            : React.createElement(
                                "div",
                                { className: "empty" },
                                busy ? "Loading instruments…" :
                                    history ? "No candles match this contract." :
                                        "Loading candle history…"
                            )
                    ),
                    React.createElement(
                        "div",
                        { className: "footer" },
                        React.createElement(
                            "span",
                            null,
                            history
                                ? `${history.returned.toLocaleString()} shown of ${history.total_matching.toLocaleString()} matching candles`
                                : "Waiting for history"
                        ),
                        React.createElement("span", null, "Times displayed in IST")
                    )
                ),

                React.createElement(
                    "div",
                    { className: "panel" },
                    React.createElement(
                        "div",
                        { className: "panel-head" },
                        React.createElement(
                            "div",
                            null,
                            React.createElement("h3", null, "Contract snapshot"),
                            React.createElement("div", { className: "subtle" }, "Latest stored candle")
                        ),
                        React.createElement(
                            "span",
                            { className: "pill" },
                            current ? "STORED DATA" : "NO DATA"
                        )
                    ),
                    selected
                        ? React.createElement(
                            React.Fragment,
                            null,
                            React.createElement(
                                "div",
                                { className: "eyebrow", style: { marginBottom: 7 } },
                                selected.contract_symbol
                            ),
                            React.createElement(
                                "h2",
                                { style: { margin: "0 0 5px", fontSize: 27 } },
                                selected.symbol
                            ),
                            React.createElement(
                                "div",
                                { className: "subtle", style: { marginBottom: 17 } },
                                `Expiry ${dateOnly(selected.expiry)} · ${integer(selected.candle_count)} candles`
                            ),
                            React.createElement(
                                "div",
                                { className: "details-grid" },
                                detail("LAST CLOSE", money(current?.close)),
                                detail("OPEN", money(current?.open)),
                                detail("HIGH", money(current?.high)),
                                detail("LOW", money(current?.low)),
                                detail("VOLUME", integer(current?.volume)),
                                detail("OPEN INTEREST", integer(current?.open_interest))
                            ),
                            React.createElement(
                                "div",
                                { className: "notice" },
                                React.createElement("strong", null, "Last observation"),
                                React.createElement("br"),
                                dateTime(current?.timestamp),
                                React.createElement("br"),
                                "This is stored historical data, not a live price feed."
                            )
                        )
                        : React.createElement(
                            "div",
                            { className: "empty" },
                            busy ? "Loading contracts…" : "No eligible contracts are available."
                        )
                )
            ),

            React.createElement(
                "section",
                { className: "panel", style: { marginTop: 16 } },
                React.createElement(
                    "div",
                    { className: "panel-head" },
                    React.createElement(
                        "div",
                        null,
                        React.createElement("h3", null, "Futures contracts"),
                        React.createElement("div", { className: "subtle" }, "Select a row to inspect its price history")
                    ),
                    React.createElement(
                        "span",
                        { className: "subtle" },
                        `${filtered.length} eligible contracts`
                    )
                ),
                React.createElement(
                    "div",
                    { className: "table-wrap" },
                    React.createElement(
                        "table",
                        { className: "contracts" },
                        React.createElement(
                            "thead",
                            null,
                            React.createElement(
                                "tr",
                                null,
                                ["Underlying", "Contract", "Expiry", "Candles", "Last close",
                                    "Volume", "Open interest", "Last timestamp"
                                ].map(label => React.createElement("th", { key: label }, label))
                            )
                        ),
                        React.createElement(
                            "tbody",
                            null,
                            filtered.map(item =>
                                React.createElement(
                                    "tr",
                                    {
                                        key: item.id,
                                        className: String(item.id) === instrumentId ? "selected" : "",
                                        onClick: () => setInstrumentId(String(item.id))
                                    },
                                    React.createElement("td", { className: "sym" }, item.symbol),
                                    React.createElement("td", null, item.contract_symbol),
                                    React.createElement("td", null, dateOnly(item.expiry)),
                                    React.createElement("td", null, integer(item.candle_count)),
                                    React.createElement("td", null, money(item.latest?.close)),
                                    React.createElement("td", null, integer(item.latest?.volume)),
                                    React.createElement("td", null, integer(item.latest?.open_interest)),
                                    React.createElement("td", null, dateTime(item.last_timestamp))
                                )
                            )
                        )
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
                    "Read-only market data · No live orders · Not investment advice"
                )
            )
        );
    }

    ReactDOM.createRoot(document.getElementById("root")).render(
        React.createElement(App)
    );
})();
