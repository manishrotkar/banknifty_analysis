(() => {
  const { useState, useEffect, useMemo, useRef } = React;

  const money = n =>
    n == null || !Number.isFinite(Number(n))
      ? "—"
      : Number(n).toLocaleString("en-IN", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2
        });

  const integer = n =>
    n == null || !Number.isFinite(Number(n))
      ? "—"
      : Number(n).toLocaleString("en-IN");

  const dateTime = value => {
    if (!value) return "—";

    const d = new Date(value);

    return Number.isNaN(d.getTime())
      ? String(value)
      : d.toLocaleString("en-IN", {
          timeZone: "Asia/Kolkata",
          dateStyle: "medium",
          timeStyle: "short"
        }) + " IST";
  };

  const api = async url => {
    const response = await fetch(url, {
      headers: { Accept: "application/json" }
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || data.error || "API request failed"
      );
    }

    return data;
  };

  function App() {
    const [data, setData] = useState(null);
    const [instrumentId, setInstrumentId] = useState("");
    const [refreshing, setRefreshing] = useState(false);
    const [refreshMessage, setRefreshMessage] = useState("");
    const [refreshVersion, setRefreshVersion] = useState(0);
    const [timeframe, setTimeframe] = useState("15m");
    const [limit, setLimit] = useState("500");
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    const [showVwap, setShowVwap] = useState(true);
    const [showBollinger, setShowBollinger] = useState(true);
    const [showEmas, setShowEmas] = useState(true);
    const [showSupertrend, setShowSupertrend] = useState(true);

    const priceRef = useRef(null);
    const rsiRef = useRef(null);
    const atrRef = useRef(null);
    const macdRef = useRef(null);
    const adxRef = useRef(null);
    const charts = useRef([]);

    // ----------------------------------------------------------
    // LOAD AVAILABLE INSTRUMENTS
    // ----------------------------------------------------------

    useEffect(() => {
      let active = true;

      api("/api/indicators/instruments/")
        .then(response => {
          if (!active) return;

          setData(response);

          const first =
            response.instruments?.find(
              item => item.symbol === "BANKNIFTY"
            ) || response.instruments?.[0];

          if (first) {
            setInstrumentId(String(first.id));
          }
        })
        .catch(e => {
          if (active) setError(e.message);
        })
        .finally(() => {
          if (active) setLoading(false);
        });

      return () => {
        active = false;
      };
    }, []);

    // ----------------------------------------------------------
    // LOAD INDICATOR CANDLES
    // ----------------------------------------------------------

    useEffect(() => {
      if (!instrumentId) return;

      let active = true;

      setResult(null);
      setError("");
      setLoading(true);

      const url =
        `/api/indicators/candles/?instrument_id=${encodeURIComponent(instrumentId)}` +
        `&timeframe=${encodeURIComponent(timeframe)}` +
        `&limit=${encodeURIComponent(limit)}`;

      api(url)
        .then(response => {
          if (active) setResult(response);
        })
        .catch(e => {
          if (active) setError(e.message);
        })
        .finally(() => {
          if (active) setLoading(false);
        });

      return () => {
        active = false;
      };
    }, [instrumentId, timeframe, limit, refreshVersion]);

    // ----------------------------------------------------------
    // MANUAL FYERS DATA REFRESH
    // ----------------------------------------------------------

    async function handleRefresh() {
      if (!instrumentId || refreshing) return;

      const csrfToken = document.querySelector(
        '#csrf-form input[name="csrfmiddlewaretoken"]'
      )?.value;

      if (!csrfToken) {
        setRefreshMessage(
          "CSRF token missing. Reload the page and try again."
        );
        return;
      }

      setRefreshing(true);
      setRefreshMessage("");
      setError("");

      try {
        const response = await fetch(
          "/api/indicators/refresh/",
          {
            method: "POST",
            headers: {
              Accept: "application/json",
              "Content-Type":
                "application/x-www-form-urlencoded;charset=UTF-8",
              "X-CSRFToken": csrfToken
            },
            body: new URLSearchParams({
              instrument_id: instrumentId
            })
          }
        );

        const payload = await response.json();

        if (!response.ok) {
          throw new Error(
            payload.detail ||
            payload.error ||
            "Refresh request failed"
          );
        }

        setRefreshMessage(
          `Refresh complete. Inserted: ${payload.inserted ?? 0}, skipped: ${payload.skipped ?? 0}.`
        );

        // Reload candles after a successful refresh.
        setRefreshVersion(version => version + 1);
      } catch (e) {
        setRefreshMessage(`Refresh failed: ${e.message}`);
      } finally {
        setRefreshing(false);
      }
    }

    // ----------------------------------------------------------
    // SELECTED INSTRUMENT AND CANDLES
    // ----------------------------------------------------------

    const instruments = data?.instruments || [];

    const selected = instruments.find(
      item => String(item.id) === instrumentId
    );

    const candles = result?.candles || [];
    const latest = candles[candles.length - 1];

    // Use the two latest candles in the selected timeframe.
    // This declaration must appear only once.
    const previous =
      candles.length > 1
        ? candles[candles.length - 2]
        : null;

    // ----------------------------------------------------------
    // PRICE CHANGE
    // ----------------------------------------------------------

    const priceChange =
      latest && previous
        ? Number(latest.close) - Number(previous.close)
        : null;

    const priceChangePct =
      priceChange != null &&
      previous &&
      Number(previous.close) !== 0
        ? (priceChange / Number(previous.close)) * 100
        : null;

    // ----------------------------------------------------------
    // OPEN INTEREST CHANGE
    // ----------------------------------------------------------

    const oiChange =
      latest?.open_interest != null &&
      previous?.open_interest != null
        ? Number(latest.open_interest) -
          Number(previous.open_interest)
        : null;

    const oiChangePct =
      oiChange != null &&
      previous?.open_interest != null &&
      Number(previous.open_interest) !== 0
        ? (oiChange / Number(previous.open_interest)) * 100
        : null;

    // ----------------------------------------------------------
    // PRICE + OI POSITIONING CLASSIFICATION
    // ----------------------------------------------------------

    let oiSignal = "UNAVAILABLE";

    if (
      priceChange != null &&
      oiChange != null &&
      Number.isFinite(priceChange) &&
      Number.isFinite(oiChange)
    ) {
      if (priceChange > 0 && oiChange > 0) {
        oiSignal = "LONG BUILDUP";
      } else if (priceChange < 0 && oiChange > 0) {
        oiSignal = "SHORT BUILDUP";
      } else if (priceChange > 0 && oiChange < 0) {
        oiSignal = "SHORT COVERING";
      } else if (priceChange < 0 && oiChange < 0) {
        oiSignal = "LONG UNWINDING";
      } else {
        oiSignal = "MIXED / NO CHANGE";
      }
    }

    // ----------------------------------------------------------
    // DATA COMPLETENESS
    // ----------------------------------------------------------

    const completeCount = useMemo(
      () => candles.filter(c => c.complete === true).length,
      [candles]
    );

    // ----------------------------------------------------------
    // REGULAR NSE SESSION WARNING
    // ----------------------------------------------------------

    const outsideSessionCount = useMemo(
      () =>
        candles.filter(c => {
          const d = new Date(c.timestamp);

          if (Number.isNaN(d.getTime())) return false;

          const parts = new Intl.DateTimeFormat("en-GB", {
            timeZone: "Asia/Kolkata",
            hour: "2-digit",
            minute: "2-digit",
            hourCycle: "h23"
          }).formatToParts(d);

          const hour = Number(
            parts.find(p => p.type === "hour")?.value
          );

          const minute = Number(
            parts.find(p => p.type === "minute")?.value
          );

          const t = hour * 60 + minute;

          return t < 555 || t >= 930;
        }).length,
      [candles]
    );

    // ----------------------------------------------------------
    // CHARTS
    // ----------------------------------------------------------

    useEffect(() => {
      charts.current.forEach(chart => chart?.destroy());
      charts.current = [];

      if (!candles.length || !window.Chart) return;

      const labels = candles.map(c => {
        const d = new Date(c.timestamp);

        return Number.isNaN(d.getTime())
          ? String(c.timestamp)
          : d.toLocaleString("en-IN", {
              timeZone: "Asia/Kolkata",
              day: "2-digit",
              month: "short",
              hour: "2-digit",
              minute: "2-digit",
              hourCycle: "h23"
            });
      });

      const makeChart = (canvas, config) => {
        if (!canvas) return;

        charts.current.push(
          new Chart(canvas, config)
        );
      };

      const commonOptions = {
        responsive: true,
        maintainAspectRatio: false,
        interaction: {
          intersect: false,
          mode: "index"
        },
        plugins: {
          legend: {
            labels: {
              color: "#c8d4e3",
              boxWidth: 12
            }
          },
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
              maxTicksLimit: 9,
              maxRotation: 0
            },
            grid: {
              color: "rgba(140,155,176,.08)"
            }
          },
          y: {
            ticks: {
              color: "#8c9bb0",
              callback: v =>
                Number(v).toLocaleString("en-IN")
            },
            grid: {
              color: "rgba(140,155,176,.1)"
            }
          }
        }
      };

      // Price, EMA, VWAP, Bollinger Bands & Supertrend chart.
      const priceDatasets = [
        {
          label: "Close",
          data: candles.map(c => c.close),
          borderColor: "#68d5ce",
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.12
        }
      ];
      if (showVwap) {
        priceDatasets.push({
          label: "VWAP",
          data: candles.map(c => c.vwap),
          borderColor: "#f59e0b",
          borderWidth: 1.7,
          borderDash: [5, 3],
          pointRadius: 0,
          spanGaps: false
        });
      }
      if (showEmas) {
        priceDatasets.push(
          { label: "EMA 9", data: candles.map(c => c.ema9), borderColor: "#e7c879", borderWidth: 1.3, pointRadius: 0, spanGaps: false },
          { label: "EMA 21", data: candles.map(c => c.ema21), borderColor: "#77aaff", borderWidth: 1.3, pointRadius: 0, spanGaps: false },
          { label: "EMA 50", data: candles.map(c => c.ema50), borderColor: "#c49bff", borderWidth: 1.3, pointRadius: 0, spanGaps: false }
        );
      }
      if (showSupertrend) {
        priceDatasets.push({
          label: "Supertrend(10,3)",
          data: candles.map(c => c.supertrend),
          borderColor: "#ff7f87",
          borderWidth: 1.6,
          pointRadius: 0,
          spanGaps: false
        });
      }
      if (showBollinger) {
        priceDatasets.push(
          { label: "BB Upper", data: candles.map(c => c.bb_upper), borderColor: "rgba(148,163,184,0.55)", borderWidth: 1, borderDash: [3, 3], pointRadius: 0, spanGaps: false },
          { label: "BB Lower", data: candles.map(c => c.bb_lower), borderColor: "rgba(148,163,184,0.55)", borderWidth: 1, borderDash: [3, 3], pointRadius: 0, spanGaps: false }
        );
      }
      makeChart(priceRef.current, {
        type: "line",
        data: { labels, datasets: priceDatasets },
        options: commonOptions
      });

      // RSI chart with 80 / 20 overbought-oversold reference lines.
      makeChart(rsiRef.current, {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "RSI 14", data: candles.map(c => c.rsi14), borderColor: "#e7c879", borderWidth: 1.7, pointRadius: 0, spanGaps: false },
            { label: "OB 80", data: candles.map(() => 80), borderColor: "rgba(248,113,113,0.45)", borderWidth: 1, borderDash: [4, 4], pointRadius: 0 },
            { label: "OS 20", data: candles.map(() => 20), borderColor: "rgba(74,222,128,0.45)", borderWidth: 1, borderDash: [4, 4], pointRadius: 0 }
          ]
        },
        options: {
          ...commonOptions,
          scales: {
            ...commonOptions.scales,
            y: { min: 0, max: 100, ticks: { color: "#8c9bb0" }, grid: { color: "rgba(140,155,176,.1)" } }
          }
        }
      });

      // ATR chart.
      makeChart(atrRef.current, {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "ATR 10", data: candles.map(c => c.atr10), borderColor: "#77aaff", borderWidth: 1.6, pointRadius: 0, spanGaps: false }
          ]
        },
        options: commonOptions
      });

      // MACD (12, 26, 9) chart.
      makeChart(macdRef.current, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              type: "bar",
              label: "MACD Hist",
              data: candles.map(c => c.macd_hist),
              backgroundColor: candles.map(c => (c.macd_hist != null && c.macd_hist >= 0 ? "rgba(74,222,128,0.48)" : "rgba(248,113,113,0.48)"))
            },
            { type: "line", label: "MACD", data: candles.map(c => c.macd), borderColor: "#38bdf8", borderWidth: 1.6, pointRadius: 0, spanGaps: false },
            { type: "line", label: "Signal", data: candles.map(c => c.macd_signal), borderColor: "#f59e0b", borderWidth: 1.4, pointRadius: 0, spanGaps: false }
          ]
        },
        options: commonOptions
      });

      // ADX (14) + DI+ / DI- Trend Strength chart.
      makeChart(adxRef.current, {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "ADX 14", data: candles.map(c => c.adx14), borderColor: "#c49bff", borderWidth: 1.9, pointRadius: 0, spanGaps: false },
            { label: "+DI 14", data: candles.map(c => c.plus_di14), borderColor: "#4ade80", borderWidth: 1.2, pointRadius: 0, spanGaps: false },
            { label: "-DI 14", data: candles.map(c => c.minus_di14), borderColor: "#f87171", borderWidth: 1.2, pointRadius: 0, spanGaps: false },
            { label: "Trend 25", data: candles.map(() => 25), borderColor: "rgba(148,163,184,0.45)", borderWidth: 1, borderDash: [4, 4], pointRadius: 0 }
          ]
        },
        options: {
          ...commonOptions,
          scales: {
            ...commonOptions.scales,
            y: { min: 0, max: 100, ticks: { color: "#8c9bb0" }, grid: { color: "rgba(140,155,176,.1)" } }
          }
        }
      });

      return () => {
        charts.current.forEach(chart => chart?.destroy());
        charts.current = [];
      };
    }, [result, showVwap, showBollinger, showEmas, showSupertrend]);

    // ----------------------------------------------------------
    // REUSABLE DISPLAY COMPONENTS
    // ----------------------------------------------------------

    function stat(label, value, sub) {
      return React.createElement(
        "div",
        { className: "stat", key: label },
        React.createElement(
          "div",
          { className: "stat-label" },
          label
        ),
        React.createElement(
          "div",
          { className: "stat-value" },
          value
        ),
        React.createElement(
          "div",
          { className: "stat-sub" },
          sub
        )
      );
    }

    function detail(label, value) {
      return React.createElement(
        "div",
        { className: "detail", key: label },
        React.createElement("label", null, label),
        React.createElement("strong", null, value)
      );
    }

    // ----------------------------------------------------------
    // DASHBOARD RENDER
    // ----------------------------------------------------------

    return React.createElement(
      "main",
      { className: "app" },

      // Header.
      React.createElement(
        "header",
        { className: "topbar" },

        React.createElement(
          "div",
          { className: "brand" },
          React.createElement(
            "div",
            { className: "brand-mark" },
            "IQ"
          ),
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
            "Historical data · Read-only"
          ),

          React.createElement(
            "button",
            {
              onClick: handleRefresh,
              disabled: refreshing || !instrumentId
            },
            refreshing ? "Refreshing…" : "↻ Refresh data"
          ),

          React.createElement(
            "span",
            {
              className: "status",
              role: "status"
            },
            refreshMessage
          )
        )
      ),

      // Hero.
      React.createElement(
        "section",
        { className: "hero" },

        React.createElement(
          "div",
          null,
          React.createElement(
            "div",
            { className: "eyebrow" },
            "Market research / Technical indicators"
          ),
          React.createElement("h2", null, "Indicators"),
          React.createElement(
            "p",
            null,
            "Multi-timeframe price trends, momentum and volatility."
          )
        ),

        React.createElement(
          "div",
          { className: "hero-meta" },
          React.createElement(
            "div",
            null,
            "SOURCE · STORED 1-MINUTE CANDLES"
          ),
          React.createElement(
            "div",
            null,
            "EMA · RSI · SUPERTREND · ATR"
          )
        )
      ),

      // Unified ISOQUANT Navigation.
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
              className: label === "Indicators" ? "active" : ""
            },
            label
          )
        )
      ),

      // API errors.
      error
        ? React.createElement(
            "div",
            { className: "error" },
            "Data request issue: " + error
          )
        : null,

      // Filters.
      React.createElement(
        "section",
        { className: "filters" },

        React.createElement(
          "select",
          {
            "aria-label": "Futures contract",
            value: instrumentId,
            onChange: e => setInstrumentId(e.target.value)
          },
          instruments.map(item =>
            React.createElement(
              "option",
              {
                key: item.id,
                value: String(item.id)
              },
              `${item.symbol} · ${item.expiry || "No expiry"} · ${item.contract_symbol}`
            )
          )
        ),

        React.createElement(
          "select",
          {
            "aria-label": "Timeframe",
            value: timeframe,
            onChange: e => setTimeframe(e.target.value)
          },
          [
            ["1m", "1 minute"],
            ["5m", "5 minutes"],
            ["15m", "15 minutes"],
            ["1h", "1 hour"],
            ["1d", "Daily"]
          ].map(([value, label]) =>
            React.createElement(
              "option",
              { key: value, value },
              label
            )
          )
        ),

        React.createElement(
          "select",
          {
            "aria-label": "History limit",
            value: limit,
            onChange: e => setLimit(e.target.value)
          },
          [250, 500, 1000, 2000].map(n =>
            React.createElement("option", { key: n, value: String(n) }, `Last ${n.toLocaleString()} bars`)
          )
        ),

        React.createElement(
          "div",
          { style: { display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" } },
          [
            ["VWAP", showVwap, () => setShowVwap(v => !v)],
            ["Bollinger", showBollinger, () => setShowBollinger(v => !v)],
            ["EMA 9/21/50", showEmas, () => setShowEmas(v => !v)],
            ["Supertrend", showSupertrend, () => setShowSupertrend(v => !v)]
          ].map(([lbl, on, toggle]) =>
            React.createElement(
              "button",
              {
                key: lbl,
                type: "button",
                onClick: toggle,
                className: "pill",
                style: {
                  cursor: "pointer",
                  background: on ? "rgba(56,189,248,0.18)" : "transparent",
                  borderColor: on ? "#38bdf8" : "#334155",
                  color: on ? "#e0f2fe" : "#94a3b8"
                }
              },
              `${on ? "✓ " : ""}${lbl}`
            )
          )
        )
      ),

      // Multi-Timeframe Confluence Strip (5m / 15m / 1h / 1d).
      (result?.mtf_confluence?.length)
        ? React.createElement(
            "section",
            { className: "panel", style: { marginBottom: 16 } },
            React.createElement(
              "div",
              { className: "panel-head" },
              React.createElement("div", null,
                React.createElement("h3", null, "Multi-Timeframe Confluence (5m / 15m / 1h / 1d)"),
                React.createElement("div", { className: "subtle" }, "Click any timeframe card to switch chart instantly")
              )
            ),
            React.createElement(
              "div",
              { className: "stats", style: { marginBottom: 0 } },
              result.mtf_confluence.map(tf =>
                React.createElement(
                  "div",
                  {
                    key: tf.timeframe,
                    className: "stat",
                    onClick: () => setTimeframe(tf.timeframe),
                    style: {
                      cursor: "pointer",
                      borderColor: tf.timeframe === timeframe ? "#38bdf8" : undefined
                    }
                  },
                  React.createElement("div", { className: "stat-label" }, `${tf.timeframe.toUpperCase()} CONFLUENCE`),
                  React.createElement(
                    "div",
                    {
                      className: "stat-value",
                      style: {
                        color: tf.signal === "BULLISH" ? "#4ade80" : tf.signal === "BEARISH" ? "#f87171" : "#fbbf24"
                      }
                    },
                    tf.signal
                  ),
                  React.createElement(
                    "div",
                    { className: "stat-sub" },
                    `ST ${tf.supertrend} · EMA ${tf.ema_bias} · RSI ${tf.rsi14 ?? "—"} · ADX ${tf.adx14 ?? "—"}`
                  )
                )
              )
            )
          )
        : null,

      // Summary statistics.
      React.createElement(
        "section",
        { className: "stats" },

        stat(
          "CANDLES RETURNED",
          integer(result?.returned),
          "Selected timeframe"
        ),

        stat(
          "COMPLETE BARS",
          integer(completeCount),
          "Based on API completeness flag"
        ),

        stat(
          "LATEST CLOSE",
          money(latest?.close),
          latest
            ? dateTime(latest.timestamp)
            : "Waiting for candles"
        ),

        stat(
          "SUPERTREND",
          latest?.supertrend_direction || "—",
          "Direction from indicator API"
        )
      ),

      // OHLCV and open-interest analysis panel.
      React.createElement(
        "section",
        {
          className: "panel",
          style: { marginBottom: 16 }
        },

        React.createElement(
          "div",
          { className: "panel-head" },

          React.createElement(
            "div",
            null,
            React.createElement(
              "h3",
              null,
              "OHLCV & Open Interest"
            ),
            React.createElement(
              "div",
              { className: "subtle" },
              `${selected?.contract_symbol || "No contract"} · ${timeframe} · ${latest ? dateTime(latest.timestamp) : "No candle"}`
            )
          ),

          React.createElement(
            "span",
            { className: "pill" },
            latest?.complete === true
              ? "COMPLETE CANDLE"
              : latest?.complete === false
                ? "INCOMPLETE CANDLE"
                : "COMPLETENESS UNKNOWN"
          )
        ),

        React.createElement(
          "div",
          { className: "details-grid" },

          detail("OPEN", money(latest?.open)),
          detail("HIGH", money(latest?.high)),
          detail("LOW", money(latest?.low)),
          detail("CLOSE", money(latest?.close)),
          detail("VOLUME", integer(latest?.volume)),
          detail(
            "OPEN INTEREST",
            integer(latest?.open_interest)
          ),

          detail(
            "PRICE CHANGE",
            priceChange == null ? "—" : money(priceChange)
          ),

          detail(
            "PRICE CHANGE %",
            priceChangePct == null
              ? "—"
              : `${priceChangePct.toFixed(2)}%`
          ),

          detail(
            "OI CHANGE",
            oiChange == null ? "—" : integer(oiChange)
          ),

          detail(
            "OI CHANGE %",
            oiChangePct == null
              ? "—"
              : `${oiChangePct.toFixed(2)}%`
          ),

          detail("POSITIONING SIGNAL", oiSignal),

          detail(
            "COMPARISON",
            previous
              ? `${timeframe} vs previous ${timeframe}`
              : "Not enough candles"
          )
        )
      ),

      // Session warning.
      outsideSessionCount > 0
        ? React.createElement(
            "div",
            {
              className: "notice",
              style: { marginBottom: 16 }
            },
            React.createElement(
              "strong",
              null,
              "Session-time warning"
            ),
            React.createElement("br"),
            `${outsideSessionCount} displayed candles have timestamps outside the regular 09:15–15:30 IST session. Review the source timestamps before using them for signals.`
          )
        : null,

      // Price, EMA and Supertrend chart.
      React.createElement(
        "section",
        {
          className: "panel",
          style: { marginBottom: 16 }
        },

        React.createElement(
          "div",
          { className: "panel-head" },

          React.createElement(
            "div",
            null,
            React.createElement(
              "h3",
              null,
              "Price, EMA and Supertrend"
            ),
            React.createElement(
              "div",
              { className: "subtle" },
              selected
                ? `${selected.contract_symbol} · ${timeframe}`
                : "Select a contract"
            )
          ),

          React.createElement(
            "span",
            { className: "pill" },
            loading
              ? "LOADING"
              : `${candles.length} BARS`
          )
        ),

        React.createElement(
          "div",
          { className: "chart-wrap" },

          candles.length
            ? React.createElement(
                "canvas",
                { ref: priceRef }
              )
            : React.createElement(
                "div",
                { className: "empty" },
                loading
                  ? "Loading indicator candles…"
                  : "No candles returned."
              )
        ),

        React.createElement(
          "div",
          { className: "footer" },
          React.createElement(
            "span",
            null,
            "Timestamps displayed in IST"
          ),
          React.createElement(
            "span",
            null,
            "Historical data · No live orders"
          )
        )
      ),

      // RSI and ATR charts.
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
              React.createElement("h3", null, "RSI 14"),
              React.createElement(
                "div",
                { className: "subtle" },
                "Momentum oscillator · scale 0–100"
              )
            ),

            React.createElement(
              "span",
              { className: "pill" },
              money(latest?.rsi14)
            )
          ),

          React.createElement(
            "div",
            { className: "chart-wrap" },
            candles.length
              ? React.createElement(
                  "canvas",
                  { ref: rsiRef }
                )
              : null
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
              React.createElement("h3", null, "ATR 10"),
              React.createElement(
                "div",
                { className: "subtle" },
                "Average true range · volatility measure"
              )
            ),

            React.createElement(
              "span",
              { className: "pill" },
              money(latest?.atr10)
            )
          ),

          React.createElement(
            "div",
            { className: "chart-wrap" },
            candles.length
              ? React.createElement(
                  "canvas",
                  { ref: atrRef }
                )
              : null
          )
        )
      ),

      // MACD (12, 26, 9) and ADX (14) charts.
      React.createElement(
        "section",
        { className: "layout", style: { marginTop: 16 } },
        React.createElement(
          "div",
          { className: "panel" },
          React.createElement(
            "div",
            { className: "panel-head" },
            React.createElement("div", null,
              React.createElement("h3", null, "MACD (12, 26, 9)"),
              React.createElement("div", { className: "subtle" }, "Trend momentum · histogram + signal crossover")
            ),
            React.createElement("span", { className: "pill" }, latest?.macd_hist != null ? `Hist ${Number(latest.macd_hist).toFixed(2)}` : "—")
          ),
          React.createElement("div", { className: "chart-wrap" }, candles.length ? React.createElement("canvas", { ref: macdRef }) : null)
        ),
        React.createElement(
          "div",
          { className: "panel" },
          React.createElement(
            "div",
            { className: "panel-head" },
            React.createElement("div", null,
              React.createElement("h3", null, "ADX 14 & Directional Index (+DI / −DI)"),
              React.createElement("div", { className: "subtle" }, "Trend strength · >25 trending, <20 choppy range")
            ),
            React.createElement("span", { className: "pill" }, latest?.adx14 != null ? `ADX ${Number(latest.adx14).toFixed(1)}` : "—")
          ),
          React.createElement("div", { className: "chart-wrap" }, candles.length ? React.createElement("canvas", { ref: adxRef }) : null)
        )
      ),

      // Latest technical indicator values.
      React.createElement(
        "section",
        {
          className: "panel",
          style: { marginTop: 16 }
        },

        React.createElement(
          "div",
          { className: "panel-head" },

          React.createElement(
            "div",
            null,
            React.createElement(
              "h3",
              null,
              "Latest indicator values"
            ),
            React.createElement(
              "div",
              { className: "subtle" },
              latest
                ? dateTime(latest.timestamp)
                : "Waiting for data"
            )
          )
        ),

        React.createElement(
          "div",
          { className: "details-grid" },

          detail("VWAP (SESSION)", money(latest?.vwap)),
          detail("EMA 9", money(latest?.ema9)),
          detail("EMA 21", money(latest?.ema21)),
          detail("EMA 50", money(latest?.ema50)),
          detail("BB UPPER / LOWER", latest?.bb_upper != null ? `${money(latest.bb_upper)} / ${money(latest.bb_lower)}` : "—"),
          detail("BB WIDTH %", latest?.bb_width_pct != null ? `${Number(latest.bb_width_pct).toFixed(2)}%` : "—"),
          detail("RSI 14", money(latest?.rsi14)),
          detail("MACD / SIGNAL", latest?.macd != null ? `${Number(latest.macd).toFixed(2)} / ${latest.macd_signal != null ? Number(latest.macd_signal).toFixed(2) : "—"}` : "—"),
          detail("ADX 14 (+DI / −DI)", latest?.adx14 != null ? `${latest.adx14} (${latest.plus_di14} / ${latest.minus_di14})` : "—"),
          detail("SUPERTREND", money(latest?.supertrend)),
          detail("DIRECTION", latest?.supertrend_direction || "—"),
          detail("ATR 10 (%)", latest?.atr10 != null ? `${money(latest.atr10)} (${latest.atr_pct ?? "—"}%)` : "—"),
          detail("CANDLE COMPLETE", latest?.complete == null ? "—" : (latest.complete ? "YES" : "NO"))
        )
      ),

      // Footer.
      React.createElement(
        "footer",
        { className: "footer" },
        React.createElement(
          "span",
          null,
          "ISOQUANT · Technical research"
        ),
        React.createElement(
          "span",
          null,
          "Read-only historical data · Not investment advice"
        )
      )
    );
  }

  ReactDOM.createRoot(
    document.getElementById("root")
  ).render(
    React.createElement(App)
  );
})();
