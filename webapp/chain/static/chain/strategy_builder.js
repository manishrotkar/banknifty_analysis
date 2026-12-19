(function () {
  "use strict";

  const symbolSelect = document.getElementById("symbol-select");
  const statusEl = document.getElementById("analysis-status");
  if (!symbolSelect || !statusEl) return;

  const validSymbols = [
    "BANKNIFTY", "SBIN", "PNB", "KOTAKBANK", "INDUSINDBK",
    "IDFCFIRSTB", "ICICIBANK", "HDFCBANK", "FEDERALBNK",
    "CANBK", "BANKBARODA", "AXISBANK"
  ];

  const callSelect = document.getElementById("call-strike-select");
  const putSelect = document.getElementById("put-strike-select");

  let premiumChart = null;
  let combinedChart = null;
  let ivChart = null;
  let payoffChart = null;
  let currentData = null;

  const strategyPath = window.location.pathname;
  const isBullCallSpread = strategyPath.includes("/bull-call-spread/");
  const isLongVolatilityStrategy =
    strategyPath.includes("/long-straddle/") ||
    strategyPath.includes("/long-strangle/");
  const supportsPayoff = isBullCallSpread || isLongVolatilityStrategy;

  const callStrikeLabel = document.querySelector(
    'label:has(#call-strike-select) span'
  );
  const putStrikeLabel = document.querySelector(
    'label:has(#put-strike-select) span'
  );
  const summaryStats = document.querySelectorAll(".stats .stat");
  const maxProfitSummary = summaryStats[0]?.querySelector(".stat-value");
  const maxLossSummary = summaryStats[1]?.querySelector(".stat-value");
  const breakevenSummary = summaryStats[2]?.querySelector(".stat-value");
  const expirySummary = summaryStats[3]?.querySelector(".stat-value");

  if (isBullCallSpread) {
    if (callStrikeLabel) callStrikeLabel.textContent = "Buy Call Strike";
    if (putStrikeLabel) putStrikeLabel.textContent = "Sell Call Strike";
  }

  function fmt(value, digits = 2) {
    if (value === null || value === undefined || value === "" ||
        !Number.isFinite(Number(value))) return "—";
    return Number(value).toLocaleString("en-IN", {
      maximumFractionDigits: digits
    });
  }

  function setText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  }

  function savedTime(value) {
    if (!value) return "Unavailable";
    const parsed = new Date(value);
    if (Number.isNaN(parsed.getTime())) return value;
    return parsed.toLocaleString("en-IN", {
      timeZone: "Asia/Kolkata"
    }) + " IST";
  }

  function chartOptions(yTitle, isIV = false) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: {
            color: "#cbd5e1",
            usePointStyle: true,
            boxWidth: 8
          }
        },
        tooltip: {
          callbacks: {
            label(context) {
              const value = context.parsed.y;
              return context.dataset.label + ": " +
                (value === null ? "Unavailable" :
                  fmt(value) + (isIV ? "%" : ""));
            }
          }
        }
      },
      scales: {
        x: {
          title: {
            display: true,
            text: "Underlying price at expiry",
            color: "#94a3b8"
          },
          ticks: {
            color: "#94a3b8",
            maxTicksLimit: 8,
            maxRotation: 0,
            autoSkip: true,
            callback: function(value, index, ticks) {
              const label = this.getLabelForValue(value);
              const numeric = Number(label);
              return Number.isFinite(numeric)
                ? numeric.toLocaleString("en-IN", { maximumFractionDigits: 0 })
                : label;
            }
          },
          grid: { color: "rgba(148,163,184,0.10)" }
        },
        y: {
          beginAtZero: false,
          title: { display: true, text: yTitle, color: "#94a3b8" },
          ticks: {
            color: "#94a3b8",
            callback: value => isIV ? value + "%" : value
          },
          grid: { color: "rgba(148,163,184,0.10)" }
        }
      }
    };
  }

  function drawChart(canvasId, oldChart, labels, datasets, yTitle, isIV) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !window.Chart) return oldChart;

    if (oldChart) oldChart.destroy();

    return new Chart(canvas, {
      type: "line",
      data: {
        labels,
        datasets: datasets.map(dataset => ({
          ...dataset,
          spanGaps: false,
          pointRadius: 0,
          pointHoverRadius: 4,
          borderWidth: 2,
          tension: 0.12
        }))
      },
      options: chartOptions(yTitle, isIV)
    });
  }

  function findStrike(strike) {
    if (!currentData) return null;
    return currentData.rows.find(
      row => Number(row.strike) === Number(strike)
    ) || null;
  }

  function validPremium(contract) {
    if (!contract || contract.ltp === null ||
        contract.ltp === undefined) return null;
    const value = Number(contract.ltp);
    return Number.isFinite(value) && value >= 0 ? value : null;
  }

  function populateStrikeSelectors(rows, atm) {
    if (!callSelect || !putSelect) return;

    const previousCall = callSelect.value;
    const previousPut = putSelect.value;

    const availableRows = rows.filter(row =>
      Number.isFinite(Number(row.strike)) &&
      (row.ce || row.pe)
    );

    const options = availableRows.map(row => {
      const value = String(row.strike);
      return `<option value="${value}">${fmt(row.strike)}</option>`;
    }).join("");

    callSelect.innerHTML = options;
    putSelect.innerHTML = options;

    if (!availableRows.length) return;

    const available = availableRows.map(row => Number(row.strike));
    const nearestATM = available.reduce((best, strike) =>
      Math.abs(strike - Number(atm)) < Math.abs(best - Number(atm))
        ? strike : best, available[0]);

    if (isBullCallSpread) {
      const lowerStrikes = available.filter(strike => strike < nearestATM);
      const higherStrikes = available.filter(strike => strike > nearestATM);

      const defaultBuy = lowerStrikes.length
        ? lowerStrikes[lowerStrikes.length - 1]
        : available[0];
      const defaultSell = higherStrikes.length
        ? higherStrikes[0]
        : available[available.length - 1];

      const oldBuy = Number(previousCall);
      const oldSell = Number(previousPut);
      const keepPrevious = available.includes(oldBuy) &&
        available.includes(oldSell) && oldBuy < oldSell;

      callSelect.value = String(keepPrevious ? oldBuy : defaultBuy);
      putSelect.value = String(keepPrevious ? oldSell : defaultSell);
    } else {
      callSelect.value = available.includes(Number(previousCall))
        ? previousCall : String(nearestATM);
      putSelect.value = available.includes(Number(previousPut))
        ? previousPut : String(nearestATM);
    }
  }

  function updateSelectedPremium() {
    if (!currentData || !callSelect || !putSelect) return;

    const callStrike = Number(callSelect.value);
    const putStrike = Number(putSelect.value);
    const callRow = findStrike(callStrike);
    const putRow = findStrike(putStrike);
    const callPremium = validPremium(callRow && callRow.ce);
    // Bull Call Spread sells a second CALL, not a PUT.
    const putPremium = validPremium(
      putRow && (isBullCallSpread ? putRow.ce : putRow.pe)
    );

    if (isBullCallSpread && callStrike >= putStrike) {
      setText("selected-combined-premium", "Invalid strike order");
      setText("selected-debit", "Choose a lower buy-call strike and a higher sell-call strike");
      setText("payoff-debit", "—");
      setText("payoff-max-loss", "—");
      setText("payoff-lower-be", "—");
      setText("payoff-upper-be", "—");
      if (payoffChart) {
        payoffChart.destroy();
        payoffChart = null;
      }
      return;
    }

    if (callPremium === null || putPremium === null) {
      setText("selected-combined-premium", "Unavailable");
      setText("selected-debit", "Unavailable");
      setText("payoff-debit", "Unavailable");
      setText("payoff-max-loss", "Unavailable");
      setText("payoff-lower-be", "Unavailable");
      setText("payoff-upper-be", "Unavailable");

      if (payoffChart) {
        payoffChart.destroy();
        payoffChart = null;
      }
      return;
    }

    const debitPerUnit = isBullCallSpread
      ? callPremium - putPremium
      : callPremium + putPremium;

    if (isBullCallSpread && debitPerUnit <= 0) {
      setText("selected-combined-premium", "Invalid debit");
      setText("selected-debit", "Check saved call premiums");
      setText("payoff-debit", "—");
      setText("payoff-max-loss", "—");
      setText("payoff-lower-be", "—");
      setText("payoff-upper-be", "—");
      if (payoffChart) {
        payoffChart.destroy();
        payoffChart = null;
      }
      return;
    }

    const spreadWidth = putStrike - callStrike;
    const maxProfit = isBullCallSpread
      ? spreadWidth - debitPerUnit
      : null;

    setText("selected-combined-premium", fmt(debitPerUnit));
    setText("selected-debit", fmt(debitPerUnit));
    setText("payoff-debit", fmt(debitPerUnit));
    setText("payoff-max-loss", fmt(debitPerUnit));

    const lowerBE = isBullCallSpread
      ? callStrike + debitPerUnit
      : putStrike - debitPerUnit;
    const upperBE = isBullCallSpread
      ? null
      : callStrike + debitPerUnit;

    setText("payoff-lower-be", fmt(lowerBE));
    setText("payoff-upper-be", isBullCallSpread
      ? "N/A — limited-profit spread"
      : fmt(upperBE));

    if (isBullCallSpread) {
      setText("selected-debit", fmt(debitPerUnit) +
        " debit; max profit " + fmt(maxProfit) + " per unit");
      setText("payoff-max-profit", fmt(maxProfit));

      if (maxProfitSummary) maxProfitSummary.textContent = fmt(maxProfit);
      if (maxLossSummary) maxLossSummary.textContent = fmt(debitPerUnit);
      if (breakevenSummary) breakevenSummary.textContent = fmt(lowerBE);
      if (expirySummary) expirySummary.textContent =
        currentData.expiry || "Unavailable";

      const summarySubs = document.querySelectorAll(".stats .stat-sub");
      if (summarySubs[0]) summarySubs[0].textContent =
        "Maximum theoretical profit per unit";
      if (summarySubs[1]) summarySubs[1].textContent =
        "Maximum theoretical loss per unit";
      if (summarySubs[2]) summarySubs[2].textContent =
        "Buy-call strike + net debit";
    }

    const debugEl = document.getElementById("selection-debug");
    if (debugEl) {
      debugEl.textContent = isBullCallSpread
        ? "Selection updated — Buy call " + fmt(callStrike) +
          " (premium " + fmt(callPremium) + "), Sell call " +
          fmt(putStrike) + " (premium " + fmt(putPremium) +
          "), net debit per unit " + fmt(debitPerUnit) + "."
        : "Selection updated — Call: " + fmt(callStrike) +
          " (premium " + fmt(callPremium) + "), Put: " + fmt(putStrike) +
          " (premium " + fmt(putPremium) + "), Combined debit per unit: " +
          fmt(debitPerUnit) + ".";
    }

    statusEl.dataset.selectedPremium = String(debitPerUnit);
    statusEl.dataset.positionType = isBullCallSpread
      ? "bull-call-spread"
      : (callStrike === putStrike ? "straddle" : "strangle");

    updatePayoffChart({
      callStrike,
      putStrike,
      callPremium,
      putPremium,
      debitPerUnit
    });

    updateSelectionMarkers({
      callStrike,
      putStrike,
      callPremium,
      putPremium
    });
  }

  function updateSelectionMarkers(selection) {
    if (!currentData) return;

    const { callStrike, putStrike } = selection;
    const rows = currentData.rows || [];
    const strikes = rows.map(row => Number(row.strike));

    const selectedCallRow = findStrike(callStrike);
    const selectedPutRow = findStrike(putStrike);

    const callIV = selectedCallRow && selectedCallRow.ce
      ? Number(selectedCallRow.ce.iv) : NaN;
    const putIV = selectedPutRow && selectedPutRow.pe
      ? Number(selectedPutRow.pe.iv) : NaN;

    const validIV = value =>
      Number.isFinite(value) && value > 0 ? value : null;

    function setMarker(chart, label, values, color) {
      if (!chart) return;

      let dataset = chart.data.datasets.find(
        item => item.label === label
      );

      if (!dataset) {
        dataset = {
          label,
          data: [],
          borderColor: color,
          backgroundColor: color,
          pointBackgroundColor: color,
          pointBorderColor: color,
          pointRadius: 6,
          pointHoverRadius: 8,
          showLine: false,
          order: 0
        };
        chart.data.datasets.push(dataset);
      }

      dataset.data = values;
      dataset.pointRadius = 6;
      dataset.pointHoverRadius = 8;
      dataset.showLine = false;
    }

    const callPremiumPoints = rows.map(row =>
      Number(row.strike) === callStrike &&
      row.ce && row.ce.ltp != null
        ? Number(row.ce.ltp) : null
    );

    const putPremiumPoints = rows.map(row =>
      Number(row.strike) === putStrike &&
      row.pe && row.pe.ltp != null
        ? Number(row.pe.ltp) : null
    );

    const combinedPoints = rows.map(row => {
      if (Number(row.strike) !== callStrike &&
          Number(row.strike) !== putStrike) return null;

      const ce = row.ce && row.ce.ltp != null
        ? Number(row.ce.ltp) : null;
      const pe = row.pe && row.pe.ltp != null
        ? Number(row.pe.ltp) : null;

      return ce === null || pe === null ? null : ce + pe;
    });

    const callIVPoints = rows.map(row =>
      Number(row.strike) === callStrike
        ? validIV(callIV) : null
    );

    const putIVPoints = rows.map(row =>
      Number(row.strike) === putStrike
        ? validIV(putIV) : null
    );

    setMarker(premiumChart, "Selected call", callPremiumPoints, "#ffffff");
    setMarker(premiumChart, "Selected put", putPremiumPoints, "#ffcf70");

    setMarker(
      combinedChart,
      "Selected strike(s)",
      combinedPoints,
      "#ffffff"
    );

    setMarker(ivChart, "Selected call IV", callIVPoints, "#ffffff");
    setMarker(ivChart, "Selected put IV", putIVPoints, "#ffcf70");

    [premiumChart, combinedChart, ivChart].forEach(chart => {
      if (chart) chart.update("none");
    });
  }

  function updatePayoffChart(legs) {
    const canvas = document.getElementById("payoff-chart");
    if (!canvas || !window.Chart || !currentData ||
        !supportsPayoff) return;

    const spot = Number(currentData.spot);
    if (!Number.isFinite(spot) || spot <= 0) return;

    const { callStrike, putStrike, callPremium, putPremium, debitPerUnit } = legs;

    // Display a range around spot and both selected strikes.
    const referenceValues = [spot, callStrike, putStrike];
    const minReference = Math.min(...referenceValues);
    const maxReference = Math.max(...referenceValues);
    const padding = Math.max(spot * 0.08, (maxReference - minReference) * 0.5, 1);
    const lower = Math.max(0, minReference - padding);
    const upper = maxReference + padding;
    const points = 81;

    const labels = [];
    const pnl = [];

    for (let i = 0; i < points; i++) {
      const expirySpot = lower + (upper - lower) * i / (points - 1);
      const callIntrinsic = Math.max(expirySpot - callStrike, 0);
      const otherIntrinsic = isBullCallSpread
        ? Math.max(expirySpot - putStrike, 0)
        : Math.max(putStrike - expirySpot, 0);

      const profit = isBullCallSpread
        ? callIntrinsic - otherIntrinsic - debitPerUnit
        : callIntrinsic + otherIntrinsic - debitPerUnit;

      labels.push(fmt(expirySpot, 2));
      pnl.push(Number(profit.toFixed(4)));
    }

    // Add explicit breakeven and zero-profit reference lines.
    const zeroLine = labels.map(() => 0);

    if (payoffChart) payoffChart.destroy();

    payoffChart = new Chart(canvas, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Expiry P&L per unit",
            data: pnl,
            borderColor: "#36cfc9",
            backgroundColor: "rgba(54,207,201,0.10)",
            fill: true,
            borderWidth: 2,
            pointRadius: 0,
            pointHoverRadius: 4,
            tension: 0.05
          },
          {
            label: "Break-even line (zero P&L)",
            data: zeroLine,
            borderColor: "#f6ad55",
            borderDash: [6, 5],
            borderWidth: 1,
            pointRadius: 0
          }
        ]
      },
      options: {
        ...chartOptions("Expiry P&L per underlying unit", false),
        interaction: { mode: "index", intersect: false },
        plugins: {
          ...chartOptions("Expiry P&L per underlying unit", false).plugins,
          tooltip: {
            callbacks: {
              title(items) {
                return "Underlying at expiry: " +
                  (items[0] ? items[0].label : "");
              },
              label(context) {
                return context.dataset.label + ": " +
                  fmt(context.parsed.y);
              },
              afterBody() {
                return [
                  (isBullCallSpread ? "Buy call strike: " : "Call strike: ") +
                    fmt(callStrike),
                  (isBullCallSpread ? "Sell call strike: " : "Put strike: ") +
                    fmt(putStrike),
                  "Net debit per unit: " + fmt(debitPerUnit)
                ];
              }
            }
          }
        }
      }
    });
  }

  function renderData(data) {
    currentData = data;
    const rows = data.rows || [];
    const labels = rows.map(row => fmt(row.strike));

    const cePremium = rows.map(row =>
      row.ce && row.ce.ltp !== null ? Number(row.ce.ltp) : null);
    const pePremium = rows.map(row =>
      row.pe && row.pe.ltp !== null ? Number(row.pe.ltp) : null);

    const combinedPremium = rows.map(row => {
      const ce = validPremium(row.ce);
      const pe = validPremium(row.pe);
      return ce === null || pe === null ? null : ce + pe;
    });

    const ceIV = rows.map(row =>
      row.ce && Number(row.ce.iv) > 0 ? Number(row.ce.iv) : null);
    const peIV = rows.map(row =>
      row.pe && Number(row.pe.iv) > 0 ? Number(row.pe.iv) : null);

    premiumChart = drawChart(
      "premium-chart", premiumChart, labels,
      [
        { label: "CE Premium", data: cePremium, borderColor: "#36cfc9" },
        { label: "PE Premium", data: pePremium, borderColor: "#f6ad55" }
      ],
      "Premium", false
    );

    combinedChart = drawChart(
      "combined-chart", combinedChart, labels,
      [{
        label: "CE + PE Premium at each strike",
        data: combinedPremium,
        borderColor: "#b794f4"
      }],
      "Combined premium", false
    );

    ivChart = drawChart(
      "iv-chart", ivChart, labels,
      [
        { label: "CE IV", data: ceIV, borderColor: "#36cfc9" },
        { label: "PE IV", data: peIV, borderColor: "#b794f4" }
      ],
      "Implied volatility (%)", true
    );

    setText("analysis-spot", fmt(data.spot));
    setText("analysis-atm", fmt(data.atm));
    setText("analysis-expiry", data.expiry || "Unavailable");
    setText("analysis-timestamp", savedTime(data.snapshot_timestamp));

    populateStrikeSelectors(rows, data.atm);
    updateSelectedPremium();

    const age = Number(data.snapshot_age_minutes);
    let message = `${data.symbol}: ${rows.length} strikes loaded from saved FYERS data.`;
    let stale = false;

    if (Number.isFinite(age) && age > 60) {
      message += ` Warning: snapshot is ${fmt(age / 60, 1)} hours old.`;
      stale = true;
    }

    if (data.snapshot_note) message += " " + data.snapshot_note;

    statusEl.textContent = message;
    statusEl.className = stale ? "notice notice-warning" : "notice";
  }

  async function loadAnalysis() {
    const symbol = symbolSelect.value;
    statusEl.textContent = "Loading saved snapshot for " + symbol + "...";
    statusEl.className = "notice";

    try {
      const response = await fetch(
        "/api/strategy-builder/data/?symbol=" + encodeURIComponent(symbol),
        {
          method: "GET",
          headers: { "Accept": "application/json" },
          cache: "no-store"
        }
      );

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || data.error || "Data unavailable.");
      }
      renderData(data);
    } catch (error) {
      statusEl.textContent = "Unable to load analysis: " + error.message;
      statusEl.className = "notice notice-warning";

      ["analysis-spot", "analysis-atm", "analysis-expiry",
       "analysis-timestamp", "selected-combined-premium", "selected-debit",
       "payoff-debit", "payoff-max-loss", "payoff-lower-be",
       "payoff-upper-be"].forEach(id => setText(id, "—"));
    }
  }

  symbolSelect.addEventListener("change", function () {
    const symbol = symbolSelect.value;
    if (!validSymbols.includes(symbol)) return;

    const url = new URL(window.location.href);
    url.searchParams.set("symbol", symbol);
    window.location.assign(url.pathname + url.search);
  });

  document.querySelectorAll(".strategy-card").forEach(link => {
    const url = new URL(link.href, window.location.origin);
    url.searchParams.set("symbol", symbolSelect.value);
    link.href = url.pathname + url.search;
  });

  if (callSelect) callSelect.addEventListener("change", updateSelectedPremium);
  if (putSelect) putSelect.addEventListener("change", updateSelectedPremium);

  const reloadButton = document.getElementById("reload-analysis");
  if (reloadButton) reloadButton.addEventListener("click", loadAnalysis);

  loadAnalysis();
})();
