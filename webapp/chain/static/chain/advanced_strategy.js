/* Advanced Option Strategy Suite — 19+ tools, Interactive Charts, Live Paper Portfolio (SQLite), & NSE FII/DII + Delivery % */
(function () {
    "use strict";

    const LS_GROUPS = "isoquant_adv_pos_groups_v1";
    const LS_BASKET = "isoquant_adv_paper_basket_v1";
    const LS_WATCH = "isoquant_adv_watchlist_v1";
    const LS_FIIDII = "isoquant_adv_fiidii_v1";

    const STATE = {
        symbol: "BANKNIFTY",
        expiry: "",
        chain: null,
        legs: [],
        payoff: null,
        stocksData: null,
        msLegs: [],
        ppSegment: "ALL",
        ppLastData: null,
        ppSortKey: "pnl_inr",
        ppSortDir: -1,
        ppCollapsed: new Set(),
        ppChainBySym: {},
        loadedTabs: new Set(),
    };

    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (m) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
    }[m]));

    function toast(msg) {
        const el = $("status-toast");
        el.textContent = msg;
        el.style.display = "block";
        clearTimeout(toast._t);
        toast._t = setTimeout(() => { el.style.display = "none"; }, 3400);
    }

    function fmtINR(v) {
        if (v === "Unlimited") return "Unlimited";
        if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
        const n = Number(v);
        const sign = n > 0 ? "+" : (n < 0 ? "-" : "");
        return `${sign}₹${Math.abs(n).toLocaleString("en-IN", { maximumFractionDigits: 2 })}`;
    }

    function fmtSignedPct(v) {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
        const n = Number(v);
        const cls = n > 0 ? "pos" : (n < 0 ? "neg" : "muted");
        return `<span class="${cls}">${n > 0 ? "+" : ""}${n.toFixed(2)}%</span>`;
    }

    function fmtOiChg(chg, pct) {
        const c = Number(chg || 0);
        const p = Number(pct || 0);
        const cls = c > 0 ? "pos" : (c < 0 ? "neg" : "muted");
        const s = c > 0 ? "+" : "";
        const ps = p > 0 ? "+" : "";
        return `<span class="${cls}">${s}${c.toLocaleString("en-IN")} (${ps}${p.toFixed(2)}%)</span>`;
    }

    function fmtNum(v) {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
        const n = Number(v);
        if (Math.abs(n) >= 100000) return `${(n / 100000).toFixed(2)}L`;
        return n.toLocaleString("en-IN", { maximumFractionDigits: 2 });
    }

    function readLS(key, fallback) {
        try {
            const raw = localStorage.getItem(key);
            return raw ? JSON.parse(raw) : fallback;
        } catch { return fallback; }
    }
    function writeLS(key, val) {
        try { localStorage.setItem(key, JSON.stringify(val)); } catch {}
    }
    function getCSRF() {
        const el = document.querySelector("#adv-csrf input[name=csrfmiddlewaretoken]");
        return el ? el.value : "";
    }

    async function safeFetchJson(url, opts) {
        try {
            const resp = await fetch(url, opts);
            const text = await resp.text();
            let data = null;
            try { data = JSON.parse(text); } catch {}
            if (!resp.ok || !data) {
                const msg = (data && (data.error || data.message)) || `HTTP ${resp.status} on ${url.split("?")[0]}`;
                toast(`API Error: ${msg}`);
                return null;
            }
            return data;
        } catch (err) {
            toast(`Network Error: ${err.message}`);
            return null;
        }
    }

    // ---------------------------------------------------------------------
    // Interactive Canvas Chart Helpers (HiDPI + Mouse Hover Crosshair/Tooltip)
    // ---------------------------------------------------------------------

    function getOrCreateTooltip(canvas) {
        const parent = canvas.parentElement;
        let tip = parent.querySelector(".chart-tip");
        if (!tip) {
            tip = document.createElement("div");
            tip.className = "chart-tip";
            parent.appendChild(tip);
        }
        return tip;
    }

    function bindCanvasHover(canvas, redrawFn, hitFn) {
        const tip = getOrCreateTooltip(canvas);
        canvas.onmousemove = (ev) => {
            const rect = canvas.getBoundingClientRect();
            const mx = ev.clientX - rect.left;
            const my = ev.clientY - rect.top;
            const hit = hitFn(mx, my, rect.width, rect.height);
            redrawFn(hit ? hit.hoverX : null);
            if (!hit) {
                tip.style.display = "none";
                return;
            }
            tip.innerHTML = hit.html;
            tip.style.display = "block";
            const tx = Math.min(rect.width - tip.offsetWidth - 8, Math.max(8, mx + 14));
            const ty = Math.min(rect.height - tip.offsetHeight - 8, Math.max(8, my - 12));
            tip.style.left = `${tx}px`;
            tip.style.top = `${ty}px`;
        };
        canvas.onmouseleave = () => {
            tip.style.display = "none";
            redrawFn(null);
        };
    }

    function getCanvasPalette() {
        if (window.ISOQUANT_THEME && typeof window.ISOQUANT_THEME.getChartPalette === "function") {
            return window.ISOQUANT_THEME.getChartPalette();
        }
        return {
            bg: "#0b111b",
            grid: "#1e293b",
            axisText: "#94a3b8",
            zeroLine: "#475569",
            crosshair: "rgba(226,232,240,0.45)",
            profit: "#22c55e",
            profitFill: "rgba(34,197,94,0.18)",
            loss: "#ef4444",
            lossFill: "rgba(239,68,68,0.18)",
            t0Curve: "#38bdf8",
            spotLine: "#f59e0b",
            series: ["#38bdf8", "#22c55e", "#f59e0b", "#f43f5e", "#a855f7", "#14b8a6"],
        };
    }

    function prepCanvas(canvas) {
        const pal = getCanvasPalette();
        const rect = canvas.parentElement.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const w = Math.max(320, Math.floor(rect.width));
        const h = Math.max(220, Math.floor(rect.height));
        canvas.width = w * dpr;
        canvas.height = h * dpr;
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = pal.bg;
        ctx.fillRect(0, 0, w, h);
        return { ctx, w, h, pal };
    }

    function drawEmptyCanvas(canvas, msg) {
        canvas.onmousemove = null;
        canvas.onmouseleave = null;
        canvas._iqRedraw = () => drawEmptyCanvas(canvas, msg);
        const tip = canvas.parentElement.querySelector(".chart-tip");
        if (tip) tip.style.display = "none";
        const { ctx, w, h, pal } = prepCanvas(canvas);
        ctx.fillStyle = pal.axisText;
        ctx.font = "13px Arial";
        ctx.textAlign = "center";
        ctx.fillText(msg, w / 2, h / 2);
    }

    function drawPayoffChart(canvas, payoff) {
        if (!payoff || payoff.empty || !payoff.grid || !payoff.grid.length) {
            drawEmptyCanvas(canvas, "Add legs or click a preset to plot Payoff Curve");
            return;
        }
        const grid = payoff.grid;
        const xs = grid.map((g) => g.spot);
        const allY = grid.flatMap((g) => [g.expiry_pnl, g.t0_pnl]).concat([0]);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        let minY = Math.min(...allY), maxY = Math.max(...allY);
        if (Math.abs(maxY - minY) < 1) { maxY += 100; minY -= 100; }
        const yPad = (maxY - minY) * 0.1;
        minY -= yPad; maxY += yPad;
        const pad = { l: 68, r: 22, t: 22, b: 36 };

        function render(hoverX) {
            const { ctx, w, h, pal } = prepCanvas(canvas);
            const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
            const sx = (x) => pad.l + ((x - minX) / (maxX - minX || 1)) * pw;
            const sy = (y) => pad.t + ((maxY - y) / (maxY - minY || 1)) * ph;
            const yZero = sy(0);

            ctx.strokeStyle = pal.grid;
            ctx.lineWidth = 1;
            for (let i = 0; i <= 4; i++) {
                const gy = pad.t + (ph * i) / 4;
                ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
                const val = maxY - ((maxY - minY) * i) / 4;
                ctx.fillStyle = pal.axisText; ctx.font = "10.5px Arial"; ctx.textAlign = "right";
                ctx.fillText(`₹${Math.round(val).toLocaleString("en-IN")}`, pad.l - 6, gy + 3);
            }

            ctx.strokeStyle = pal.zeroLine; ctx.lineWidth = 1.2;
            ctx.beginPath(); ctx.moveTo(pad.l, yZero); ctx.lineTo(w - pad.r, yZero); ctx.stroke();

            for (let i = 0; i < grid.length - 1; i++) {
                const x1 = sx(grid[i].spot), y1 = sy(grid[i].expiry_pnl);
                const x2 = sx(grid[i + 1].spot), y2 = sy(grid[i + 1].expiry_pnl);
                const avg = (grid[i].expiry_pnl + grid[i + 1].expiry_pnl) / 2;
                ctx.fillStyle = avg >= 0 ? pal.profitFill : pal.lossFill;
                ctx.beginPath();
                ctx.moveTo(x1, yZero); ctx.lineTo(x1, y1); ctx.lineTo(x2, y2); ctx.lineTo(x2, yZero);
                ctx.closePath(); ctx.fill();
            }

            ctx.lineWidth = 2.3;
            for (let i = 0; i < grid.length - 1; i++) {
                const avg = (grid[i].expiry_pnl + grid[i + 1].expiry_pnl) / 2;
                ctx.strokeStyle = avg >= 0 ? pal.profit : pal.loss;
                ctx.beginPath();
                ctx.moveTo(sx(grid[i].spot), sy(grid[i].expiry_pnl));
                ctx.lineTo(sx(grid[i + 1].spot), sy(grid[i + 1].expiry_pnl));
                ctx.stroke();
            }

            ctx.strokeStyle = pal.t0Curve; ctx.lineWidth = 1.9; ctx.setLineDash([5, 4]);
            ctx.beginPath();
            grid.forEach((g, idx) => {
                const px = sx(g.spot), py = sy(g.t0_pnl);
                if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            });
            ctx.stroke(); ctx.setLineDash([]);

            const spotX = sx(payoff.sim_spot || payoff.spot);
            ctx.strokeStyle = pal.spotLine; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
            ctx.beginPath(); ctx.moveTo(spotX, pad.t); ctx.lineTo(spotX, h - pad.b); ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = pal.spotLine; ctx.font = "bold 11px Arial"; ctx.textAlign = "center";
            ctx.fillText(`Spot ${payoff.sim_spot || payoff.spot}`, spotX, pad.t - 6);

            (payoff.metrics.breakevens || []).forEach((be) => {
                const bx = sx(be);
                ctx.fillStyle = pal.axisText;
                ctx.beginPath(); ctx.arc(bx, yZero, 4, 0, Math.PI * 2); ctx.fill();
                ctx.font = "10px Arial"; ctx.fillText(`BE ${be}`, bx, yZero - 8);
            });

            ctx.fillStyle = pal.axisText; ctx.font = "10.5px Arial"; ctx.textAlign = "center";
            for (let i = 0; i <= 5; i++) {
                const xv = minX + ((maxX - minX) * i) / 5;
                ctx.fillText(Math.round(xv).toString(), sx(xv), h - 12);
            }

            if (hoverX !== null && hoverX >= pad.l && hoverX <= w - pad.r) {
                ctx.strokeStyle = pal.crosshair;
                ctx.lineWidth = 1;
                ctx.beginPath(); ctx.moveTo(hoverX, pad.t); ctx.lineTo(hoverX, h - pad.b); ctx.stroke();
            }
        }

        canvas._iqRedraw = () => render(null);
        render(null);
        bindCanvasHover(canvas, render, (mx, _my, w) => {
            const pw = w - pad.l - pad.r;
            if (mx < pad.l || mx > w - pad.r) return null;
            const idx = Math.max(0, Math.min(grid.length - 1, Math.round(((mx - pad.l) / pw) * (grid.length - 1))));
            const pt = grid[idx];
            const hx = pad.l + (idx / Math.max(1, grid.length - 1)) * pw;
            return {
                hoverX: hx,
                html: `<strong>Spot ₹${pt.spot}</strong><br>Expiry P&L: <span class="${pt.expiry_pnl >= 0 ? "pos" : "neg"}">${fmtINR(pt.expiry_pnl)}</span><br>T+0 / Sim: <span class="${pt.t0_pnl >= 0 ? "pos" : "neg"}">${fmtINR(pt.t0_pnl)}</span>`,
            };
        });
    }

    function drawGroupedBars(canvas, labels, seriesA, seriesB, colorA, colorB, markerIdx, nameA = "Call", nameB = "Put", pctA = null, pctB = null) {
        if (!labels.length) { drawEmptyCanvas(canvas, "No bar data available"); return; }
        const vals = seriesA.concat(seriesB).concat([0]);
        let minY = Math.min(...vals), maxY = Math.max(...vals);
        if (maxY === minY) maxY += 10;
        const pad = { l: 60, r: 16, t: 18, b: 44 };

        function render(hoverIdx) {
            const { ctx, w, h, pal } = prepCanvas(canvas);
            const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
            const sy = (v) => pad.t + ((maxY - v) / (maxY - minY)) * ph;
            const y0 = sy(0);

            ctx.strokeStyle = pal.zeroLine; ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(w - pad.r, y0); ctx.stroke();
            const grpW = pw / labels.length;
            const bw = Math.max(2, grpW * 0.36);

            labels.forEach((lbl, i) => {
                const gx = pad.l + i * grpW;
                if (i === markerIdx) {
                    ctx.fillStyle = "rgba(59,130,246,0.16)";
                    ctx.fillRect(gx, pad.t, grpW, ph);
                }
                if (hoverIdx === i) {
                    ctx.fillStyle = pal.grid;
                    ctx.fillRect(gx, pad.t, grpW, ph);
                }
                const yA = sy(seriesA[i]);
                ctx.fillStyle = colorA;
                ctx.fillRect(gx + grpW * 0.1, Math.min(yA, y0), bw, Math.abs(yA - y0));

                const yB = sy(seriesB[i]);
                ctx.fillStyle = colorB;
                ctx.fillRect(gx + grpW * 0.1 + bw + 1, Math.min(yB, y0), bw, Math.abs(yB - y0));

                if (i % Math.max(1, Math.ceil(labels.length / 10)) === 0 || i === markerIdx) {
                    ctx.fillStyle = i === markerIdx ? pal.spotLine : pal.axisText;
                    ctx.font = "9.5px Arial"; ctx.textAlign = "center";
                    ctx.fillText(String(lbl), gx + grpW / 2, h - 12);
                }
            });

            ctx.fillStyle = pal.axisText; ctx.font = "10.5px Arial"; ctx.textAlign = "right";
            [maxY, (maxY + minY) / 2, minY].forEach((v) => {
                const txt = Math.abs(v) >= 1e5 ? `${(v / 1e5).toFixed(1)}L` : Math.round(v).toString();
                ctx.fillText(txt, pad.l - 5, sy(v) + 3);
            });
        }

        canvas._iqRedraw = () => render(null);
        render(null);
        bindCanvasHover(canvas, render, (mx, _my, w) => {
            const pw = w - pad.l - pad.r;
            if (mx < pad.l || mx > w - pad.r) return null;
            const i = Math.max(0, Math.min(labels.length - 1, Math.floor(((mx - pad.l) / pw) * labels.length)));
            const pa = pctA ? ` (${Number(pctA[i]) > 0 ? "+" : ""}${Number(pctA[i]).toFixed(2)}%)` : "";
            const pb = pctB ? ` (${Number(pctB[i]) > 0 ? "+" : ""}${Number(pctB[i]).toFixed(2)}%)` : "";
            return {
                hoverX: i,
                html: `<strong>${esc(labels[i])}</strong><br>`
                    + `<span class="swatch" style="background:${colorA};"></span>${esc(nameA)}: <strong>${Number(seriesA[i]).toLocaleString("en-IN")}${pa}</strong><br>`
                    + `<span class="swatch" style="background:${colorB};"></span>${esc(nameB)}: <strong>${Number(seriesB[i]).toLocaleString("en-IN")}${pb}</strong>`,
            };
        });
    }

    function drawMultiLineChart(canvas, seriesMap, valueKey, legendEl) {
        const names = Object.keys(seriesMap || {}).filter((k) => (seriesMap[k] || []).length > 0);
        if (!names.length) {
            drawEmptyCanvas(canvas, "No snapshot points for selected lookback");
            if (legendEl) legendEl.innerHTML = "";
            return [];
        }
        const allVals = names.flatMap((n) => seriesMap[n].map((p) => Number(p[valueKey] || 0)));
        let minY = Math.min(...allVals), maxY = Math.max(...allVals);
        if (maxY === minY) { maxY += 1; minY -= 1; }
        const refSeries = seriesMap[names[0]];
        const pad = { l: 66, r: 20, t: 18, b: 36 };

        function render(hoverIdx) {
            const { ctx, w, h, pal } = prepCanvas(canvas);
            const colors = pal.series;
            const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
            const sx = (i, len) => pad.l + (i / Math.max(1, len - 1)) * pw;
            const sy = (v) => pad.t + ((maxY - v) / (maxY - minY)) * ph;

            ctx.strokeStyle = pal.grid;
            for (let i = 0; i <= 4; i++) {
                const gy = pad.t + (ph * i) / 4;
                ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
                const val = maxY - ((maxY - minY) * i) / 4;
                const txt = Math.abs(val) >= 1e5 ? `${(val / 1e5).toFixed(1)}L` : val.toFixed(1);
                ctx.fillStyle = pal.axisText; ctx.font = "10.5px Arial"; ctx.textAlign = "right";
                ctx.fillText(txt, pad.l - 6, gy + 3);
            }

            ctx.fillStyle = pal.axisText; ctx.font = "9.5px Arial"; ctx.textAlign = "center";
            for (let i = 0; i <= 5; i++) {
                const idx = Math.min(refSeries.length - 1, Math.floor((refSeries.length - 1) * (i / 5)));
                ctx.fillText(refSeries[idx].time_ist || "", sx(idx, refSeries.length), h - 12);
            }

            names.forEach((name, sIdx) => {
                const pts = seriesMap[name];
                const col = colors[sIdx % colors.length];
                ctx.strokeStyle = col;
                ctx.lineWidth = 2.2;
                ctx.beginPath();
                pts.forEach((p, idx) => {
                    const x = sx(idx, pts.length), y = sy(Number(p[valueKey] || 0));
                    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                });
                ctx.stroke();

                if (hoverIdx !== null && hoverIdx < pts.length) {
                    const hx = sx(hoverIdx, pts.length);
                    const hy = sy(Number(pts[hoverIdx][valueKey] || 0));
                    ctx.fillStyle = col;
                    ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill();
                }
            });

            if (hoverIdx !== null && hoverIdx < refSeries.length) {
                const hx = sx(hoverIdx, refSeries.length);
                ctx.strokeStyle = pal.crosshair;
                ctx.lineWidth = 1;
                ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, h - pad.b); ctx.stroke();
            }
        }

        canvas._iqRedraw = () => render(null);
        render(null);
        const colorsNow = getCanvasPalette().series;
        const legMeta = names.map((name, sIdx) => {
            const pts = seriesMap[name];
            const col = colorsNow[sIdx % colorsNow.length];
            const vals = pts.map((p) => Number(p[valueKey] || 0));
            const first = vals[0], last = vals[vals.length - 1];
            const chg = last - first;
            const chgPct = first !== 0 ? (chg / Math.abs(first)) * 100.0 : 0.0;
            return { name, color: col, first, last, chg, chgPct, low: Math.min(...vals), high: Math.max(...vals), count: pts.length };
        });

        if (legendEl) {
            legendEl.innerHTML = legMeta.map((m) => `<span><i class="leg-dot" style="background:${m.color};"></i><strong>${esc(m.name)}</strong>: ${fmtNum(m.last)}</span>`).join("");
        }

        bindCanvasHover(canvas, render, (mx, _my, w) => {
            const pw = w - pad.l - pad.r;
            if (mx < pad.l || mx > w - pad.r) return null;
            const idx = Math.max(0, Math.min(refSeries.length - 1, Math.round(((mx - pad.l) / pw) * (refSeries.length - 1))));
            const tLbl = refSeries[idx].time_ist || `#${idx}`;
            const curCols = getCanvasPalette().series;
            const rowsHtml = names.map((name, sIdx) => {
                const pts = seriesMap[name];
                const pt = pts[Math.min(idx, pts.length - 1)];
                const col = curCols[sIdx % curCols.length];
                return `<span class="swatch" style="background:${col};"></span>${esc(name)}: <strong>${fmtNum(pt[valueKey])}</strong>`;
            }).join("<br>");
            return { hoverX: idx, html: `<strong>${esc(tLbl)}</strong><br>${rowsHtml}` };
        });

        return legMeta;
    }

    // Automatically redraw all active 2D canvases cleanly whenever the user switches Dark / Yellow / Light theme!
    window.addEventListener("isoquant:themechange", () => {
        document.querySelectorAll("canvas").forEach((cv) => {
            if (typeof cv._iqRedraw === "function") {
                try { cv._iqRedraw(); } catch { /* ignore */ }
            }
        });
    });

    // ---------------------------------------------------------------------
    // Core Chain Load & Global Header
    // ---------------------------------------------------------------------

    async function loadGlobalChain(keepExpiry) {
        const sym = $("global-symbol").value;
        STATE.symbol = sym;
        $("easy-sym-lbl").textContent = sym;
        const expParam = keepExpiry && $("global-expiry").value ? `&expiry=${encodeURIComponent($("global-expiry").value)}` : "";
        const resp = await fetch(`/advanced-strategy/api/chain/?symbol=${encodeURIComponent(sym)}${expParam}`);
        const data = await resp.json();
        if (data.status !== "ok") {
            toast(data.message || data.error || "Failed to load option chain.");
            return;
        }
        STATE.chain = data;
        STATE.expiry = data.expiry;
        STATE.ppChainBySym[sym] = data;

        const expSel = $("global-expiry");
        expSel.innerHTML = (data.expiries || []).map((e) => `<option value="${esc(e)}" ${e === data.expiry ? "selected" : ""}>${esc(e)}</option>`).join("");

        const strikeOpts = (data.rows || []).map((r) => `<option value="${r.strike}" ${r.is_atm ? "selected" : ""}>${r.strike}${r.is_atm ? " (ATM)" : ""}</option>`).join("");
        $("new-leg-strike").innerHTML = strikeOpts;
        $("ms-add-strike").innerHTML = strikeOpts;
        if ($("pp-sym").value === sym) $("pp-strike").innerHTML = strikeOpts;

        $("m-spot").textContent = `₹${data.spot}`;
        $("m-atm").textContent = `${data.atm_strike} / Lot ${data.lot_size}`;
        $("m-iv").textContent = `${data.atm_iv_pct}% / ${data.dte_days}d`;
        $("m-sd").textContent = `${data.range_1sd[0]} – ${data.range_1sd[1]}`;
        $("m-pcr").textContent = `${data.max_pain ?? "—"} / PCR ${data.pcr_oi ?? "—"}`;
        $("m-ts").textContent = data.observed_at_ist;

        $("sl-dte").max = Math.max(1, Math.ceil(data.dte_days));
        $("sl-dte").value = data.dte_days;
        $("lbl-dte").textContent = `${Number(data.dte_days).toFixed(1)}d`;

        if (!STATE.legs.length || STATE.legs[0]._symbol !== sym) {
            applyPreset("iron_condor");
        } else {
            await evaluateBuilder();
        }
        renderOptionChain();
        STATE.loadedTabs.clear();
        loadActiveTabData();
    }

    // ---------------------------------------------------------------------
    // Builder, Presets, What-If Analyzer, Groups, Basket
    // ---------------------------------------------------------------------

    function findChainCell(strike, optType) {
        if (!STATE.chain) return null;
        const row = STATE.chain.rows.find((r) => Math.abs(r.strike - Number(strike)) < 1e-6);
        return row ? row[optType] : null;
    }

    function strikeByOffset(offset) {
        const rows = (STATE.chain && STATE.chain.rows) || [];
        if (!rows.length) return 0;
        const atmIdx = rows.findIndex((r) => r.is_atm);
        const idx = Math.max(0, Math.min(rows.length - 1, (atmIdx >= 0 ? atmIdx : Math.floor(rows.length / 2)) + offset));
        return rows[idx].strike;
    }

    function makeLegFromChain(offsetOrStrike, optType, side, lots = 1, isExact = false) {
        const k = isExact ? Number(offsetOrStrike) : strikeByOffset(offsetOrStrike);
        if (optType === "FUT") {
            return {
                _symbol: STATE.symbol, side, option_type: "FUT", strike: STATE.chain.spot,
                lots, price: STATE.chain.spot, iv: STATE.chain.atm_iv_pct, expiry: STATE.expiry,
                option_symbol: `${STATE.symbol} FUT`,
            };
        }
        const cell = findChainCell(k, optType);
        return {
            _symbol: STATE.symbol, side, option_type: optType, strike: k, lots,
            price: cell ? Number(cell.ltp) : 0,
            iv: cell ? Number(cell.iv_pct || STATE.chain.atm_iv_pct) : STATE.chain.atm_iv_pct,
            expiry: STATE.expiry,
            option_symbol: cell ? cell.option_symbol : `${STATE.symbol} ${k} ${optType}`,
        };
    }

    function applyPreset(name) {
        if (!STATE.chain) return;
        const presets = {
            iron_condor: [makeLegFromChain(2, "CE", "SELL"), makeLegFromChain(4, "CE", "BUY"), makeLegFromChain(-2, "PE", "SELL"), makeLegFromChain(-4, "PE", "BUY")],
            iron_fly: [makeLegFromChain(0, "CE", "SELL"), makeLegFromChain(0, "PE", "SELL"), makeLegFromChain(3, "CE", "BUY"), makeLegFromChain(-3, "PE", "BUY")],
            broken_wing_fly: [makeLegFromChain(0, "CE", "SELL"), makeLegFromChain(0, "PE", "SELL"), makeLegFromChain(4, "CE", "BUY"), makeLegFromChain(-2, "PE", "BUY")],
            call_butterfly: [makeLegFromChain(-2, "CE", "BUY", 1), makeLegFromChain(0, "CE", "SELL", 2), makeLegFromChain(2, "CE", "BUY", 1)],
            put_butterfly: [makeLegFromChain(2, "PE", "BUY", 1), makeLegFromChain(0, "PE", "SELL", 2), makeLegFromChain(-2, "PE", "BUY", 1)],
            jade_lizard: [makeLegFromChain(-2, "PE", "SELL"), makeLegFromChain(2, "CE", "SELL"), makeLegFromChain(4, "CE", "BUY")],
            rev_jade_lizard: [makeLegFromChain(2, "CE", "SELL"), makeLegFromChain(-2, "PE", "SELL"), makeLegFromChain(-4, "PE", "BUY")],
            call_ratio: [makeLegFromChain(0, "CE", "BUY", 1), makeLegFromChain(2, "CE", "SELL", 2)],
            put_ratio: [makeLegFromChain(0, "PE", "BUY", 1), makeLegFromChain(-2, "PE", "SELL", 2)],
            bull_call: [makeLegFromChain(0, "CE", "BUY"), makeLegFromChain(2, "CE", "SELL")],
            bull_put: [makeLegFromChain(-1, "PE", "SELL"), makeLegFromChain(-3, "PE", "BUY")],
            bear_put: [makeLegFromChain(0, "PE", "BUY"), makeLegFromChain(-2, "PE", "SELL")],
            bear_call: [makeLegFromChain(1, "CE", "SELL"), makeLegFromChain(3, "CE", "BUY")],
            short_straddle: [makeLegFromChain(0, "CE", "SELL"), makeLegFromChain(0, "PE", "SELL")],
            short_strangle: [makeLegFromChain(2, "CE", "SELL"), makeLegFromChain(-2, "PE", "SELL")],
            long_straddle: [makeLegFromChain(0, "CE", "BUY"), makeLegFromChain(0, "PE", "BUY")],
            long_strangle: [makeLegFromChain(2, "CE", "BUY"), makeLegFromChain(-2, "PE", "BUY")],
            covered_fut_strangle: [makeLegFromChain(0, "FUT", "BUY"), makeLegFromChain(2, "CE", "SELL"), makeLegFromChain(-2, "PE", "SELL")],
        };
        STATE.legs = (presets[name] || []).filter((l) => l.price > 0);
        evaluateBuilder();
    }

    async function evaluateBuilder() {
        if (!STATE.chain) return;
        if (!STATE.legs.length) {
            STATE.payoff = null;
            $("builder-kpis").innerHTML = "";
            $("builder-legs-body").innerHTML = `<tr><td colspan="9" class="muted">No active legs. Select a preset or click +B/+S from Option Chain.</td></tr>`;
            drawPayoffChart($("payoff-canvas"), null);
            return;
        }
        const payload = {
            legs: STATE.legs,
            spot: STATE.chain.spot,
            lot_size: STATE.chain.lot_size,
            dte_days: STATE.chain.dte_days,
            atm_iv: STATE.chain.atm_iv_pct,
            spot_shift_pct: Number($("sl-spot").value || 0),
            dte_override: Number($("sl-dte").value),
            iv_shift_pct: Number($("sl-iv").value || 0),
        };
        const resp = await fetch("/advanced-strategy/api/payoff/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (data.status !== "ok") return;
        STATE.payoff = data;
        renderBuilderOutput(data);
    }

    function renderBuilderOutput(data) {
        const m = data.metrics || {};
        $("builder-kpis").innerHTML = `
            <div class="kpi"><div class="k-lbl">Max Profit</div><div class="k-val pos">${fmtINR(m.max_profit)}</div><div class="k-sub">ROI: ${m.max_roi_pct !== null && m.max_roi_pct !== undefined ? m.max_roi_pct + "%" : "—"}</div></div>
            <div class="kpi"><div class="k-lbl">Max Loss</div><div class="k-val neg">${fmtINR(m.max_loss)}</div><div class="k-sub">R:R ${m.risk_reward ?? "—"}</div></div>
            <div class="kpi"><div class="k-lbl">Prob of Profit</div><div class="k-val">${m.pop_pct ?? 0}%</div><div class="k-sub">Breakevens: ${(m.breakevens || []).join(", ") || "—"}</div></div>
            <div class="kpi"><div class="k-lbl">${esc(m.net_flow_label || "Net Flow")}</div><div class="k-val">${fmtINR(m.net_premium)}</div><div class="k-sub">Est. Margin: ${fmtINR(m.estimated_margin)}</div></div>
            <div class="kpi"><div class="k-lbl">Simulated P&amp;L</div><div class="k-val ${(m.sim_pnl || 0) >= 0 ? "pos" : "neg"}">${fmtINR(m.sim_pnl)}</div><div class="k-sub">At Spot ₹${data.sim_spot} (${data.dte_days}d)</div></div>
            <div class="kpi"><div class="k-lbl">Net Greeks</div><div class="k-val">Δ ${m.net_delta} | Θ ${m.net_theta}</div><div class="k-sub">Γ ${m.net_gamma} | Vega ${m.net_vega}</div></div>
        `;
        $("builder-legs-body").innerHTML = (data.legs || []).map((lg, idx) => `
            <tr>
                <td><span class="badge ${lg.side === "BUY" ? "b-bull" : "b-bear"}">${lg.side}</span> <strong>${lg.strike} ${lg.option_type}</strong></td>
                <td><input type="number" class="leg-lots-inp" data-idx="${idx}" value="${lg.lots}" min="1" max="100" style="width:52px;padding:3px 5px;"></td>
                <td><input type="number" class="leg-px-inp" data-idx="${idx}" value="${lg.price}" step="0.05" style="width:74px;padding:3px 5px;"></td>
                <td>₹${lg.sim_price}</td>
                <td class="${lg.sim_pnl >= 0 ? "pos" : "neg"}">${fmtINR(lg.sim_pnl)}</td>
                <td>${lg.delta}</td>
                <td>${lg.theta}</td>
                <td>${lg.vega}</td>
                <td><button type="button" class="danger xs leg-del-btn" data-idx="${idx}">×</button></td>
            </tr>
        `).join("");

        document.querySelectorAll(".leg-del-btn").forEach((b) => b.addEventListener("click", () => {
            STATE.legs.splice(Number(b.dataset.idx), 1); evaluateBuilder();
        }));
        document.querySelectorAll(".leg-lots-inp").forEach((inp) => inp.addEventListener("change", () => {
            STATE.legs[Number(inp.dataset.idx)].lots = Math.max(1, Number(inp.value || 1)); evaluateBuilder();
        }));
        document.querySelectorAll(".leg-px-inp").forEach((inp) => inp.addEventListener("change", () => {
            STATE.legs[Number(inp.dataset.idx)].price = Math.max(0, Number(inp.value || 0)); evaluateBuilder();
        }));
        drawPayoffChart($("payoff-canvas"), data);
    }

    function loadStrategyInBuilder(legs, sym) {
        STATE.legs = legs.map((l) => ({ ...l, _symbol: sym || STATE.symbol }));
        switchTab("tab-builder");
        evaluateBuilder();
        toast("Strategy loaded into Builder");
    }

    // ---------------------------------------------------------------------
    // LIVE PAPER PORTFOLIO (SQLite DB + Real-Time Quotes + SL/Target + 15:15)
    // ---------------------------------------------------------------------

    async function syncPaperStrikeDropdown(sym) {
        let ch = STATE.ppChainBySym[sym];
        if (!ch) {
            const r = await fetch(`/advanced-strategy/api/chain/?symbol=${encodeURIComponent(sym)}`);
            const d = await r.json();
            if (d.status === "ok") { ch = d; STATE.ppChainBySym[sym] = d; }
        }
        if (ch && ch.rows) {
            $("pp-strike").innerHTML = ch.rows.map((row) => `<option value="${row.strike}" ${row.is_atm ? "selected" : ""}>${row.strike}${row.is_atm ? " (ATM)" : ""}</option>`).join("");
        }
    }

    function updatePaperFormVisibility() {
        const seg = $("pp-seg").value;
        const isOpt = seg === "OPTION";
        $("pp-opt-strike-wrap").style.display = isOpt ? "flex" : "none";
        $("pp-opt-type-wrap").style.display = isOpt ? "flex" : "none";
        $("pp-qty-lbl").textContent = seg === "EQUITY" ? "Shares" : "Lots";
        if (seg === "EQUITY") {
            $("pp-prod").value = "INTRADAY";
            if ($("pp-sym").value === "BANKNIFTY") $("pp-sym").value = "HDFCBANK";
        } else {
            $("pp-prod").value = "CARRY";
        }
        if (isOpt) syncPaperStrikeDropdown($("pp-sym").value);
    }

    async function loadPaperPortfolio(forceSnap = false) {
        const qs = new URLSearchParams({ segment: STATE.ppSegment });
        if (forceSnap) qs.set("snapshot", "1");
        const data = await safeFetchJson(`/advanced-strategy/api/paper-portfolio/?${qs}`);
        if (!data || data.status !== "ok") return;
        STATE.ppLastData = data;
        renderPaperPortfolio(data);
    }

    function fmtPctPlain(v) {
        const n = Number(v || 0);
        return `${n > 0 ? "+" : ""}${n.toFixed(2)}%`;
    }

    function renderPaperPortfolio(data) {
        STATE.ppLastData = data;
        const srcBadge = $("pp-source-badge");
        srcBadge.textContent = data.quote_source === "FYERS_LIVE" ? "FYERS LIVE QUOTES" : "DB FALLBACK PRICES";
        srcBadge.className = `badge ${data.quote_source === "FYERS_LIVE" ? "b-bull" : "b-neut"}`;
        $("pp-updated-lbl").textContent = `Updated: ${data.updated_at_ist}`;
        $("lnk-pp-csv-pos").href = `/advanced-strategy/api/paper-portfolio/export-positions.csv?segment=${encodeURIComponent(STATE.ppSegment)}`;

        if (data.auto_events && data.auto_events.length) {
            toast(`Auto Trigger: ${data.auto_events[0]}`);
        }

        const st = data.settings || {};
        if (st.sl_target_mode) $("pp-sl-mode").value = st.sl_target_mode;
        if (st.combined_scope) $("pp-comb-scope").value = st.combined_scope;
        if (document.activeElement !== $("pp-comb-sl-inr")) $("pp-comb-sl-inr").value = st.combined_sl_inr ?? "";
        if (document.activeElement !== $("pp-comb-sl-pct")) $("pp-comb-sl-pct").value = st.combined_sl_pct ?? "";
        if (document.activeElement !== $("pp-comb-tg-inr")) $("pp-comb-tg-inr").value = st.combined_target_inr ?? "";
        if (document.activeElement !== $("pp-comb-tg-pct")) $("pp-comb-tg-pct").value = st.combined_target_pct ?? "";

        const s = data.summary || {};
        const tot = s.TOTAL || {};
        const totVal = Number(tot.total_pnl_inr || 0);
        const heroEl = $("pp-hero-pnl");
        heroEl.className = `fyers-total-pnl ${totVal > 0 ? "pos" : (totVal < 0 ? "neg" : "")}`;
        heroEl.textContent = `${fmtINR(totVal)} (${fmtPctPlain(tot.total_pnl_pct)})`;

        $("pp-hero-sub").innerHTML = `
            <span>Invested: <strong>₹${Number(tot.invested_inr || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 })}</strong></span>
            <span>Current: <strong>₹${Number(tot.current_inr || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 })}</strong></span>
            <span>Today's P&amp;L: <strong class="${Number(tot.days_pnl_inr || 0) >= 0 ? "pos" : "neg"}">${fmtINR(tot.days_pnl_inr || 0)} (${fmtPctPlain(tot.days_pnl_pct)})</strong></span>
            <span>Unrealized: <strong class="${Number(tot.unrealized_inr || 0) >= 0 ? "pos" : "neg"}">${fmtINR(tot.unrealized_inr || 0)} (${fmtPctPlain(tot.open_pnl_pct)})</strong></span>
            <span>Realized: <strong class="${Number(tot.realized_inr || 0) >= 0 ? "pos" : "neg"}">${fmtINR(tot.realized_inr || 0)}</strong></span>
        `;

        const hr = Number(tot.hit_rate_pct || 0);
        $("pp-hitrate-lbl").textContent = `${hr.toFixed(1)}% (${tot.winners || 0}W / ${tot.losers || 0}L)`;
        $("pp-hitrate-fill").style.width = `${tot.count ? Math.max(0, Math.min(100, hr)) : 50}%`;

        if (data.capital_xirr) renderCapitalXirr(data.capital_xirr);

        // Category-Wise P&L Cards (Click to filter, EVERY card shows ₹ AND %)
        const cards = [
            ["ALL", "Total (All Categories)", s.TOTAL || {}],
            ["EQUITY", "Equity (Cash)", s.EQUITY || {}],
            ["FUTURE", "Futures", s.FUTURE || {}],
            ["OPTION", "Options", s.OPTION || {}],
        ];
        $("pp-summary-kpis").innerHTML = cards.map(([segKey, title, obj]) => {
            const val = Number(obj.total_pnl_inr || 0);
            const cls = val > 0 ? "pos" : (val < 0 ? "neg" : "");
            return `
                <div class="fyers-cat-card ${STATE.ppSegment === segKey ? "active" : ""}" data-seg="${segKey}">
                    <div class="k-lbl">${esc(title)} (${obj.count || 0})</div>
                    <div class="k-val ${cls}" style="font-size:17px;">${fmtINR(val)} <span style="font-size:13px;">(${fmtPctPlain(obj.total_pnl_pct)})</span></div>
                    <div class="k-sub">Open ${obj.open_count || 0}: ${fmtINR(obj.unrealized_inr || 0)} (${fmtPctPlain(obj.open_pnl_pct)}) | Closed ${obj.closed_count || 0}: ${fmtINR(obj.realized_inr || 0)}</div>
                </div>
            `;
        }).join("");

        $("pp-summary-kpis").querySelectorAll(".fyers-cat-card").forEach((card) => {
            card.addEventListener("click", () => {
                STATE.ppSegment = card.dataset.seg;
                $("pp-filter-pills").querySelectorAll(".pill-btn").forEach((x) => x.classList.toggle("active", x.dataset.seg === STATE.ppSegment));
                loadPaperPortfolio(false);
            });
        });

        renderGroupedPositions(data);

        // Plot stored SQLite Live P&L curve
        const hist = data.pnl_history || [];
        drawMultiLineChart($("pp-pnl-canvas"), {
            "Total P&L ₹": hist.map((p) => ({ time_ist: p.time_ist, v: p.total_pnl_inr })),
            "Equity ₹": hist.map((p) => ({ time_ist: p.time_ist, v: p.equity_pnl_inr })),
            "Futures ₹": hist.map((p) => ({ time_ist: p.time_ist, v: p.future_pnl_inr })),
            "Options ₹": hist.map((p) => ({ time_ist: p.time_ist, v: p.option_pnl_inr })),
        }, "v", $("pp-pnl-legend"));
    }

    function sortRows(rows) {
        const key = STATE.ppSortKey;
        const dir = STATE.ppSortDir;
        return [...rows].sort((a, b) => {
            // Open positions always above closed when sorting by default P&L, unless user sorts explicitly by status
            if (a.status === "OPEN" && b.status !== "OPEN" && key === "pnl_inr") return -1;
            if (a.status !== "OPEN" && b.status === "OPEN" && key === "pnl_inr") return 1;
            const va = a[key], vb = b[key];
            if (typeof va === "string" || typeof vb === "string") {
                return String(va || "").localeCompare(String(vb || "")) * dir;
            }
            return ((Number(va || 0) - Number(vb || 0)) * dir);
        });
    }

    function renderGroupedPositions(data) {
        const box = $("pp-grouped-container");
        const stFilter = $("pp-status-filter").value;
        const groupBy = $("pp-group-by").value;
        const q = ($("pp-search").value || "").trim().toUpperCase();

        let rows = (data.positions || []).filter((r) => {
            if (q && !String(r.contract_symbol).toUpperCase().includes(q) && !String(r.underlying).toUpperCase().includes(q)) return false;
            if (stFilter === "OPEN") return r.status === "OPEN";
            if (stFilter === "CLOSED") return r.status !== "OPEN";
            if (stFilter === "GAINERS") return Number(r.pnl_inr) > 0;
            if (stFilter === "LOSERS") return Number(r.pnl_inr) < 0;
            return true;
        });

        if (!rows.length) {
            box.innerHTML = `<div class="muted" style="padding:18px;background:#0e1622;border:1px solid #24334a;border-radius:8px;">No positions match the current filter. Open a trade above or click "Deploy to Live Paper Portfolio" from Strategy Builder / Paper Basket.</div>`;
            return;
        }

        const groups = [];
        if (groupBy === "CATEGORY") {
            [["EQUITY", "Equity (Cash)"], ["FUTURE", "Futures"], ["OPTION", "Options"]].forEach(([k, label]) => {
                const sub = rows.filter((r) => r.segment === k);
                if (sub.length) groups.push({ key: k, label, rows: sortRows(sub), stats: (data.summary || {})[k] });
            });
        } else if (groupBy === "PRODUCT") {
            [["INTRADAY", "Intraday (Equity auto sq-off 15:15)"], ["CARRY", "Overnight / Delivery & F&O Carry"]].forEach(([k, label]) => {
                const sub = rows.filter((r) => r.product === k);
                if (sub.length) groups.push({ key: k, label, rows: sortRows(sub), stats: (data.summary || {})[k] });
            });
        } else {
            groups.push({ key: "ALL", label: "All Positions", rows: sortRows(rows), stats: (data.summary || {}).TOTAL });
        }

        const arrow = (col) => STATE.ppSortKey === col ? (STATE.ppSortDir > 0 ? " ▲" : " ▼") : " ⇅";

        box.innerHTML = groups.map((g) => {
            const gPnl = g.rows.reduce((acc, r) => acc + Number(r.pnl_inr || 0), 0);
            const gCap = g.rows.reduce((acc, r) => {
                const notl = Math.abs(Number(r.entry_price) * Number(r.qty));
                return acc + (r.segment === "EQUITY" || (r.segment === "OPTION" && r.side === "BUY") ? notl : notl * 0.2);
            }, 0);
            const gPct = gCap > 0 ? (gPnl / gCap) * 100.0 : 0.0;
            const collapsed = STATE.ppCollapsed.has(g.key);
            const gCls = gPnl > 0 ? "pos" : (gPnl < 0 ? "neg" : "muted");

            const bodyRows = g.rows.map((r) => {
                const isOpen = r.status === "OPEN";
                const sideHtml = isOpen
                    ? `<span class="${r.side === "BUY" ? "side-buy" : "side-sell"}">${r.side === "BUY" ? "Buy" : "Sell"}</span>`
                    : `<span class="muted">${r.side} (Closed)</span>`;
                const prodLabel = r.segment === "EQUITY"
                    ? (r.product === "INTRADAY" ? "Intraday (15:15)" : "Delivery")
                    : (r.product === "INTRADAY" ? "Intraday" : "Overnight");
                const subTitle = r.expiry_date ? `NSE · ${esc(r.expiry_date)}` : "NSE · Cash";
                const ltpChgCls = Number(r.scrip_change_pct) >= 0 ? "pos" : "neg";
                const pnlCls = Number(r.pnl_inr) > 0 ? "pos" : (Number(r.pnl_inr) < 0 ? "neg" : "muted");
                const dayCls = Number(r.days_pnl_inr) > 0 ? "pos" : (Number(r.days_pnl_inr) < 0 ? "neg" : "muted");
                const slTxt = [r.sl_price ? `SL ₹${r.sl_price}` : null, r.sl_pct ? `SL -${r.sl_pct}%` : null].filter(Boolean).join(" ");
                const tgTxt = [r.target_price ? `TG ₹${r.target_price}` : null, r.target_pct ? `TG +${r.target_pct}%` : null].filter(Boolean).join(" ");
                const stCls = isOpen ? "b-info" : (r.status.includes("TARGET") ? "b-bull" : (r.status.includes("SL") || r.status.includes("SQOFF") ? "b-bear" : "b-neut"));

                return `
                    <tr class="${isOpen ? "" : "row-closed"}">
                        <td>
                            <div class="two-line-main">${esc(r.contract_symbol)}</div>
                            <div class="two-line-sub"><span class="badge seg-${esc(r.segment)}" style="padding:1px 5px;font-size:9px;">${esc(r.segment)}</span> ${subTitle}</div>
                        </td>
                        <td style="text-align:center;">${sideHtml}</td>
                        <td style="text-align:center;">
                            <div>${prodLabel}</div>
                            <span class="badge ${stCls}" style="font-size:9px;">${esc(r.status)}</span>
                        </td>
                        <td>
                            <div class="two-line-main">${isOpen ? r.qty : 0}</div>
                            <div class="two-line-sub">${r.segment === "EQUITY" ? `${r.qty} sh` : `${r.lots}L × ${r.lot_size}`}</div>
                        </td>
                        <td>
                            <div class="two-line-main">₹${Number(r.entry_price).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
                            ${!isOpen && r.close_price ? `<div class="two-line-sub">Exit ₹${Number(r.close_price).toFixed(2)}</div>` : ""}
                        </td>
                        <td>
                            <div class="two-line-main">₹${Number(r.last_price).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
                            <div class="two-line-sub ${ltpChgCls}">${Number(r.scrip_change_inr) >= 0 ? "+" : ""}${Number(r.scrip_change_inr || 0).toFixed(2)} (${fmtPctPlain(r.scrip_change_pct)})</div>
                        </td>
                        <td>
                            <div>₹${Number(r.invested_inr || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })}</div>
                            <div class="two-line-sub">Cur ₹${Number(r.current_inr || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })}</div>
                        </td>
                        <td>
                            <div class="two-line-main ${pnlCls}">${fmtINR(r.pnl_inr)}</div>
                            <div class="two-line-sub ${pnlCls}">(${fmtPctPlain(r.pnl_pct)})</div>
                        </td>
                        <td>
                            <div class="two-line-main ${dayCls}">${isOpen ? fmtINR(r.days_pnl_inr) : "—"}</div>
                            <div class="two-line-sub ${dayCls}">${isOpen ? `(${fmtPctPlain(r.days_pnl_pct)})` : (r.close_reason ? esc(r.close_reason).slice(0, 26) : "Closed")}</div>
                        </td>
                        <td>
                            <div class="two-line-sub">${slTxt || "SL: —"} | ${tgTxt || "TG: —"}</div>
                            <div style="margin-top:4px;">
                                ${isOpen ? `<button type="button" class="sell-btn xs pp-close-btn" data-id="${r.id}">Exit</button> <button type="button" class="sec xs pp-sl-btn" data-id="${r.id}" data-slp="${r.sl_price ?? ""}" data-slpc="${r.sl_pct ?? ""}" data-tgp="${r.target_price ?? ""}" data-tgpc="${r.target_pct ?? ""}">SL/TG</button>` : ""}
                                <button type="button" class="danger xs pp-del-btn" data-id="${r.id}">×</button>
                            </div>
                        </td>
                    </tr>
                `;
            }).join("");

            return `
                <div class="fyers-group-hdr" data-gkey="${g.key}">
                    <div class="fyers-group-title">
                        <span>${collapsed ? "▸" : "▾"} ${esc(g.label)} (${g.rows.length})</span>
                    </div>
                    <div class="fyers-group-pnl ${gCls}">P&amp;L ${fmtINR(gPnl)} (${fmtPctPlain(gPct)})</div>
                </div>
                <div class="table-wrap" style="display:${collapsed ? "none" : "block"};max-height:420px;">
                    <table class="fyers-table">
                        <thead>
                            <tr>
                                <th data-sort="contract_symbol">Symbol${arrow("contract_symbol")}</th>
                                <th data-sort="side" style="text-align:center;">Side${arrow("side")}</th>
                                <th data-sort="product" style="text-align:center;">Product${arrow("product")}</th>
                                <th data-sort="qty">Qty${arrow("qty")}</th>
                                <th data-sort="entry_price">Avg Price${arrow("entry_price")}</th>
                                <th data-sort="last_price">LTP (Chg %)${arrow("last_price")}</th>
                                <th data-sort="invested_inr">Invested / Cur${arrow("invested_inr")}</th>
                                <th data-sort="pnl_inr">Total P&amp;L (%)${arrow("pnl_inr")}</th>
                                <th data-sort="days_pnl_inr">Day's P&amp;L (%)${arrow("days_pnl_inr")}</th>
                                <th>SL / Target &amp; Actions</th>
                            </tr>
                        </thead>
                        <tbody>${bodyRows}</tbody>
                    </table>
                </div>
            `;
        }).join("");

        box.querySelectorAll(".fyers-group-hdr").forEach((hdr) => hdr.addEventListener("click", () => {
            const k = hdr.dataset.gkey;
            if (STATE.ppCollapsed.has(k)) STATE.ppCollapsed.delete(k); else STATE.ppCollapsed.add(k);
            renderGroupedPositions(data);
        }));

        box.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
            const col = th.dataset.sort;
            if (STATE.ppSortKey === col) STATE.ppSortDir *= -1;
            else { STATE.ppSortKey = col; STATE.ppSortDir = -1; }
            renderGroupedPositions(data);
        }));

        box.querySelectorAll(".pp-close-btn").forEach((b) => b.addEventListener("click", async () => {
            const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/close/", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
                body: JSON.stringify({ id: Number(b.dataset.id) }),
            });
            if (out && out.status === "ok") { renderPaperPortfolio(out.portfolio); toast("Position squared off manually"); }
        }));

        box.querySelectorAll(".pp-sl-btn").forEach((b) => b.addEventListener("click", async () => {
            const slPx = prompt("Scrip Stop-Loss Price ₹ (leave blank for none):", b.dataset.slp);
            if (slPx === null) return;
            const slPct = prompt("Scrip Stop-Loss % (e.g. 2 for -2%, blank for none):", b.dataset.slpc);
            if (slPct === null) return;
            const tgPx = prompt("Scrip Target Price ₹ (blank for none):", b.dataset.tgp);
            if (tgPx === null) return;
            const tgPct = prompt("Scrip Target % (e.g. 4 for +4%, blank for none):", b.dataset.tgpc);
            if (tgPct === null) return;
            const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/sl-target/", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
                body: JSON.stringify({
                    id: Number(b.dataset.id),
                    sl_price: slPx, sl_pct: slPct, target_price: tgPx, target_pct: tgPct,
                }),
            });
            if (out && out.status === "ok") { renderPaperPortfolio(out.portfolio); toast("Updated scrip SL / Target"); }
        }));

        box.querySelectorAll(".pp-del-btn").forEach((b) => b.addEventListener("click", async () => {
            const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/delete/", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
                body: JSON.stringify({ id: Number(b.dataset.id) }),
            });
            if (out && out.status === "ok") loadPaperPortfolio(false);
        }));
    }

    async function deployLegsToPaperPortfolio(legs, sym) {
        if (!legs || !legs.length) { toast("No legs to deploy."); return; }
        const positions = legs.map((l) => {
            const isFut = l.option_type === "FUT";
            return {
                segment: isFut ? "FUTURE" : "OPTION",
                underlying: sym || l.symbol || STATE.symbol,
                side: l.side,
                product: "CARRY",
                lots: l.lots || 1,
                contract_symbol: isFut ? "" : (l.option_symbol || ""),
                strike: l.strike,
                option_type: isFut ? "" : l.option_type,
                expiry_date: l.expiry || STATE.expiry,
                entry_price: Number(l.price || 0) > 0 ? Number(l.price) : null,
                notes: "Deployed from Strategy Builder/Basket",
            };
        });
        const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/open/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ positions }),
        });
        if (out && out.status === "ok") {
            switchTab("tab-paper");
            renderPaperPortfolio(out.portfolio);
            toast(`Deployed ${out.created_count} leg(s) into Live Paper Portfolio (SQLite DB)`);
        }
    }

    // Named Position Groups & Paper Basket
    function renderGroups() {
        const groups = readLS(LS_GROUPS, []);
        const grid = $("groups-grid");
        if (!groups.length) {
            grid.innerHTML = `<div class="muted">No saved position groups yet. Build a strategy and click "Save Group".</div>`;
            return;
        }
        grid.innerHTML = groups.map((g, i) => `
            <div class="strat-card">
                <div class="panel-head" style="margin:0;">
                    <h4>${esc(g.name)}</h4>
                    <span class="badge b-info">${esc(g.symbol)} · ${esc(g.expiry)}</span>
                </div>
                <div class="muted">Saved: ${esc(g.saved_at)}</div>
                <div class="strat-legs">${g.legs.map((l) => `${l.side} ${l.lots}x ${l.strike} ${l.option_type} @ ₹${l.price}`).join("<br>")}</div>
                <div class="inline-row" style="margin:0;">
                    <button type="button" class="xs grp-load" data-i="${i}">Load in Builder</button>
                    <button type="button" class="teal xs grp-deploy" data-i="${i}">Deploy Live Paper</button>
                    <button type="button" class="sec xs grp-basket" data-i="${i}">+ Basket</button>
                    <button type="button" class="danger xs grp-del" data-i="${i}">Delete</button>
                </div>
            </div>
        `).join("");
        grid.querySelectorAll(".grp-load").forEach((b) => b.addEventListener("click", async () => {
            const g = groups[Number(b.dataset.i)];
            if (g.symbol !== STATE.symbol) { $("global-symbol").value = g.symbol; await loadGlobalChain(false); }
            loadStrategyInBuilder(g.legs, g.symbol);
        }));
        grid.querySelectorAll(".grp-deploy").forEach((b) => b.addEventListener("click", () => {
            const g = groups[Number(b.dataset.i)];
            deployLegsToPaperPortfolio(g.legs, g.symbol);
        }));
        grid.querySelectorAll(".grp-basket").forEach((b) => b.addEventListener("click", () => {
            addLegsToBasket(groups[Number(b.dataset.i)].legs, groups[Number(b.dataset.i)].symbol);
        }));
        grid.querySelectorAll(".grp-del").forEach((b) => b.addEventListener("click", () => {
            groups.splice(Number(b.dataset.i), 1); writeLS(LS_GROUPS, groups); renderGroups();
        }));
    }

    function addLegsToBasket(legs, sym) {
        const basket = readLS(LS_BASKET, []);
        const lot = (window.ADV_LOT_SIZES || {})[sym || STATE.symbol] || 1;
        legs.forEach((l) => basket.push({
            symbol: sym || STATE.symbol,
            option_symbol: l.option_symbol || `${sym || STATE.symbol} ${l.strike} ${l.option_type}`,
            side: l.side, strike: l.strike, option_type: l.option_type,
            expiry: l.expiry || STATE.expiry, lots: l.lots || 1, lot_size: lot, price: Number(l.price || 0),
        }));
        writeLS(LS_BASKET, basket);
        renderBasket();
        toast(`Added ${legs.length} leg(s) to Paper Basket`);
    }

    function renderBasket() {
        const basket = readLS(LS_BASKET, []);
        let netFlow = 0;
        basket.forEach((b) => {
            const qty = b.lots * (b.lot_size || 1);
            netFlow += (b.side === "SELL" ? 1 : -1) * b.price * qty;
        });
        $("basket-kpis").innerHTML = `
            <div class="kpi"><div class="k-lbl">Total Basket Legs</div><div class="k-val">${basket.length}</div></div>
            <div class="kpi"><div class="k-lbl">Net Paper Cashflow</div><div class="k-val ${netFlow >= 0 ? "pos" : "neg"}">${fmtINR(netFlow)}</div><div class="k-sub">${netFlow >= 0 ? "Net Credit" : "Net Debit"}</div></div>
            <div class="kpi"><div class="k-lbl">Execution Mode</div><div class="k-val warn">MANUAL ONLY</div><div class="k-sub">No broker API order firing</div></div>
        `;
        $("basket-body").innerHTML = basket.length ? basket.map((b, i) => {
            const qty = b.lots * (b.lot_size || 1);
            const flow = (b.side === "SELL" ? 1 : -1) * b.price * qty;
            return `
                <tr>
                    <td><strong>${esc(b.option_symbol)}</strong></td>
                    <td><span class="badge ${b.side === "BUY" ? "b-bull" : "b-bear"}">${b.side}</span></td>
                    <td>${b.strike} ${b.option_type}</td>
                    <td>${esc(b.expiry)}</td>
                    <td>${b.lots} (${qty})</td>
                    <td>₹${b.price}</td>
                    <td class="${flow >= 0 ? "pos" : "neg"}">${fmtINR(flow)}</td>
                    <td><button type="button" class="danger xs bsk-del" data-i="${i}">×</button></td>
                </tr>
            `;
        }).join("") : `<tr><td colspan="8" class="muted">Paper Basket is empty.</td></tr>`;

        document.querySelectorAll(".bsk-del").forEach((btn) => btn.addEventListener("click", () => {
            basket.splice(Number(btn.dataset.i), 1); writeLS(LS_BASKET, basket); renderBasket();
        }));
    }

    // ---------------------------------------------------------------------
    // Wizard, Expiry Trades, Easy Options
    // ---------------------------------------------------------------------

    function renderStrategyCards(containerId, items, showThesis) {
        const box = $(containerId);
        if (!items || !items.length) {
            box.innerHTML = `<div class="muted">No strategies matched for current snapshot.</div>`;
            return;
        }
        box.innerHTML = items.map((s, i) => {
            const m = s.metrics || {};
            return `
                <div class="strat-card">
                    <div class="panel-head" style="margin:0;">
                        <h4>${esc(s.name)}</h4>
                        ${s.risk_tier ? `<span class="badge b-info">${esc(s.risk_tier)}</span>` : ""}
                    </div>
                    <div class="muted">${esc(showThesis ? s.thesis : s.description)}</div>
                    <div class="strat-metrics">
                        <div>Max Profit: <span class="pos">${fmtINR(m.max_profit)}</span></div>
                        <div>Max Loss: <span class="neg">${fmtINR(m.max_loss)}</span></div>
                        <div>POP: <strong>${m.pop_pct ?? 0}%</strong></div>
                        <div>Theta/day: <strong>${m.net_theta ?? 0}</strong></div>
                        <div>Est. Margin: <strong>${fmtINR(m.estimated_margin)}</strong></div>
                        <div>Breakevens: <strong>${(m.breakevens || []).join(" / ") || "—"}</strong></div>
                    </div>
                    ${m.target_pnl !== null && m.target_pnl !== undefined ? `<div>Target P&amp;L: <span class="${m.target_pnl >= 0 ? "pos" : "neg"}">${fmtINR(m.target_pnl)}</span></div>` : ""}
                    <div class="strat-legs">${(s.legs || []).map((l) => `${l.side} ${l.lots}x ${l.strike} ${l.option_type} @ ₹${l.price}`).join("<br>")}</div>
                    <div class="inline-row" style="margin:0;">
                        <button type="button" class="xs card-load" data-i="${i}">Load in Builder</button>
                        <button type="button" class="teal xs card-deploy" data-i="${i}">Live Paper Trade</button>
                        <button type="button" class="sec xs card-basket" data-i="${i}">+ Basket</button>
                    </div>
                </div>
            `;
        }).join("");
        box.querySelectorAll(".card-load").forEach((b) => b.addEventListener("click", () => loadStrategyInBuilder(items[Number(b.dataset.i)].legs, STATE.symbol)));
        box.querySelectorAll(".card-deploy").forEach((b) => b.addEventListener("click", () => deployLegsToPaperPortfolio(items[Number(b.dataset.i)].legs, STATE.symbol)));
        box.querySelectorAll(".card-basket").forEach((b) => b.addEventListener("click", () => addLegsToBasket(items[Number(b.dataset.i)].legs, STATE.symbol)));
    }

    async function loadWizard(viewOverride, targetId) {
        const view = viewOverride || $("wiz-view").value;
        const target = viewOverride ? "" : ($("wiz-target").value || "");
        const qs = new URLSearchParams({ symbol: STATE.symbol, expiry: STATE.expiry, view });
        if (target) qs.set("target_price", target);
        const resp = await fetch(`/advanced-strategy/api/wizard/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        renderStrategyCards(targetId || "wizard-results", data.strategies, false);
    }

    async function loadExpiryTrades() {
        const qs = new URLSearchParams({ symbol: STATE.symbol, expiry: STATE.expiry });
        const resp = await fetch(`/advanced-strategy/api/expiry-trades/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        $("expiry-kpis").innerHTML = `
            <div class="kpi"><div class="k-lbl">Expiry / DTE</div><div class="k-val">${esc(data.expiry)} (${data.dte_days}d)</div></div>
            <div class="kpi"><div class="k-lbl">Max Pain</div><div class="k-val">${data.max_pain ?? "—"}</div></div>
            <div class="kpi"><div class="k-lbl">ATM Straddle</div><div class="k-val">₹${data.atm_straddle}</div><div class="k-sub">1-SD ±₹${data.expected_move_1sd}</div></div>
            <div class="kpi"><div class="k-lbl">CE Resistance Wall</div><div class="k-val neg">${data.ce_wall ? data.ce_wall.strike : "—"}</div></div>
            <div class="kpi"><div class="k-lbl">PE Support Wall</div><div class="k-val pos">${data.pe_wall ? data.pe_wall.strike : "—"}</div></div>
        `;
        renderStrategyCards("expiry-results", data.trades, true);
    }

    // ---------------------------------------------------------------------
    // Option Chain (Basic & Advanced) with OI Change (%)
    // ---------------------------------------------------------------------

    function renderOptionChain() {
        if (!STATE.chain) return;
        const adv = $("chain-mode").value === "advanced";
        const depth = Number($("chain-depth").value || 15);
        const rows = STATE.chain.rows || [];
        const atmIdx = rows.findIndex((r) => r.is_atm);
        const sliced = depth >= 500 ? rows : rows.slice(Math.max(0, atmIdx - depth), Math.min(rows.length, atmIdx + depth + 1));

        $("chain-thead").innerHTML = adv ? `
            <tr>
                <th>Action</th><th>Buildup</th><th>OI</th><th>OI Chg (%)</th><th>Vol</th><th>IV%</th><th>Δ</th><th>Θ</th><th>Bid/Ask</th><th>CE LTP</th>
                <th>STRIKE</th>
                <th>PE LTP</th><th>Bid/Ask</th><th>Θ</th><th>Δ</th><th>IV%</th><th>Vol</th><th>OI Chg (%)</th><th>OI</th><th>Buildup</th><th>Action</th>
            </tr>
        ` : `
            <tr>
                <th>Action</th><th>OI</th><th>OI Chg (%)</th><th>Vol</th><th>IV%</th><th>CE LTP</th>
                <th>STRIKE</th>
                <th>PE LTP</th><th>IV%</th><th>Vol</th><th>OI Chg (%)</th><th>OI</th><th>Action</th>
            </tr>
        `;

        const spot = STATE.chain.spot;
        $("chain-tbody").innerHTML = sliced.map((r) => {
            const ce = r.CE || {}, pe = r.PE || {};
            const ceItm = r.strike < spot ? "itm" : "";
            const peItm = r.strike > spot ? "itm" : "";
            const ceBtns = `<button class="buy-btn xs oc-add" data-k="${r.strike}" data-t="CE" data-s="BUY">+B</button> <button class="sell-btn xs oc-add" data-k="${r.strike}" data-t="CE" data-s="SELL">+S</button>`;
            const peBtns = `<button class="buy-btn xs oc-add" data-k="${r.strike}" data-t="PE" data-s="BUY">+B</button> <button class="sell-btn xs oc-add" data-k="${r.strike}" data-t="PE" data-s="SELL">+S</button>`;
            if (adv) {
                return `
                    <tr class="${r.is_atm ? "atm-row" : ""}">
                        <td class="${ceItm}">${ceBtns}</td>
                        <td class="${ceItm}">${esc(ce.buildup || "—")}</td>
                        <td class="${ceItm}">${(ce.oi || 0).toLocaleString("en-IN")}</td>
                        <td class="${ceItm}">${fmtOiChg(ce.oi_change, ce.oi_change_pct)}</td>
                        <td class="${ceItm}">${(ce.volume || 0).toLocaleString("en-IN")}</td>
                        <td class="${ceItm}">${ce.iv_pct ?? "—"}</td>
                        <td class="${ceItm}">${ce.delta ?? "—"}</td>
                        <td class="${ceItm}">${ce.theta ?? "—"}</td>
                        <td class="${ceItm}">${ce.bid ?? "—"}/${ce.ask ?? "—"}</td>
                        <td class="${ceItm}"><strong>${ce.ltp ?? "—"}</strong></td>
                        <td class="strike-col">${r.strike}</td>
                        <td class="${peItm}"><strong>${pe.ltp ?? "—"}</strong></td>
                        <td class="${peItm}">${pe.bid ?? "—"}/${pe.ask ?? "—"}</td>
                        <td class="${peItm}">${pe.theta ?? "—"}</td>
                        <td class="${peItm}">${pe.delta ?? "—"}</td>
                        <td class="${peItm}">${pe.iv_pct ?? "—"}</td>
                        <td class="${peItm}">${(pe.volume || 0).toLocaleString("en-IN")}</td>
                        <td class="${peItm}">${fmtOiChg(pe.oi_change, pe.oi_change_pct)}</td>
                        <td class="${peItm}">${(pe.oi || 0).toLocaleString("en-IN")}</td>
                        <td class="${peItm}">${esc(pe.buildup || "—")}</td>
                        <td class="${peItm}">${peBtns}</td>
                    </tr>
                `;
            }
            return `
                <tr class="${r.is_atm ? "atm-row" : ""}">
                    <td class="${ceItm}">${ceBtns}</td>
                    <td class="${ceItm}">${(ce.oi || 0).toLocaleString("en-IN")}</td>
                    <td class="${ceItm}">${fmtOiChg(ce.oi_change, ce.oi_change_pct)}</td>
                    <td class="${ceItm}">${(ce.volume || 0).toLocaleString("en-IN")}</td>
                    <td class="${ceItm}">${ce.iv_pct ?? "—"}</td>
                    <td class="${ceItm}"><strong>${ce.ltp ?? "—"}</strong></td>
                    <td class="strike-col">${r.strike}</td>
                    <td class="${peItm}"><strong>${pe.ltp ?? "—"}</strong></td>
                    <td class="${peItm}">${pe.iv_pct ?? "—"}</td>
                    <td class="${peItm}">${(pe.volume || 0).toLocaleString("en-IN")}</td>
                    <td class="${peItm}">${fmtOiChg(pe.oi_change, pe.oi_change_pct)}</td>
                    <td class="${peItm}">${(pe.oi || 0).toLocaleString("en-IN")}</td>
                    <td class="${peItm}">${peBtns}</td>
                </tr>
            `;
        }).join("");

        $("chain-tbody").querySelectorAll(".oc-add").forEach((b) => b.addEventListener("click", () => {
            STATE.legs.push(makeLegFromChain(Number(b.dataset.k), b.dataset.t, b.dataset.s, 1, true));
            evaluateBuilder();
            toast(`Added ${b.dataset.s} ${b.dataset.k} ${b.dataset.t} to Builder`);
        }));
    }

    // ---------------------------------------------------------------------
    // OI Charts, Multistrike OI / Live Options, Multi Straddle-Strangle
    // ---------------------------------------------------------------------

    async function loadOICharts() {
        const qs = new URLSearchParams({ symbol: STATE.symbol, expiry: STATE.expiry, days: $("oi-days").value });
        const resp = await fetch(`/advanced-strategy/api/oi-charts/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        const bars = data.strike_bars || [];
        const labels = bars.map((b) => b.strike);
        const atmIdx = bars.findIndex((b) => b.is_atm);

        drawGroupedBars($("oi-strike-canvas"), labels, bars.map((b) => b.ce_oi), bars.map((b) => b.pe_oi), "#ef4444", "#22c55e", atmIdx, "Call OI", "Put OI");
        drawGroupedBars($("oi-chg-canvas"), labels, bars.map((b) => b.ce_oi_change), bars.map((b) => b.pe_oi_change), "#f97316", "#14b8a6", atmIdx, "Call OI Chg", "Put OI Chg", bars.map((b) => b.ce_oi_change_pct), bars.map((b) => b.pe_oi_change_pct));

        const agg = data.aggregate_series || [];
        drawMultiLineChart($("oi-agg-canvas"), {
            "Call OI": agg.map((a) => ({ time_ist: a.time_ist, v: a.call_oi })),
            "Put OI": agg.map((a) => ({ time_ist: a.time_ist, v: a.put_oi })),
        }, "v", $("oi-agg-legend"));

        // Below-chart Strike-Wise OI & OI Change (%) Breakdown Table
        $("oi-breakdown-body").innerHTML = bars.map((b) => {
            const pcr = b.ce_oi > 0 ? (b.pe_oi / b.ce_oi).toFixed(2) : "—";
            return `
                <tr class="${b.is_atm ? "atm-row" : ""}">
                    <td><strong>${b.strike}${b.is_atm ? " (ATM)" : ""}</strong></td>
                    <td>${b.ce_oi.toLocaleString("en-IN")}</td>
                    <td>${fmtOiChg(b.ce_oi_change, b.ce_oi_change_pct)}</td>
                    <td>${b.pe_oi.toLocaleString("en-IN")}</td>
                    <td>${fmtOiChg(b.pe_oi_change, b.pe_oi_change_pct)}</td>
                    <td>${pcr}</td>
                </tr>
            `;
        }).join("");
    }

    function renderMultistrikeTags() {
        $("ms-selected-tags").innerHTML = STATE.msLegs.map((lg, i) => `
            <span class="badge b-info">${lg.k} ${lg.t} <a href="#" data-i="${i}" class="ms-rm" style="color:#fff;margin-left:4px;">×</a></span>
        `).join("");
        $("ms-selected-tags").querySelectorAll(".ms-rm").forEach((a) => a.addEventListener("click", (e) => {
            e.preventDefault();
            STATE.msLegs.splice(Number(a.dataset.i), 1);
            renderMultistrikeTags();
            loadMultistrike();
        }));
    }

    async function loadMultistrike() {
        const qs = new URLSearchParams({ symbol: STATE.symbol, expiry: STATE.expiry, days: $("ms-days").value });
        if (STATE.msLegs.length) {
            qs.set("legs", STATE.msLegs.map((l) => `${l.k}:${l.t}`).join(","));
        }
        const resp = await fetch(`/advanced-strategy/api/multistrike-oi/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        const metricKey = $("ms-metric").value;
        const metricLbl = $("ms-metric").options[$("ms-metric").selectedIndex].text;
        const meta = drawMultiLineChart($("ms-canvas"), data.series, metricKey, $("ms-legend"));

        // Below-chart breakdown table so user sees exact values for every selected Call/Put line!
        $("ms-summary-body").innerHTML = meta.length ? meta.map((m) => `
            <tr>
                <td><span class="swatch" style="background:${m.color};"></span><strong>${esc(m.name)}</strong></td>
                <td>${esc(metricLbl)}</td>
                <td>${fmtNum(m.first)}</td>
                <td><strong>${fmtNum(m.last)}</strong></td>
                <td class="${m.chg >= 0 ? "pos" : "neg"}">${m.chg > 0 ? "+" : ""}${fmtNum(m.chg)}</td>
                <td>${fmtSignedPct(m.chgPct)}</td>
                <td>${fmtNum(m.low)} / ${fmtNum(m.high)}</td>
                <td>${m.count}</td>
            </tr>
        `).join("") : `<tr><td colspan="8" class="muted">No points plotted.</td></tr>`;
    }

    async function loadStraddleStrangle() {
        const qs = new URLSearchParams({ symbol: STATE.symbol, expiry: STATE.expiry, days: $("ss-days").value });
        const resp = await fetch(`/advanced-strategy/api/straddle-strangle/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        const curves = data.curves || {};
        $("ss-kpis").innerHTML = Object.keys(curves).map((lbl) => {
            const pts = curves[lbl] || [];
            const last = pts[pts.length - 1];
            return `
                <div class="kpi">
                    <div class="k-lbl">${esc(lbl)}</div>
                    <div class="k-val">${last ? "₹" + last.combined_premium : "—"}</div>
                    <div class="k-sub">Decay: ${last ? fmtSignedPct(last.decay_pct) : "—"}</div>
                </div>
            `;
        }).join("");
        const meta = drawMultiLineChart($("ss-canvas"), curves, "combined_premium", $("ss-legend"));
        $("ss-summary-body").innerHTML = meta.map((m) => `
            <tr>
                <td><span class="swatch" style="background:${m.color};"></span><strong>${esc(m.name)}</strong></td>
                <td>₹${m.first.toFixed(2)}</td>
                <td><strong>₹${m.last.toFixed(2)}</strong></td>
                <td class="${m.chg >= 0 ? "pos" : "neg"}">${fmtINR(m.chg)}</td>
                <td>${fmtSignedPct(m.chgPct)}</td>
                <td>₹${m.low.toFixed(2)} / ₹${m.high.toFixed(2)}</td>
            </tr>
        `).join("");
        loadStraddlePeriodReport();
    }

    // ---------------------------------------------------------------------
    // Intraday IV Charts + Rising-IV 0.60-0.70Δ Option Buyer Popup & 3-Min Beep
    // ---------------------------------------------------------------------
    let IV_AUDIO_CTX = null;
    let IV_BEEP_TIMER = null;
    let IV_BEEP_STOP_AT = 0;
    let IV_LAST_SIGNAL_KEY = "";
    let IV_LAST_DATA = null;

    function unlockIvAudio() {
        try {
            const AC = window.AudioContext || window.webkitAudioContext;
            if (!AC) return null;
            if (!IV_AUDIO_CTX) IV_AUDIO_CTX = new AC();
            if (IV_AUDIO_CTX.state === "suspended") IV_AUDIO_CTX.resume();
            return IV_AUDIO_CTX;
        } catch {
            return null;
        }
    }
    ["click", "keydown", "touchstart"].forEach((ev) => {
        document.addEventListener(ev, unlockIvAudio, { once: true, passive: true });
    });

    function playIvBeepPulse() {
        const ctx = unlockIvAudio();
        if (!ctx) return;
        try {
            const now = ctx.currentTime;
            [[880, 0.0, 0.18], [1175, 0.22, 0.22]].forEach(([freq, off, dur]) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = "triangle";
                osc.frequency.setValueAtTime(freq, now + off);
                gain.gain.setValueAtTime(0.001, now + off);
                gain.gain.exponentialRampToValueAtTime(0.24, now + off + 0.02);
                gain.gain.exponentialRampToValueAtTime(0.001, now + off + dur);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now + off);
                osc.stop(now + off + dur + 0.02);
            });
        } catch { /* ignore */ }
    }

    function stopIvBeepLoop() {
        if (IV_BEEP_TIMER) { clearInterval(IV_BEEP_TIMER); IV_BEEP_TIMER = null; }
        IV_BEEP_STOP_AT = 0;
        const sb = $("btn-iv-stop-beep");
        if (sb) sb.style.display = "none";
        const sb2 = $("btn-asb-stop-beep");
        if (sb2) sb2.style.display = "none";
        const ov = $("iv-alert-overlay");
        if (ov) ov.style.display = "none";
    }

    function startIvBeepLoop(durationSec = 180) {
        if (IV_BEEP_TIMER) clearInterval(IV_BEEP_TIMER);
        IV_BEEP_STOP_AT = Date.now() + durationSec * 1000;
        const sb = $("btn-iv-stop-beep");
        if (sb) sb.style.display = "inline-block";
        const sb2 = $("btn-asb-stop-beep");
        if (sb2) sb2.style.display = "inline-block";
        playIvBeepPulse();
        const updCountdown = () => {
            const rem = Math.max(0, Math.ceil((IV_BEEP_STOP_AT - Date.now()) / 1000));
            const cd = $("iv-beep-countdown");
            if (cd) cd.textContent = `Beep Active: ${Math.floor(rem / 60)}:${String(rem % 60).padStart(2, "0")}`;
            if (rem <= 0) {
                stopIvBeepLoop();
                return false;
            }
            return true;
        };
        updCountdown();
        IV_BEEP_TIMER = setInterval(() => {
            if (updCountdown()) playIvBeepPulse();
        }, 2200);
    }

    function showIvAlertPopup(sig, isTest = false) {
        const leg = sig && sig.recommended_leg;
        const ov = $("iv-alert-overlay");
        if (!ov) return;
        $("iv-modal-title").textContent = isTest
            ? `⚡ [TEST] ${sig ? sig.action_title : "RISING IV OPTION BUY ALERT"}`
            : `⚡ RISING IV BUY ALERT: ${sig ? sig.action_title : ""}`;
        $("iv-modal-body").innerHTML = leg ? `
            <div style="font-size:18px; font-weight:800; margin-bottom:10px; color:var(--iq-pos, #4ade80);">${esc(sig.action_title)}</div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px;">
                <div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Option LTP / Delta</div><div class="k-val" style="font-size:15px;">₹${leg.ltp} · Δ ${leg.delta >= 0 ? "+" : ""}${leg.delta}</div></div>
                <div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Strike IV / ATM IV</div><div class="k-val" style="font-size:15px;">${leg.iv_pct}% / ${sig.latest_atm_iv}%</div></div>
                <div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Suggested SL (-30%)</div><div class="k-val neg" style="font-size:15px;">₹${sig.suggested_sl_ltp}</div></div>
                <div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Suggested Target (+60%)</div><div class="k-val pos" style="font-size:15px;">₹${sig.suggested_target_ltp}</div></div>
            </div>
            <div><strong>IV State:</strong> ${esc(sig.iv_state)} (${sig.iv_chg_recent >= 0 ? "+" : ""}${sig.iv_chg_recent}% recent)</div>
            <div><strong>Direction:</strong> ${esc(sig.direction)} &mdash; ${esc(sig.direction_reason)}</div>
            <div><strong>Greeks:</strong> Theta ${leg.theta}/day · Vega ${leg.vega}/1% IV · Expiry ${esc(IV_LAST_DATA?.expiry || "")}</div>
            <div class="muted" style="margin-top:8px;">Manual Paper / Fyers Execution Only — Click "Stop Beep &amp; Acknowledge" to silence the 3-minute alarm.</div>
        ` : `<p>No active option strike data loaded yet. Refresh IV Charts first.</p>`;
        ov.style.display = "flex";
        startIvBeepLoop(180);
    }

    function drawIvSmileChart(canvas, smileRows, legendEl) {
        if (!canvas) return;
        const rows = (smileRows || []).filter((r) => r.ce_iv != null || r.pe_iv != null);
        if (rows.length < 2) { drawEmptyCanvas(canvas, "Not enough strike IV points for smile curve."); return; }
        const series = {
            "Call IV (%)": rows.filter((r) => r.ce_iv != null).map((r) => ({ time_ist: String(Math.round(r.strike)), iv_pct: r.ce_iv })),
            "Put IV (%)": rows.filter((r) => r.pe_iv != null).map((r) => ({ time_ist: String(Math.round(r.strike)), iv_pct: r.pe_iv })),
        };
        drawMultiLineChart(canvas, series, "iv_pct", legendEl);
    }

    async function loadIntradayIvCharts(isPoll = false) {
        const qs = new URLSearchParams({
            symbol: STATE.symbol,
            expiry: STATE.expiry,
            days: $("iv-days").value || "3",
            custom_strike: $("iv-custom-strike").value || "",
            min_iv_rise: $("iv-min-rise").value || "0.40",
            max_iv_cap: $("iv-max-cap").value || "24",
            delta_min: $("iv-dmin").value || "0.60",
            delta_max: $("iv-dmax").value || "0.70",
        });
        const data = await safeFetchJson(`/advanced-strategy/api/iv-charts/?${qs}`);
        if (!data || data.status !== "ok") return;
        IV_LAST_DATA = data;

        // Populate custom strike dropdown while keeping current choice
        const cSel = $("iv-custom-strike");
        if (cSel && data.available_strikes && data.available_strikes.length) {
            const cur = cSel.value;
            cSel.innerHTML = `<option value="">+ Overlay Custom Strike (Optional)</option>` + data.available_strikes.map((k) => {
                const lbl = Math.abs(k - data.atm_strike) < 1e-6 ? `${Math.round(k)} (ATM)` : `${Math.round(k)}`;
                return `<option value="${k}" ${String(k) === cur ? "selected" : ""}>${lbl}</option>`;
            }).join("");
        }

        const sig = data.alert_signal || {};
        const tCe = data.target_ce;
        const tPe = data.target_pe;
        const ban = $("iv-alert-banner");
        if (ban) {
            ban.innerHTML = `<strong>${sig.trigger_active ? "⚡ LIVE RISING-IV BUY SIGNAL ACTIVE:" : "IV Scanner Status:"}</strong> ${esc(sig.reason || "")} ${sig.recommended_leg ? `| <strong>Focus Strike: ${esc(sig.action_title)} @ ₹${sig.recommended_leg.ltp}</strong>` : ""}`;
        }

        $("iv-kpis").innerHTML = `
            <div class="kpi">
                <div class="k-lbl">ATM Avg IV (${Math.round(data.atm_strike)})</div>
                <div class="k-val">${sig.latest_atm_iv ?? "—"}%</div>
                <div class="k-sub">Recent: <strong class="${(sig.iv_chg_recent||0)>=0?'pos':'neg'}">${(sig.iv_chg_recent||0)>=0?'+':''}${sig.iv_chg_recent ?? 0}%</strong> · Day Range: ${sig.today_iv_low ?? "—"}–${sig.today_iv_high ?? "—"}%</div>
            </div>
            <div class="kpi">
                <div class="k-lbl">Intraday IV State</div>
                <div class="k-val" style="font-size:15px;">${esc(sig.iv_state || "—")}</div>
                <div class="k-sub">Cap: ${sig.iv_below_cap ? "✅ Below Max IV Cap" : "⚠️ Above Max IV Cap"} (${sig.max_iv_cap}%)</div>
            </div>
            <div class="kpi">
                <div class="k-lbl">Live Trend Direction</div>
                <div class="k-val ${sig.direction==='BULLISH'?'pos':(sig.direction==='BEARISH'?'neg':'')}" style="font-size:16px;">${esc(sig.direction || "NEUTRAL")}</div>
                <div class="k-sub">${esc(sig.direction_reason || "")}</div>
            </div>
            <div class="kpi">
                <div class="k-lbl">Auto 0.60–0.70Δ Call (Bullish)</div>
                <div class="k-val" style="font-size:15px;">${tCe ? `${Math.round(tCe.strike)} CE · ₹${tCe.ltp}` : "—"}</div>
                <div class="k-sub">${tCe ? `Δ +${tCe.delta} · IV ${tCe.iv_pct}% · Θ ${tCe.theta}/d` : "—"}</div>
            </div>
            <div class="kpi">
                <div class="k-lbl">Auto 0.60–0.70Δ Put (Bearish)</div>
                <div class="k-val" style="font-size:15px;">${tPe ? `${Math.round(tPe.strike)} PE · ₹${tPe.ltp}` : "—"}</div>
                <div class="k-sub">${tPe ? `Δ ${tPe.delta} · IV ${tPe.iv_pct}% · Θ ${tPe.theta}/d` : "—"}</div>
            </div>
        `;

        drawMultiLineChart($("iv-line-canvas"), data.curves || {}, "iv_pct", $("iv-line-legend"));
        drawIvSmileChart($("iv-smile-canvas"), data.smile || [], $("iv-smile-legend"));

        const dMin = Number($("iv-dmin").value || 0.60);
        const dMax = Number($("iv-dmax").value || 0.70);
        $("iv-smile-body").innerHTML = (data.smile || []).map((r) => {
            const ceHit = r.ce_delta != null && Math.abs(r.ce_delta) >= dMin && Math.abs(r.ce_delta) <= dMax;
            const peHit = r.pe_delta != null && Math.abs(r.pe_delta) >= dMin && Math.abs(r.pe_delta) <= dMax;
            return `
                <tr class="${r.is_atm ? "atm-row" : ""}">
                    <td><strong>${Math.round(r.strike)}${r.is_atm ? " (ATM)" : ""}</strong></td>
                    <td>${r.ce_iv != null ? r.ce_iv + "%" : "—"}</td>
                    <td class="${ceHit ? "pos" : ""}">${r.ce_delta != null ? (ceHit ? `★ +${r.ce_delta}` : `+${r.ce_delta}`) : "—"}</td>
                    <td>${r.ce_ltp != null ? "₹" + r.ce_ltp : "—"}</td>
                    <td>${r.pe_iv != null ? r.pe_iv + "%" : "—"}</td>
                    <td class="${peHit ? "neg" : ""}">${r.pe_delta != null ? (peHit ? `★ ${r.pe_delta}` : r.pe_delta) : "—"}</td>
                    <td>${r.pe_ltp != null ? "₹" + r.pe_ltp : "—"}</td>
                    <td>
                        ${ceHit ? `<button type="button" class="teal xs iv-load-leg" data-k="${r.strike}" data-opt="CE">Buy CE</button>` : ""}
                        ${peHit ? `<button type="button" class="danger xs iv-load-leg" data-k="${r.strike}" data-opt="PE">Buy PE</button>` : ""}
                    </td>
                </tr>
            `;
        }).join("") || `<tr><td colspan="8" class="muted">No strike IV rows available.</td></tr>`;

        $("iv-smile-body").querySelectorAll(".iv-load-leg").forEach((btn) => {
            btn.addEventListener("click", () => {
                STATE.legs = [makeLegFromChain(btn.dataset.k, btn.dataset.opt, "BUY", 1, true)];
                switchTab("tab-builder");
                evaluateBuilder();
                toast(`Loaded BUY ${Math.round(btn.dataset.k)} ${btn.dataset.opt} into Strategy Builder!`);
            });
        });

        // Fire Popup + 3-Min Auto Beep if Rising-IV trigger is active and not yet acknowledged for this snapshot
        if (sig.trigger_active && $("iv-alert-enable").checked && sig.signal_key !== IV_LAST_SIGNAL_KEY) {
            IV_LAST_SIGNAL_KEY = sig.signal_key;
            showIvAlertPopup(sig, false);
        } else if (!isPoll && sig.trigger_active) {
            toast(`⚡ Rising IV Alert Active: ${sig.action_title}`);
        }
    }

    async function loadStraddlePeriodReport() {
        const monthVal = $("ss-month-filter").value || "ALL";
        const stratVal = $("ss-strat-filter").value || "ALL";
        $("lnk-ss-csv").href = `/advanced-strategy/api/straddle-monthly/export.csv?symbol=${encodeURIComponent(STATE.symbol)}`;
        const qs = new URLSearchParams({ symbol: STATE.symbol, month: monthVal, strategy: stratVal });
        const data = await safeFetchJson(`/advanced-strategy/api/straddle-monthly/?${qs}`);
        if (!data || data.status !== "ok") return;
        renderStraddlePeriodReport(data);
    }

    function renderStraddlePeriodReport(data) {
        // Populate months dropdown while keeping current selection
        const mSel = $("ss-month-filter");
        const curM = mSel.value || "ALL";
        const months = data.months_available || [];
        mSel.innerHTML = `<option value="ALL">All Months</option>` + months.map((m) => `<option value="${esc(m)}" ${m === curM ? "selected" : ""}>${esc(m)}</option>`).join("");

        // Overall KPIs per strategy
        const ov = data.overall_by_strategy || [];
        $("ss-overall-kpis").innerHTML = ov.length ? ov.map((o) => `
            <div class="kpi">
                <div class="k-lbl">${esc(o.strategy_label)} (${o.days}d | Win ${o.win_rate_pct}%)</div>
                <div class="k-val ${o.total_net_inr >= 0 ? "pos" : "neg"}">${fmtINR(o.total_net_inr)} <span class="muted">Net</span></div>
                <div class="k-sub">Gross: ${fmtINR(o.total_gross_inr)} | Avg Decay: ${fmtSignedPct(o.avg_decay_pct)}</div>
            </div>
        `).join("") : `<div class="muted">Click "Sync Daily Decay" to compute historical seller earnings.</div>`;

        // Month-Wise table
        const mRows = data.monthly || [];
        $("ss-monthly-body").innerHTML = mRows.length ? mRows.map((r) => `
            <tr>
                <td><strong>${esc(r.trade_month)}</strong></td>
                <td><strong>${esc(r.strategy_label)}</strong></td>
                <td>${r.trading_days}</td>
                <td>${r.win_rate_pct}% (${r.win_days}/${r.trading_days})</td>
                <td>${fmtSignedPct(r.avg_decay_pct)}</td>
                <td class="${r.monthly_gross_inr >= 0 ? "pos" : "neg"}">${fmtINR(r.monthly_gross_inr)}</td>
                <td class="muted">₹${r.monthly_cost_inr.toLocaleString("en-IN")}</td>
                <td class="${r.monthly_net_inr >= 0 ? "pos" : "neg"}"><strong>${fmtINR(r.monthly_net_inr)}</strong></td>
                <td><span class="pos">${fmtINR(r.best_day_inr)}</span> / <span class="neg">${fmtINR(r.worst_day_inr)}</span></td>
                <td class="neg">${fmtINR(r.worst_intraday_dd_inr)}</td>
            </tr>
        `).join("") : `<tr><td colspan="10" class="muted">No monthly records yet.</td></tr>`;

        // Week-Wise table
        const wRows = data.weekly || [];
        $("ss-weekly-body").innerHTML = wRows.length ? wRows.map((r) => `
            <tr>
                <td><strong>${esc(r.week_label)}</strong></td>
                <td><strong>${esc(r.strategy_label)}</strong></td>
                <td>${r.trading_days}</td>
                <td>${r.win_rate_pct}% (${r.win_days}/${r.trading_days})</td>
                <td>${fmtSignedPct(r.avg_decay_pct)}</td>
                <td class="${r.weekly_gross_inr >= 0 ? "pos" : "neg"}">${fmtINR(r.weekly_gross_inr)}</td>
                <td class="muted">₹${r.weekly_cost_inr.toLocaleString("en-IN")}</td>
                <td class="${r.weekly_net_inr >= 0 ? "pos" : "neg"}"><strong>${fmtINR(r.weekly_net_inr)}</strong></td>
                <td><span class="pos">${fmtINR(r.best_day_inr)}</span> / <span class="neg">${fmtINR(r.worst_day_inr)}</span></td>
                <td class="neg">${fmtINR(r.worst_intraday_dd_inr)}</td>
            </tr>
        `).join("") : `<tr><td colspan="10" class="muted">No weekly records yet.</td></tr>`;

        // Day-by-Day table
        const dRows = data.daily || [];
        $("ss-daily-body").innerHTML = dRows.length ? dRows.map((r) => `
            <tr>
                <td><strong>${esc(r.trade_date)}</strong></td>
                <td>${esc(r.strategy_label)}</td>
                <td>${r.ce_strike}CE / ${r.pe_strike}PE</td>
                <td class="muted">${esc(r.open_time_ist)}–${esc(r.close_time_ist)} (${r.snapshot_count})</td>
                <td>₹${r.open_combined} → ₹${r.close_combined}</td>
                <td>${fmtSignedPct(r.decay_pct)}</td>
                <td class="${r.seller_gross_inr_1lot >= 0 ? "pos" : "neg"}">${fmtINR(r.seller_gross_inr_1lot)}</td>
                <td class="${r.seller_net_inr_1lot >= 0 ? "pos" : "neg"}"><strong>${fmtINR(r.seller_net_inr_1lot)}</strong></td>
                <td class="neg">${fmtINR(r.max_adverse_inr_1lot)}</td>
            </tr>
        `).join("") : `<tr><td colspan="9" class="muted">No daily records yet.</td></tr>`;
    }

    // ---------------------------------------------------------------------
    // Stocks Data, Heat Map (with Delivery %), Watchlist, Screener, Technicals
    // ---------------------------------------------------------------------

    async function loadStocksOverview() {
        const resp = await fetch("/advanced-strategy/api/stocks-overview/");
        const data = await resp.json();
        if (data.status !== "ok") return;
        STATE.stocksData = data.rows || [];
        renderHeatMap();
        renderStocksTable();
        renderWatchlist();
    }

    function heatColor(metric, val) {
        const n = Number(val || 0);
        if (metric === "pcr_oi") {
            if (n >= 1.1) return "#15803d";
            if (n <= 0.75) return "#b91c1c";
            return "#334155";
        }
        if (metric === "delivery_pct") {
            if (n >= 55) return "#15803d";
            if (n >= 40) return "#1d4ed8";
            if (n > 0) return "#475569";
            return "#1e293b";
        }
        if (metric === "atm_iv_pct") {
            return n >= 25 ? "#b45309" : (n >= 18 ? "#1d4ed8" : "#1e3a5f");
        }
        if (n >= 1.5) return "#166534";
        if (n > 0) return "#15803d";
        if (n <= -1.5) return "#991b1b";
        if (n < 0) return "#b91c1c";
        return "#334155";
    }

    function renderHeatMap() {
        const rows = STATE.stocksData || [];
        const metric = $("heatmap-metric").value;
        $("heatmap-grid").innerHTML = rows.map((r) => {
            const v = r[metric];
            const disp = (v === null || v === undefined)
                ? "—"
                : (metric === "pcr_oi" ? v : `${Number(v) > 0 && metric !== "atm_iv_pct" && metric !== "delivery_pct" ? "+" : ""}${v}%`);
            return `
                <div class="heat-tile" data-sym="${esc(r.symbol)}" style="background:${heatColor(metric, v)};">
                    <div class="ht-sym">${esc(r.symbol)}</div>
                    <div class="ht-val">${disp}</div>
                    <div class="ht-sub">LTP ₹${r.ltp} | ${esc(r.fut_buildup)}</div>
                    <div class="ht-sub">Deliv ${r.delivery_pct !== null && r.delivery_pct !== undefined ? r.delivery_pct + "%" : "N/A"} | PCR ${r.pcr_oi ?? "—"}</div>
                </div>
            `;
        }).join("");
        $("heatmap-grid").querySelectorAll(".heat-tile").forEach((t) => t.addEventListener("click", () => {
            $("global-symbol").value = t.dataset.sym;
            loadGlobalChain(false);
            toast(`Switched to ${t.dataset.sym}`);
        }));
    }

    function renderStocksTable() {
        const rows = STATE.stocksData || [];
        $("stocks-table-body").innerHTML = rows.map((r) => `
            <tr>
                <td><strong>${esc(r.symbol)}</strong></td>
                <td>${r.lot_size}</td>
                <td>₹${r.ltp}</td>
                <td>${fmtSignedPct(r.price_chg_pct)}</td>
                <td>${(r.fut_oi || 0).toLocaleString("en-IN")}</td>
                <td>${fmtSignedPct(r.fut_oi_chg_pct)}</td>
                <td>${esc(r.fut_buildup)}</td>
                <td><strong>${r.delivery_pct !== null && r.delivery_pct !== undefined ? r.delivery_pct + "%" : "—"}</strong></td>
                <td>${r.atm_iv_pct ?? "—"}%</td>
                <td>${r.atm_straddle ? "₹" + r.atm_straddle : "—"}</td>
                <td>${r.pcr_oi ?? "—"}</td>
                <td>${r.max_pain ?? "—"}</td>
                <td class="neg">${r.ce_wall ?? "—"}</td>
                <td class="pos">${r.pe_wall ?? "—"}</td>
            </tr>
        `).join("");
    }

    function renderWatchlist() {
        const pins = readLS(LS_WATCH, ["BANKNIFTY", "HDFCBANK", "ICICIBANK", "SBIN"]);
        const bySym = Object.fromEntries((STATE.stocksData || []).map((r) => [r.symbol, r]));
        $("watchlist-body").innerHTML = pins.length ? pins.map((sym) => {
            const r = bySym[sym] || {};
            return `
                <tr>
                    <td><strong>${esc(sym)}</strong></td>
                    <td>${r.ltp ? "₹" + r.ltp : "—"}</td>
                    <td>${r.price_chg_pct !== undefined ? fmtSignedPct(r.price_chg_pct) : "—"}</td>
                    <td>${r.fut_oi_chg_pct !== undefined ? fmtSignedPct(r.fut_oi_chg_pct) : "—"}</td>
                    <td>${esc(r.fut_buildup || "—")}</td>
                    <td><strong>${r.delivery_pct !== null && r.delivery_pct !== undefined ? r.delivery_pct + "%" : "—"}</strong></td>
                    <td>${r.atm_iv_pct ?? "—"}%</td>
                    <td>${r.pcr_oi ?? "—"}</td>
                    <td>${r.max_pain ?? "—"}</td>
                    <td>${r.ce_wall ?? "—"} / ${r.pe_wall ?? "—"}</td>
                    <td>
                        <button type="button" class="xs wl-open" data-s="${esc(sym)}">Analyze</button>
                        <button type="button" class="danger xs wl-rm" data-s="${esc(sym)}">×</button>
                    </td>
                </tr>
            `;
        }).join("") : `<tr><td colspan="11" class="muted">Watchlist is empty.</td></tr>`;

        $("watchlist-body").querySelectorAll(".wl-open").forEach((b) => b.addEventListener("click", () => {
            $("global-symbol").value = b.dataset.s; loadGlobalChain(false); switchTab("tab-builder");
        }));
        $("watchlist-body").querySelectorAll(".wl-rm").forEach((b) => b.addEventListener("click", () => {
            writeLS(LS_WATCH, pins.filter((x) => x !== b.dataset.s)); renderWatchlist();
        }));
    }

    async function loadScreener() {
        const qs = new URLSearchParams({
            symbol: $("scr-symbol").value, option_type: $("scr-type").value,
            moneyness: $("scr-mon").value, buildup: $("scr-buildup").value,
            min_iv: $("scr-min-iv").value, max_iv: $("scr-max-iv").value,
            min_abs_delta: $("scr-min-d").value, max_abs_delta: $("scr-max-d").value,
            min_oi: $("scr-min-oi").value, sort_by: $("scr-sort").value,
        });
        const resp = await fetch(`/advanced-strategy/api/screener/?${qs}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        $("screener-body").innerHTML = (data.rows || []).map((r) => `
            <tr>
                <td><strong>${esc(r.symbol)}</strong></td>
                <td>${r.strike}</td>
                <td><span class="badge ${r.option_type === "CE" ? "b-bull" : "b-bear"}">${r.option_type}</span></td>
                <td>${r.moneyness}</td>
                <td>₹${r.ltp}</td>
                <td>${r.iv_pct}%</td>
                <td>${r.oi.toLocaleString("en-IN")}</td>
                <td>${fmtOiChg(r.oi_change, r.oi_change_pct)}</td>
                <td>${r.volume.toLocaleString("en-IN")}</td>
                <td>${r.delta ?? "—"}</td>
                <td>${r.theta ?? "—"}</td>
                <td>${esc(r.buildup)}</td>
                <td>
                    <button type="button" class="buy-btn xs scr-bsk" data-sym="${esc(r.symbol)}" data-k="${r.strike}" data-t="${r.option_type}" data-p="${r.ltp}" data-exp="${esc(r.expiry)}" data-osym="${esc(r.option_symbol)}" data-s="BUY">+B</button>
                    <button type="button" class="sell-btn xs scr-bsk" data-sym="${esc(r.symbol)}" data-k="${r.strike}" data-t="${r.option_type}" data-p="${r.ltp}" data-exp="${esc(r.expiry)}" data-osym="${esc(r.option_symbol)}" data-s="SELL">+S</button>
                </td>
            </tr>
        `).join("") || `<tr><td colspan="13" class="muted">No contracts matched filters.</td></tr>`;

        $("screener-body").querySelectorAll(".scr-bsk").forEach((b) => b.addEventListener("click", () => {
            addLegsToBasket([{
                side: b.dataset.s, strike: Number(b.dataset.k), option_type: b.dataset.t,
                price: Number(b.dataset.p), expiry: b.dataset.exp, option_symbol: b.dataset.osym, lots: 1,
            }], b.dataset.sym);
        }));
    }

    async function loadTechnicalSignals() {
        const tf = $("tech-tf").value;
        const resp = await fetch(`/advanced-strategy/api/technical-signals/?timeframe=${encodeURIComponent(tf)}`);
        const data = await resp.json();
        if (data.status !== "ok") return;
        $("tech-body").innerHTML = (data.rows || []).map((r) => {
            const rCls = r.regime === "UPTREND" ? "b-bull" : (r.regime === "DOWNTREND" ? "b-bear" : "b-neut");
            const sCls = r.score >= 2 ? "b-bull" : (r.score <= -2 ? "b-bear" : "b-neut");
            return `
                <tr>
                    <td><strong>${esc(r.symbol)}</strong><div class="muted">${esc(r.candle_time_ist)}</div></td>
                    <td>₹${r.close} <div class="muted">LTP ₹${r.live_price}</div></td>
                    <td><span class="badge ${rCls}">${esc(r.regime)}</span></td>
                    <td><span class="badge ${sCls}">${esc(r.signal_summary)} (${r.score > 0 ? "+" : ""}${r.score})</span></td>
                    <td>${r.rsi_14}</td>
                    <td>${esc(r.supertrend)}</td>
                    <td>${fmtSignedPct(r.ema9_dist_pct)}</td>
                    <td>${fmtSignedPct(r.ema_trend_dist_pct)}</td>
                    <td>${fmtSignedPct(r.ema_50_dist_pct)}</td>
                    <td>${r.atr_pct}%</td>
                    <td>${esc(r.candle_pattern)}</td>
                    <td>${esc(r.fut_buildup)}</td>
                    <td>${r.pcr_oi_percentile}%</td>
                </tr>
            `;
        }).join("");
    }

    // ---------------------------------------------------------------------
    // Official NSE Live FII / DII + Participant F&O OI + Stock Delivery %
    // ---------------------------------------------------------------------

    async function loadLiveNseFiiDii(force = false) {
        const data = await safeFetchJson(`/advanced-strategy/api/nse-fii-dii/${force ? "?force=1" : ""}`);
        if (!data || data.status !== "ok") {
            $("nse-fii-kpis").innerHTML = `<div class="kpi"><div class="k-lbl">NSE Live Feed</div><div class="k-val warn">Temporarily Unavailable</div><div class="k-sub">Use manual paste below</div></div>`;
            return;
        }

        const cashCards = (data.cash || []).map((c) => {
            const cls = c.net_value >= 0 ? "pos" : "neg";
            return `
                <div class="kpi">
                    <div class="k-lbl">${esc(c.category)} Cash (${esc(c.date)})</div>
                    <div class="k-val ${cls}">${c.net_value >= 0 ? "+" : ""}₹${c.net_value.toLocaleString("en-IN")} Cr</div>
                    <div class="k-sub">Buy ₹${c.buy_value.toLocaleString("en-IN")} | Sell ₹${c.sell_value.toLocaleString("en-IN")}</div>
                </div>
            `;
        });
        const fiiPart = (data.participants || []).find((p) => p.client_type.toUpperCase() === "FII");
        if (fiiPart) {
            cashCards.push(`
                <div class="kpi">
                    <div class="k-lbl">FII Index Futures Net (${esc(data.participant_date || "")})</div>
                    <div class="k-val ${fiiPart.fut_index_net >= 0 ? "pos" : "neg"}">${fiiPart.fut_index_net > 0 ? "+" : ""}${fiiPart.fut_index_net.toLocaleString("en-IN")}</div>
                    <div class="k-sub">Long ${fiiPart.fut_index_long.toLocaleString("en-IN")} | Short ${fiiPart.fut_index_short.toLocaleString("en-IN")}</div>
                </div>
            `);
        }
        $("nse-fii-kpis").innerHTML = cashCards.join("");

        $("nse-part-date").textContent = data.participant_date ? `(${data.participant_date})` : "";
        $("nse-part-tbody").innerHTML = (data.participants || []).map((p) => `
            <tr>
                <td><strong>${esc(p.client_type)}</strong></td>
                <td class="${p.fut_index_net >= 0 ? "pos" : "neg"}">${p.fut_index_net > 0 ? "+" : ""}${p.fut_index_net.toLocaleString("en-IN")}</td>
                <td class="${p.fut_stock_net >= 0 ? "pos" : "neg"}">${p.fut_stock_net > 0 ? "+" : ""}${p.fut_stock_net.toLocaleString("en-IN")}</td>
                <td class="${p.opt_index_call_net >= 0 ? "pos" : "neg"}">${p.opt_index_call_net > 0 ? "+" : ""}${p.opt_index_call_net.toLocaleString("en-IN")}</td>
                <td class="${p.opt_index_put_net >= 0 ? "pos" : "neg"}">${p.opt_index_put_net > 0 ? "+" : ""}${p.opt_index_put_net.toLocaleString("en-IN")}</td>
                <td class="muted">${p.total_long.toLocaleString("en-IN")} / ${p.total_short.toLocaleString("en-IN")}</td>
            </tr>
        `).join("") || `<tr><td colspan="6" class="muted">Unavailable</td></tr>`;

        $("nse-deliv-date").textContent = data.delivery_date ? `(${data.delivery_date})` : "";
        $("nse-deliv-tbody").innerHTML = (data.delivery || []).map((d) => `
            <tr>
                <td><strong>${esc(d.symbol)}</strong></td>
                <td>₹${d.close}</td>
                <td>${d.traded_qty.toLocaleString("en-IN")}</td>
                <td>${d.delivery_qty.toLocaleString("en-IN")}</td>
                <td><span class="badge ${d.delivery_pct >= 55 ? "b-bull" : (d.delivery_pct >= 40 ? "b-info" : "b-neut")}">${d.delivery_pct.toFixed(2)}%</span></td>
            </tr>
        `).join("") || `<tr><td colspan="5" class="muted">Unavailable</td></tr>`;
    }

    function renderManualFiiDii() {
        const rows = readLS(LS_FIIDII, []);
        $("fii-tbody").innerHTML = rows.length ? rows.map((r) => `
            <tr>
                <td><strong>${esc(r.date)}</strong></td>
                <td class="${r.fii_cash >= 0 ? "pos" : "neg"}">${r.fii_cash}</td>
                <td class="${r.dii_cash >= 0 ? "pos" : "neg"}">${r.dii_cash}</td>
                <td class="${r.fii_fut >= 0 ? "pos" : "neg"}">${r.fii_fut}</td>
                <td class="${r.fii_opt >= 0 ? "pos" : "neg"}">${r.fii_opt}</td>
                <td class="${(r.fii_cash + r.dii_cash) >= 0 ? "pos" : "neg"}">${(r.fii_cash + r.dii_cash).toFixed(2)}</td>
            </tr>
        `).join("") : `<tr><td colspan="6" class="muted">No manual FII/DII history saved yet.</td></tr>`;

        const rev = [...rows].reverse();
        drawGroupedBars(
            $("fii-canvas"),
            rev.map((r) => r.date.slice(5)),
            rev.map((r) => r.fii_cash),
            rev.map((r) => r.dii_cash),
            "#38bdf8",
            "#22c55e",
            -1,
            "FII Cash (Cr)",
            "DII Cash (Cr)"
        );
    }

    // ---------------------------------------------------------------------
    // Tab Switching & Event Wiring
    // ---------------------------------------------------------------------

    function switchTab(tabId) {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === tabId));
        loadActiveTabData(tabId);
    }

    // ---------------------------------------------------------------------
    // Automated ±1σ SD Breakout + 0.65Δ + KAMA Paper Bot (3-Min Beep on ALL Events!)
    // ---------------------------------------------------------------------
    let ASB_LAST_DATA = null;
    let ASB_LAST_EVENT_KEY = "";
    let ASB_LAST_PREALERT_KEY = "";

    function showAutoBotPopup(ev, isTest = false) {
        const ov = $("iv-alert-overlay");
        if (!ov) return;
        $("iv-modal-title").textContent = isTest ? `🤖 [TEST] ${ev.title}` : ev.title;
        const isExit = String(ev.event_type || "").startsWith("AUTO_EXIT");
        const pnlRow = isExit
            ? `<div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Closed P&amp;L</div><div class="k-val ${(ev.pnl_inr||0)>=0?'pos':'neg'}" style="font-size:16px;">${(ev.pnl_inr||0)>=0?'+':''}₹${Number(ev.pnl_inr||0).toLocaleString("en-IN")} (${(ev.pnl_pct||0)>=0?'+':''}${ev.pnl_pct}%)</div></div>`
            : `<div class="kpi" style="padding:8px 10px;"><div class="k-lbl">SL / Target Rules</div><div class="k-val" style="font-size:14px;">SL -${ev.sl_pct ?? 20}% · TG +${ev.target_pct ?? 95}% · KAMA ON</div></div>`;
        $("iv-modal-body").innerHTML = `
            <div style="font-size:17px; font-weight:800; margin-bottom:10px; color:${isExit ? 'var(--iq-warn, #fbbf24)' : 'var(--iq-pos, #4ade80)'};">${esc(ev.summary)}</div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px;">
                <div class="kpi" style="padding:8px 10px;"><div class="k-lbl">Contract &amp; Price</div><div class="k-val" style="font-size:14px;">${esc(ev.contract_symbol || "")} @ ₹${ev.exit_price ?? ev.entry_price ?? "—"}</div></div>
                ${pnlRow}
            </div>
            <div><strong>Trigger / Condition:</strong> ${esc(ev.reason || ev.summary)}</div>
            <div><strong>Live Spot / 5m KAMA:</strong> ₹${ev.spot ?? "—"} / ₹${ev.kama ?? "—"}</div>
            <div class="muted" style="margin-top:8px;">Logged automatically in your Live Paper Portfolio (SQLite). Sound alarm beeps for 3 minutes until you click <strong>Stop Beep &amp; Acknowledge</strong>!</div>
        `;
        ov.style.display = "flex";
        startIvBeepLoop(180);
    }

    function renderAutoSd1Bot(d) {
        if (!d || d.status !== "ok") return;
        ASB_LAST_DATA = d;
        const cfg = d.config || {};
        const lv = d.live || {};
        const st = d.bot_stats || {};

        // Sync inputs (without disrupting user typing while focused)
        const syncVal = (id, val) => { const el = $(id); if (el && document.activeElement !== el && val != null) el.value = val; };
        syncVal("asb-lots", cfg.lots);
        syncVal("asb-maxcap", cfg.max_trade_capital_inr);
        syncVal("asb-start", cfg.entry_start);
        syncVal("asb-exit", cfg.exit_time);
        syncVal("asb-delta", cfg.target_delta);
        syncVal("asb-sl", cfg.sl_pct);
        syncVal("asb-tg", cfg.target_pct);
        syncVal("asb-maxiv", cfg.max_iv_pct);
        syncVal("asb-ivrise", cfg.min_iv_rise);
        syncVal("asb-minadx", cfg.min_adx);
        if ($("asb-kama") && document.activeElement !== $("asb-kama")) $("asb-kama").checked = !!cfg.use_kama_exit;

        if ($("asb-active-name")) $("asb-active-name").textContent = cfg.strategy_name || "Auto Option Strategy";
        const ivBadge = $("asb-iv-src-badge");
        if (ivBadge) {
            const isLive = lv.iv_data_source === "FYERS_LIVE_60S";
            ivBadge.textContent = isLive ? "LIVE 60S FYERS IV" : "DB SNAPSHOT IV";
            ivBadge.className = `badge ${isLive ? "b-pos" : "b-info"}`;
        }

        // Populate Strategy Playbook Dropdown & Description Card
        const pb = d.playbook || [];
        const pbSel = $("asb-playbook-select");
        if (pbSel && pb.length) {
            pbSel.innerHTML = pb.map((p) => `<option value="${esc(p.code)}" ${p.code === cfg.strategy_code ? "selected" : ""}>${esc(p.name)}</option>`).join("");
        }
        const apb = d.active_playbook || pb.find((p) => p.code === cfg.strategy_code);
        if ($("asb-playbook-desc")) {
            if (apb) {
                $("asb-playbook-desc").innerHTML = `
                    <div><strong>What It Does:</strong> ${esc(apb.description)}</div>
                    ${apb.when_to_use ? `<div><strong>When To Use:</strong> ${esc(apb.when_to_use)}</div>` : ""}
                    ${apb.backtest_summary ? `<div class="pos" style="margin-top:2px;"><strong>Verified Stats:</strong> ${esc(apb.backtest_summary)}</div>` : ""}
                `;
            } else {
                $("asb-playbook-desc").textContent = `Custom active strategy: ${cfg.strategy_name || cfg.entry_filter} (${cfg.entry_start}–${cfg.exit_time} IST · Δ=${cfg.target_delta} · SL -${cfg.sl_pct}% / TG +${cfg.target_pct}%).`;
            }
        }
        if ($("asb-playbook-tbody")) {
            $("asb-playbook-tbody").innerHTML = pb.map((p) => {
                const isAct = p.code === cfg.strategy_code;
                return `
                    <tr>
                        <td>
                            <strong>${esc(p.name)}</strong> ${isAct ? `<span class="badge b-pos">ACTIVE</span>` : ""}
                            <div class="muted" style="margin-top:2px;">${esc(p.description)}</div>
                        </td>
                        <td class="muted">${esc(p.entry_start)}→${esc(p.exit_time)} · ${esc(p.entry_filter)} · Δ${p.target_delta} · IV≤${p.max_iv_pct}% · SL${p.sl_pct}%/TG${p.target_pct}%${p.use_kama_exit ? " · KAMA" : ""}</td>
                        <td class="${(p.est_cagr_pct||0)>=20?'pos':''}"><strong>${p.est_cagr_pct != null ? (p.est_cagr_pct>=0?'+':'') + p.est_cagr_pct + '%' : '—'}</strong></td>
                        <td class="neg">${p.max_dd_pct != null ? '-' + Number(p.max_dd_pct).toFixed(2) + '%' : '—'}</td>
                        <td>${p.win_rate_pct != null ? p.win_rate_pct + '%' : '—'} / PF ${p.profit_factor ?? '—'}</td>
                        <td style="white-space:nowrap;">
                            <button type="button" class="teal xs asb-pb-use" data-code="${esc(p.code)}">${isAct ? "Reload" : "Activate"}</button>
                            ${p.is_builtin ? "" : `<button type="button" class="danger xs asb-pb-del" data-id="${p.id}">Del</button>`}
                        </td>
                    </tr>
                `;
            }).join("") || `<tr><td colspan="6" class="muted">No saved Playbook strategies yet.</td></tr>`;
            $("asb-playbook-tbody").querySelectorAll(".asb-pb-use").forEach((b) => {
                b.addEventListener("click", () => activatePlaybookStrategy(b.dataset.code));
            });
            $("asb-playbook-tbody").querySelectorAll(".asb-pb-del").forEach((b) => {
                b.addEventListener("click", () => deletePlaybookStrategy(Number(b.dataset.id)));
            });
        }

        const tBtn = $("btn-asb-toggle");
        if (tBtn) {
            tBtn.textContent = cfg.enabled ? "Pause Auto Paper Bot" : "Enable Auto Paper Bot";
            tBtn.className = cfg.enabled ? "danger xs" : "teal xs";
        }
        if (d.telegram) renderTelegramSettings(d.telegram);
        const badge = $("asb-status-badge");
        if (badge) {
            badge.textContent = d.bot_status || (cfg.enabled ? "ARMED" : "PAUSED");
            badge.className = `badge ${String(d.bot_status || "").includes("OPEN") ? "b-pos" : (cfg.enabled ? "b-warn" : "b-info")}`;
        }
        if ($("asb-status-detail")) $("asb-status-detail").textContent = d.status_detail || "";

        const ceTxt = lv.target_ce ? `${Math.round(lv.target_ce.strike)}CE (Δ+${lv.target_ce.delta} @ ₹${lv.target_ce.ltp})` : "—";
        const peTxt = lv.target_pe ? `${Math.round(lv.target_pe.strike)}PE (Δ${lv.target_pe.delta} @ ₹${lv.target_pe.ltp})` : "—";
        const ivChg = lv.iv_chg_30m != null ? `${lv.iv_chg_30m >= 0 ? "+" : ""}${lv.iv_chg_30m}%` : "—";
        if ($("asb-live-strip")) {
            $("asb-live-strip").innerHTML = `
                <span><strong>Spot:</strong> ₹${lv.spot ? Number(lv.spot).toLocaleString("en-IN") : "—"}</span>
                <span><strong>ATM IV / Δ30m:</strong> <strong>${lv.atm_iv_pct ?? "—"}%</strong> (<span class="${(lv.iv_chg_30m||0)>=0?'pos':'neg'}">${ivChg}</span>)</span>
                <span><strong>Trend:</strong> <strong>ST ${esc(lv.supertrend || "—")}</strong> · ADX ${lv.adx ?? "—"} · RSI ${lv.rsi ?? "—"}</span>
                <span><strong>Ready CE:</strong> <span class="pos">${esc(ceTxt)}</span></span>
                <span><strong>Ready PE:</strong> <span class="neg">${esc(peTxt)}</span></span>
                <span><strong>±1&sigma; / KAMA:</strong> ₹${lv.sd1_low ? Number(lv.sd1_low).toLocaleString("en-IN") : "—"}–₹${lv.sd1_high ? Number(lv.sd1_high).toLocaleString("en-IN") : "—"} / ₹${lv.kama ? Number(lv.kama).toLocaleString("en-IN") : "—"}</span>
                <span><strong>1-Month Bot Record:</strong> <strong>${st.total_trades ?? 0}</strong> trades (${st.wins ?? 0}W/${st.losses ?? 0}L, WR ${st.win_rate_pct ?? 0}%) · Net <strong class="${(st.total_pnl_inr||0)>=0?'pos':'neg'}">${(st.total_pnl_inr||0)>=0?'+':''}₹${Number(st.total_pnl_inr||0).toLocaleString("en-IN")}</strong></span>
            `;
        }

        // Fire 3-Min Sound Beep + Popup on EVERY Auto-Entry / Auto-Exit event!
        if (d.event && d.event.event_key && d.event.event_key !== ASB_LAST_EVENT_KEY) {
            ASB_LAST_EVENT_KEY = d.event.event_key;
            showAutoBotPopup(d.event, false);
            loadPaperPortfolio(false);
        } else if (cfg.enabled && String(d.bot_status || "").startsWith("APPROACHING")) {
            // Also ring 3-Min Sound Beep when spot approaches ±1σ breakout level!
            const pKey = `${d.bot_status}:${(lv.time_ist || "").slice(0, 10)}`;
            if (pKey !== ASB_LAST_PREALERT_KEY) {
                ASB_LAST_PREALERT_KEY = pKey;
                showAutoBotPopup({
                    event_type: "APPROACHING_SD1",
                    title: `⚠️ ${d.bot_status} ALERT`,
                    summary: d.status_detail,
                    reason: "Price is within 0.15% of today's ±1σ Breakout level — Auto Paper Bot is armed to enter on break!",
                    contract_symbol: d.bot_status.includes("+1σ") ? (lv.target_ce?.contract_symbol || "BANKNIFTY CE") : (lv.target_pe?.contract_symbol || "BANKNIFTY PE"),
                    entry_price: d.bot_status.includes("+1σ") ? lv.target_ce?.ltp : lv.target_pe?.ltp,
                    sl_pct: cfg.sl_pct,
                    target_pct: cfg.target_pct,
                    spot: lv.spot,
                    kama: lv.kama,
                }, false);
            }
        }
    }

    async function loadAutoSd1Bot() {
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/auto-sd1/");
        if (data && data.status === "ok") renderAutoSd1Bot(data);
    }

    async function saveAutoSd1BotConfig(overrides = {}) {
        const payload = {
            lots: Number($("asb-lots").value || 1),
            max_trade_capital_inr: Number($("asb-maxcap").value || 50000),
            entry_start: ($("asb-start").value || "11:00").trim(),
            exit_time: ($("asb-exit").value || "15:25").trim(),
            target_delta: Number($("asb-delta").value || 0.50),
            sl_pct: Number($("asb-sl").value || 25),
            target_pct: Number($("asb-tg").value || 40),
            max_iv_pct: Number($("asb-maxiv").value || 18),
            min_iv_rise: Number($("asb-ivrise").value || 0.40),
            min_adx: Number($("asb-minadx").value || 20),
            use_kama_exit: $("asb-kama").checked,
            ...overrides,
        };
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/auto-sd1/config/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify(payload),
        });
        if (data && data.status === "ok") {
            renderAutoSd1Bot(data);
            toast(data.config.enabled ? `Auto Paper Bot ENABLED (${data.config.strategy_name})!` : "Auto Paper Bot settings saved.");
        }
    }

    async function activatePlaybookStrategy(codeOrId) {
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/playbook/activate/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ code: codeOrId }),
        });
        if (data && data.status === "ok") {
            renderAutoSd1Bot(data);
            toast(`Loaded Playbook Strategy: ${data.config.strategy_name}`);
        }
    }

    async function deletePlaybookStrategy(id) {
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/playbook/delete/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ id }),
        });
        if (data && data.status === "ok") {
            loadAutoSd1Bot();
            toast("Deleted custom Playbook strategy.");
        }
    }

    // ---------------------------------------------------------------------
    // Capital Ledger (Deposits / Withdrawals) & Live XIRR Calculator
    // ---------------------------------------------------------------------
    function renderCapitalXirr(cx) {
        if (!cx) return;
        const fmtRs = (v) => `₹${Number(v || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
        const fmtP = (v) => v == null ? "—" : `<span class="${Number(v) >= 0 ? "pos" : "neg"}">${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%</span>`;
        if ($("pp-xirr-note")) $("pp-xirr-note").textContent = cx.xirr_note || "";
        if ($("pp-xirr-kpis")) {
            $("pp-xirr-kpis").innerHTML = `
                <div class="kpi" style="padding:9px 11px;">
                    <div class="k-lbl">Net Capital Invested</div>
                    <div class="k-val" style="font-size:17px;">${fmtRs(cx.net_invested_inr)}</div>
                    <div class="k-sub">Dep: ${fmtRs(cx.total_deposited_inr)} · Wdr: ${fmtRs(cx.total_withdrawn_inr)}</div>
                </div>
                <div class="kpi" style="padding:9px 11px;">
                    <div class="k-lbl">Current Account Equity</div>
                    <div class="k-val" style="font-size:17px;">${fmtRs(cx.current_equity_inr)}</div>
                    <div class="k-sub">Net Cap + Live P&amp;L (<span class="${(cx.total_pnl_inr||0)>=0?'pos':'neg'}">${(cx.total_pnl_inr||0)>=0?'+':''}${fmtRs(cx.total_pnl_inr)}</span>)</div>
                </div>
                <div class="kpi" style="padding:9px 11px;">
                    <div class="k-lbl">Simple Return %</div>
                    <div class="k-val" style="font-size:17px;">${fmtP(cx.simple_return_pct)}</div>
                    <div class="k-sub">Total P&amp;L &divide; Net Contributed Capital</div>
                </div>
                <div class="kpi" style="padding:9px 11px;" title="True cashflow-weighted annualized return (exact Excel =XIRR formula) accounting for every deposit & withdrawal date!">
                    <div class="k-lbl">Live Annualized XIRR %</div>
                    <div class="k-val" style="font-size:18px;">${fmtP(cx.xirr_pct)}</div>
                    <div class="k-sub">${cx.days_active || 0} calendar day(s) active · Auto-updates every 10s</div>
                </div>
                <div class="kpi" style="padding:9px 11px;">
                    <div class="k-lbl">Compounded CAGR %</div>
                    <div class="k-val" style="font-size:17px;">${fmtP(cx.cagr_pct)}</div>
                    <div class="k-sub">${cx.days_active >= 7 ? `Annualized over ${cx.days_active}d` : "Needs ≥ 7 days active"}</div>
                </div>
            `;
        }
        const entries = cx.entries || [];
        if ($("pp-cf-tbody")) {
            $("pp-cf-tbody").innerHTML = entries.map((e) => {
                const isDep = e.tx_type === "DEPOSIT";
                const signed = isDep ? `-₹${Number(e.amount_inr).toLocaleString("en-IN")}` : `+₹${Number(e.amount_inr).toLocaleString("en-IN")}`;
                return `
                    <tr>
                        <td><strong>${esc(e.tx_date)}</strong></td>
                        <td><span class="badge ${isDep ? "b-pos" : "b-warn"}">${esc(e.tx_type)}</span></td>
                        <td><strong>₹${Number(e.amount_inr).toLocaleString("en-IN")}</strong></td>
                        <td class="muted">${signed}</td>
                        <td class="muted">${esc(e.notes || "—")}</td>
                        <td><button type="button" class="danger xs pp-cf-del" data-id="${e.id}">Delete</button></td>
                    </tr>
                `;
            }).join("") || `<tr><td colspan="6" class="muted">No deposits or withdrawals logged yet. Add your starting capital above!</td></tr>`;
            $("pp-cf-tbody").querySelectorAll(".pp-cf-del").forEach((b) => {
                b.addEventListener("click", () => deleteCapitalCashflow(Number(b.dataset.id)));
            });
        }
    }

    async function addCapitalCashflow() {
        const amt = Number($("pp-cf-amt").value || 0);
        if (amt <= 0) { toast("Enter a positive amount in ₹"); return; }
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/cashflows/add/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({
                tx_type: $("pp-cf-type").value,
                amount_inr: amt,
                tx_date: $("pp-cf-date").value || "",
                notes: $("pp-cf-notes").value || "",
            }),
        });
        if (data && data.status === "ok") {
            renderCapitalXirr(data.capital_xirr);
            $("pp-cf-notes").value = "";
            $("pp-cf-table-wrap").style.display = "block";
            toast(`Logged ${$("pp-cf-type").value} of ₹${amt.toLocaleString("en-IN")} — Live XIRR updated!`);
        }
    }

    async function deleteCapitalCashflow(id) {
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/cashflows/delete/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ id }),
        });
        if (data && data.status === "ok") {
            renderCapitalXirr(data.capital_xirr);
            toast("Removed cashflow entry & recalculated XIRR.");
        }
    }

    function renderTelegramSettings(tg) {
        if (!tg) return;
        if ($("asb-tg-chatid") && document.activeElement !== $("asb-tg-chatid")) $("asb-tg-chatid").value = tg.chat_id || "";
        if ($("asb-tg-token") && document.activeElement !== $("asb-tg-token") && tg.has_token && !$("asb-tg-token").value) {
            $("asb-tg-token").placeholder = `Saved (${tg.bot_token_masked || "***"})`;
        }
        if ($("asb-tg-enable") && document.activeElement !== $("asb-tg-enable")) $("asb-tg-enable").checked = !!tg.enabled;
        if ($("asb-tg-status")) {
            $("asb-tg-status").textContent = tg.has_token
                ? `${tg.enabled ? "✅ Enabled" : "Paused"} (${tg.source}) · Last: ${tg.last_status || "Ready"}`
                : "Not configured — get free token from @BotFather on Telegram";
        }
    }

    async function saveTelegramSettings() {
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/telegram/save/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({
                enabled: $("asb-tg-enable").checked,
                bot_token: ($("asb-tg-token").value || "").trim(),
                chat_id: ($("asb-tg-chatid").value || "").trim(),
            }),
        });
        if (data && data.status === "ok") {
            $("asb-tg-token").value = "";
            renderTelegramSettings(data.telegram);
            toast("Saved Telegram alert settings locally in SQLite!");
        }
    }

    async function testTelegramAlert() {
        toast("Sending test Telegram alert to your phone...");
        const data = await safeFetchJson("/advanced-strategy/api/paper-portfolio/telegram/test/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: "{}",
        });
        if (data && data.telegram) renderTelegramSettings(data.telegram);
        if (data && data.status === "ok") toast("✅ Test Telegram alert sent! Check your phone.");
        else toast(`⚠️ Telegram test failed: ${(data && data.result && data.result.reason) || "Check token & chat ID"}`);
    }

    function loadActiveTabData(forcedId) {
        const activeBtn = document.querySelector(".tab-btn.active");
        const tabId = forcedId || (activeBtn ? activeBtn.dataset.tab : "tab-builder");
        if (tabId === "tab-builder") { if (STATE.payoff) drawPayoffChart($("payoff-canvas"), STATE.payoff); }
        else if (tabId === "tab-paper") { updatePaperFormVisibility(); loadPaperPortfolio(false); loadAutoSd1Bot(); }
        else if (tabId === "tab-groups") { renderGroups(); }
        else if (tabId === "tab-basket") { renderBasket(); }
        else if (tabId === "tab-watchlist") { if (!STATE.stocksData) loadStocksOverview(); else renderWatchlist(); }
        else if (tabId === "tab-wizard" && !STATE.loadedTabs.has(tabId)) { STATE.loadedTabs.add(tabId); loadWizard(); }
        else if (tabId === "tab-expiry" && !STATE.loadedTabs.has(tabId)) { STATE.loadedTabs.add(tabId); loadExpiryTrades(); }
        else if (tabId === "tab-easy" && !STATE.loadedTabs.has(tabId)) { STATE.loadedTabs.add(tabId); loadWizard("bullish", "easy-results"); }
        else if (tabId === "tab-chain") { renderOptionChain(); }
        else if (tabId === "tab-oi") { loadOICharts(); }
        else if (tabId === "tab-multistrike") { loadMultistrike(); }
        else if (tabId === "tab-straddle") { loadStraddleStrangle(); }
        else if (tabId === "tab-iv-charts") { loadIntradayIvCharts(false); }
        else if (tabId === "tab-stocks") { if (!STATE.stocksData) loadStocksOverview(); else { renderHeatMap(); renderStocksTable(); } }
        else if (tabId === "tab-screener" && !STATE.loadedTabs.has(tabId)) { STATE.loadedTabs.add(tabId); loadScreener(); }
        else if (tabId === "tab-technicals" && !STATE.loadedTabs.has(tabId)) { STATE.loadedTabs.add(tabId); loadTechnicalSignals(); }
        else if (tabId === "tab-fiidii") { loadLiveNseFiiDii(false); renderManualFiiDii(); }
    }

    document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $("global-symbol").addEventListener("change", () => loadGlobalChain(false));
    $("global-expiry").addEventListener("change", () => loadGlobalChain(true));
    $("btn-global-reload").addEventListener("click", () => loadGlobalChain(true));

    $("btn-pin-symbol").addEventListener("click", () => {
        const pins = readLS(LS_WATCH, ["BANKNIFTY", "HDFCBANK", "ICICIBANK", "SBIN"]);
        if (!pins.includes(STATE.symbol)) { pins.push(STATE.symbol); writeLS(LS_WATCH, pins); toast(`Added ${STATE.symbol} to Watchlist`); }
        else { toast(`${STATE.symbol} is already in Watchlist`); }
    });

    document.querySelectorAll("#preset-row button[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
    $("btn-clear-legs").addEventListener("click", () => { STATE.legs = []; evaluateBuilder(); });
    $("btn-add-leg").addEventListener("click", () => {
        STATE.legs.push(makeLegFromChain($("new-leg-strike").value, $("new-leg-type").value, $("new-leg-side").value, Number($("new-leg-lots").value || 1), true));
        evaluateBuilder();
    });
    $("btn-deploy-paper").addEventListener("click", () => deployLegsToPaperPortfolio(STATE.legs, STATE.symbol));
    $("btn-basket-deploy-paper").addEventListener("click", () => {
        const b = readLS(LS_BASKET, []);
        deployLegsToPaperPortfolio(b, b[0] ? b[0].symbol : STATE.symbol);
    });

    // Live Paper Portfolio events
    $("pp-seg").addEventListener("change", updatePaperFormVisibility);
    $("pp-sym").addEventListener("change", () => { if ($("pp-seg").value === "OPTION") syncPaperStrikeDropdown($("pp-sym").value); });
    $("btn-pp-refresh").addEventListener("click", () => loadPaperPortfolio(true));
    $("btn-toggle-new-trade").addEventListener("click", () => $("pp-drawer-trade").classList.toggle("open"));
    $("btn-toggle-smart-exit").addEventListener("click", () => $("pp-drawer-sl").classList.toggle("open"));
    $("pp-status-filter").addEventListener("change", () => { if (STATE.ppLastData) renderGroupedPositions(STATE.ppLastData); });
    $("pp-group-by").addEventListener("change", () => { if (STATE.ppLastData) renderGroupedPositions(STATE.ppLastData); });
    $("pp-search").addEventListener("input", () => { if (STATE.ppLastData) renderGroupedPositions(STATE.ppLastData); });

    $("pp-filter-pills").querySelectorAll(".pill-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            STATE.ppSegment = btn.dataset.seg;
            $("pp-filter-pills").querySelectorAll(".pill-btn").forEach((x) => x.classList.toggle("active", x === btn));
            loadPaperPortfolio(false);
        });
    });

    $("btn-pp-open").addEventListener("click", async () => {
        const seg = $("pp-seg").value;
        const sym = $("pp-sym").value;
        const side = $("pp-side").value;
        const prod = $("pp-prod").value;
        const lots = Number($("pp-lots").value || 1);
        let contractSym = "";
        let strike = null;
        let optType = "";
        let expDate = "";

        if (seg === "OPTION") {
            strike = Number($("pp-strike").value);
            optType = $("pp-opttype").value;
            const ch = STATE.ppChainBySym[sym] || STATE.chain;
            if (ch && ch.rows) {
                const row = ch.rows.find((r) => Math.abs(r.strike - strike) < 1e-6);
                const cell = row ? row[optType] : null;
                if (cell) contractSym = cell.option_symbol;
                expDate = ch.expiry || "";
            }
        }

        const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/open/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({
                segment: seg, underlying: sym, side, product: prod, lots,
                contract_symbol: contractSym, strike, option_type: optType, expiry_date: expDate,
                entry_price: $("pp-entry").value,
                sl_price: $("pp-sl-px").value, sl_pct: $("pp-sl-pct").value,
                target_price: $("pp-tg-px").value, target_pct: $("pp-tg-pct").value,
            }),
        });
        if (out && out.status === "ok") {
            renderPaperPortfolio(out.portfolio);
            $("pp-entry").value = "";
            toast(`Opened ${side} ${seg} ${sym} paper trade (saved to SQLite DB)`);
        }
    });

    $("btn-pp-save-settings").addEventListener("click", async () => {
        const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/settings/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({
                sl_target_mode: $("pp-sl-mode").value,
                combined_scope: $("pp-comb-scope").value,
                combined_sl_inr: $("pp-comb-sl-inr").value,
                combined_sl_pct: $("pp-comb-sl-pct").value,
                combined_target_inr: $("pp-comb-tg-inr").value,
                combined_target_pct: $("pp-comb-tg-pct").value,
            }),
        });
        if (out && out.status === "ok") { renderPaperPortfolio(out.portfolio); toast("Saved Smart Exit SL & Target rules"); }
    });

    $("btn-pp-clear-comb").addEventListener("click", async () => {
        const out = await safeFetchJson("/advanced-strategy/api/paper-portfolio/settings/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ sl_target_mode: $("pp-sl-mode").value, clear_combined: true }),
        });
        if (out && out.status === "ok") { renderPaperPortfolio(out.portfolio); toast("Cleared combined SL/Target limits"); }
    });

    ["sl-spot", "sl-dte", "sl-iv"].forEach((id) => {
        $(id).addEventListener("input", () => {
            $("lbl-spot-shift").textContent = `${Number($("sl-spot").value) > 0 ? "+" : ""}${Number($("sl-spot").value).toFixed(1)}%`;
            $("lbl-dte").textContent = `${Number($("sl-dte").value).toFixed(1)}d`;
            $("lbl-iv-shift").textContent = `${Number($("sl-iv").value) > 0 ? "+" : ""}${Number($("sl-iv").value).toFixed(1)}%`;
            evaluateBuilder();
        });
    });
    $("btn-reset-sliders").addEventListener("click", () => {
        $("sl-spot").value = 0; $("sl-iv").value = 0;
        if (STATE.chain) $("sl-dte").value = STATE.chain.dte_days;
        $("lbl-spot-shift").textContent = "0.0%"; $("lbl-iv-shift").textContent = "0.0%";
        $("lbl-dte").textContent = STATE.chain ? `${STATE.chain.dte_days}d` : "—";
        evaluateBuilder();
    });

    $("btn-save-group").addEventListener("click", () => {
        if (!STATE.legs.length) { toast("Add legs first."); return; }
        const name = ($("save-group-name").value || "").trim() || `${STATE.symbol} ${STATE.expiry} Strategy`;
        const groups = readLS(LS_GROUPS, []);
        groups.unshift({ name, symbol: STATE.symbol, expiry: STATE.expiry, saved_at: new Date().toLocaleString("en-IN"), legs: STATE.legs.map(({ _symbol, ...rest }) => rest) });
        writeLS(LS_GROUPS, groups);
        $("save-group-name").value = "";
        toast(`Saved group "${name}"`);
    });

    $("btn-export-groups").addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(readLS(LS_GROUPS, []), null, 2)], { type: "application/json" });
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "isoquant_position_groups.json"; a.click();
    });
    $("inp-import-groups").addEventListener("change", async (e) => {
        const file = e.target.files[0]; if (!file) return;
        try { const parsed = JSON.parse(await file.text()); if (Array.isArray(parsed)) { writeLS(LS_GROUPS, parsed); renderGroups(); toast("Imported groups"); } } catch { toast("Invalid JSON"); }
    });

    $("btn-send-basket").addEventListener("click", () => { if (!STATE.legs.length) toast("No legs."); else addLegsToBasket(STATE.legs, STATE.symbol); });
    $("btn-copy-basket").addEventListener("click", () => {
        const b = readLS(LS_BASKET, []);
        navigator.clipboard.writeText(b.map((x) => `${x.side} ${x.lots}x (${x.lots * (x.lot_size || 1)}) ${x.option_symbol} @ ₹${x.price}`).join("\n") || "Empty").then(() => toast("Copied manual ticket"));
    });
    $("btn-download-basket").addEventListener("click", () => {
        const b = readLS(LS_BASKET, []);
        const lines = ["side,symbol,option_symbol,strike,type,expiry,lots,qty,price"].concat(b.map((x) => `${x.side},${x.symbol},${x.option_symbol},${x.strike},${x.option_type},${x.expiry},${x.lots},${x.lots * (x.lot_size || 1)},${x.price}`));
        const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })); a.download = "paper_basket_ticket.csv"; a.click();
    });
    $("btn-clear-basket").addEventListener("click", () => { writeLS(LS_BASKET, []); renderBasket(); });

    $("btn-run-wizard").addEventListener("click", () => loadWizard());
    $("btn-load-expiry").addEventListener("click", loadExpiryTrades);
    document.querySelectorAll("#tab-easy button[data-easy]").forEach((b) => b.addEventListener("click", () => loadWizard(b.dataset.easy, "easy-results")));
    $("chain-mode").addEventListener("change", renderOptionChain);
    $("chain-depth").addEventListener("change", renderOptionChain);
    $("btn-load-oi").addEventListener("click", loadOICharts);
    $("oi-days").addEventListener("change", loadOICharts);

    $("btn-ms-add").addEventListener("click", () => {
        const k = Number($("ms-add-strike").value), t = $("ms-add-type").value;
        if (!STATE.msLegs.some((l) => l.k === k && l.t === t) && STATE.msLegs.length < 6) {
            STATE.msLegs.push({ k, t }); renderMultistrikeTags(); loadMultistrike();
        }
    });
    $("btn-ms-load").addEventListener("click", loadMultistrike);
    $("ms-metric").addEventListener("change", loadMultistrike);
    $("ms-days").addEventListener("change", loadMultistrike);
    $("btn-ms-reset").addEventListener("click", () => { STATE.msLegs = []; renderMultistrikeTags(); loadMultistrike(); });

    $("btn-load-ss").addEventListener("click", loadStraddleStrangle);
    $("ss-days").addEventListener("change", loadStraddleStrangle);
    $("btn-load-iv").addEventListener("click", () => loadIntradayIvCharts(false));
    ["iv-days", "iv-custom-strike", "iv-min-rise", "iv-max-cap", "iv-dmin", "iv-dmax"].forEach((id) => {
        if ($(id)) $(id).addEventListener("change", () => loadIntradayIvCharts(false));
    });
    $("btn-iv-test-alert").addEventListener("click", async () => {
        unlockIvAudio();
        if (!IV_LAST_DATA) await loadIntradayIvCharts(false);
        showIvAlertPopup((IV_LAST_DATA && IV_LAST_DATA.alert_signal) || null, true);
    });
    $("btn-iv-stop-beep").addEventListener("click", stopIvBeepLoop);
    $("btn-asb-stop-beep").addEventListener("click", stopIvBeepLoop);
    $("btn-asb-toggle").addEventListener("click", () => {
        unlockIvAudio();
        const curEn = Boolean(ASB_LAST_DATA && ASB_LAST_DATA.config && ASB_LAST_DATA.config.enabled);
        saveAutoSd1BotConfig({ enabled: !curEn });
    });
    $("btn-asb-save").addEventListener("click", () => saveAutoSd1BotConfig({}));
    $("btn-asb-activate-pb").addEventListener("click", () => {
        const code = $("asb-playbook-select").value;
        if (code) activatePlaybookStrategy(code);
    });
    $("btn-asb-toggle-pb").addEventListener("click", () => {
        const w = $("asb-playbook-table-wrap");
        if (w) w.style.display = w.style.display === "none" ? "block" : "none";
    });
    if ($("btn-asb-tg-save")) $("btn-asb-tg-save").addEventListener("click", saveTelegramSettings);
    if ($("btn-asb-tg-test")) $("btn-asb-tg-test").addEventListener("click", testTelegramAlert);
    if ($("pp-cf-date") && !$("pp-cf-date").value) {
        $("pp-cf-date").value = new Date().toISOString().slice(0, 10);
    }
    if ($("btn-pp-cf-add")) $("btn-pp-cf-add").addEventListener("click", addCapitalCashflow);
    if ($("btn-pp-toggle-cf")) {
        $("btn-pp-toggle-cf").addEventListener("click", () => {
            const w = $("pp-cf-table-wrap");
            if (w) w.style.display = w.style.display === "none" ? "block" : "none";
        });
    }
    $("btn-asb-check").addEventListener("click", () => { unlockIvAudio(); loadAutoSd1Bot(); toast("Checked live Strategy Playbook signals!"); });
    $("btn-asb-test-beep").addEventListener("click", async () => {
        unlockIvAudio();
        if (!ASB_LAST_DATA) await loadAutoSd1Bot();
        const lv = (ASB_LAST_DATA && ASB_LAST_DATA.live) || {};
        const ce = lv.target_ce || {};
        showAutoBotPopup({
            event_type: "AUTO_ENTRY",
            title: `🚀 AUTO PAPER ENTRY: BUY ${lv.symbol || "BANKNIFTY"} ${Math.round(ce.strike || 62600)} CE`,
            summary: `AUTO BOUGHT ${Math.round(ce.strike || 62600)} CE (1 lot @ ₹${ce.ltp || 630}, Δ +${ce.delta || 0.65}) — BULLISH (+1σ BREAKOUT)`,
            reason: `Spot crossed ABOVE +1σ (₹${lv.sd1_high || "63,518"}) · Auto SL -20%, Target +95%, 5m KAMA Exit ₹${lv.kama || "—"}.`,
            contract_symbol: ce.contract_symbol || "BANKNIFTY CE",
            entry_price: ce.ltp || 630,
            sl_pct: 20,
            target_pct: 95,
            spot: lv.spot,
            kama: lv.kama,
        }, true);
    });
    $("btn-iv-modal-ack").addEventListener("click", stopIvBeepLoop);
    $("btn-iv-modal-load").addEventListener("click", () => {
        const leg = IV_LAST_DATA && IV_LAST_DATA.alert_signal && IV_LAST_DATA.alert_signal.recommended_leg;
        stopIvBeepLoop();
        if (leg) {
            STATE.legs = [makeLegFromChain(leg.strike, leg.option_type, "BUY", 1, true)];
            switchTab("tab-builder");
            evaluateBuilder();
            toast(`Loaded BUY ${Math.round(leg.strike)} ${leg.option_type} (Δ ${leg.delta}) into Strategy Builder!`);
        }
    });
    $("ss-month-filter").addEventListener("change", loadStraddlePeriodReport);
    $("ss-strat-filter").addEventListener("change", loadStraddlePeriodReport);
    $("ss-period-pills").querySelectorAll(".pill-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const p = btn.dataset.period;
            $("ss-period-pills").querySelectorAll(".pill-btn").forEach((x) => x.classList.toggle("active", x === btn));
            $("ss-view-monthly").style.display = p === "monthly" ? "block" : "none";
            $("ss-view-weekly").style.display = p === "weekly" ? "block" : "none";
            $("ss-view-daily").style.display = p === "daily" ? "block" : "none";
        });
    });
    $("btn-ss-sync").addEventListener("click", async () => {
        toast("Syncing daily straddle/strangle decay...");
        const out = await safeFetchJson("/advanced-strategy/api/straddle-monthly/sync/", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": getCSRF() },
            body: JSON.stringify({ symbol: STATE.symbol }),
        });
        if (out && out.status === "ok") {
            renderStraddlePeriodReport(out.report);
            toast(`Synced ${out.sync.records_upserted} daily records across ${out.sync.days_processed} day(s)`);
        }
    });
    $("btn-load-stocks").addEventListener("click", loadStocksOverview);
    $("heatmap-metric").addEventListener("change", renderHeatMap);
    $("btn-refresh-watchlist").addEventListener("click", loadStocksOverview);
    $("btn-run-screener").addEventListener("click", loadScreener);
    $("btn-load-tech").addEventListener("click", loadTechnicalSignals);
    $("tech-tf").addEventListener("change", loadTechnicalSignals);

    $("btn-nse-fii-refresh").addEventListener("click", () => loadLiveNseFiiDii(true));
    $("btn-fii-sample").addEventListener("click", () => {
        $("fii-input").value = [
            "2026-12-15, 640.8, 920.5, 410.2, -890.0",
            "2026-12-16, -2110.0, 2650.7, -980.5, 1740.2",
            "2026-12-17, 1472.66, 1350.49, -98193, -196096",
        ].join("\n");
    });
    $("btn-fii-save").addEventListener("click", () => {
        const lines = ($("fii-input").value || "").split("\n").map((l) => l.trim()).filter(Boolean);
        const map = Object.fromEntries(readLS(LS_FIIDII, []).map((r) => [r.date, r]));
        let added = 0;
        lines.forEach((line) => {
            const p = line.split(",").map((x) => x.trim());
            if (p.length >= 3 && !Number.isNaN(Number(p[1]))) {
                map[p[0]] = { date: p[0], fii_cash: Number(p[1]) || 0, dii_cash: Number(p[2]) || 0, fii_fut: Number(p[3]) || 0, fii_opt: Number(p[4]) || 0 };
                added++;
            }
        });
        writeLS(LS_FIIDII, Object.values(map).sort((a, b) => b.date.localeCompare(a.date)));
        renderManualFiiDii();
        toast(`Saved ${added} manual FII/DII row(s)`);
    });
    $("btn-fii-clear").addEventListener("click", () => { writeLS(LS_FIIDII, []); renderManualFiiDii(); });

    // Live 10-second poll for Paper Portfolio & Auto ±1σ Paper Bot (runs across ALL tabs while Auto Bot is enabled!)
    setInterval(() => {
        const tabOpen = $("tab-paper").classList.contains("active");
        if (tabOpen && $("pp-autopoll").value === "on") {
            loadPaperPortfolio(false);
            loadAutoSd1Bot();
        } else if (ASB_LAST_DATA && ASB_LAST_DATA.config && ASB_LAST_DATA.config.enabled) {
            loadAutoSd1Bot();
        }
    }, 10000);

    // Live 60-second poll for Rising-IV 0.60-0.70Δ Option Buyer Alert (works even while browsing other tabs!)
    setInterval(() => {
        if ($("iv-alert-enable") && $("iv-alert-enable").checked && $("tab-iv-charts") && $("tab-iv-charts").classList.contains("active")) {
            loadIntradayIvCharts(true);
        }
    }, 60000);

    // Boot
    loadGlobalChain(false);
    loadAutoSd1Bot();
    renderGroups();
    renderBasket();
})();
