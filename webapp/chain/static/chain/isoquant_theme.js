/* ============================================================================
   ISOQUANT Global 3-Theme Controller (Dark / Yellow / Light)
   - Zero-flash early init from localStorage (`isoquant_theme_v1`)
   - Cross-page & cross-tab automatic sync
   - Auto-injects compact switcher pill into top navigation bar on every page
   - Automatically restyles Chart.js charts AND provides live palette for 2D canvases
   ============================================================================ */
(function () {
    "use strict";

    const STORAGE_KEY = "isoquant_theme_v1";
    const VALID_THEMES = ["dark", "yellow", "light"];

    const CHART_PALETTES = {
        dark: {
            bg: "#0a101b",
            grid: "rgba(148, 163, 184, 0.14)",
            axisText: "#cbd5e1",
            zeroLine: "#475569",
            crosshair: "rgba(226, 232, 240, 0.40)",
            tooltipBg: "rgba(15, 23, 42, 0.95)",
            tooltipBorder: "#38bdf8",
            tooltipText: "#f8fafc",
            profit: "#22c55e",
            profitFill: "rgba(34, 197, 94, 0.22)",
            loss: "#ef4444",
            lossFill: "rgba(239, 68, 68, 0.22)",
            t0Curve: "#38bdf8",
            spotLine: "#f59e0b",
            ceBar: "#ef4444",
            peBar: "#22c55e",
            series: ["#38bdf8", "#22c55e", "#f59e0b", "#a855f7", "#ef4444", "#14b8a6", "#f472b6", "#eab308"],
        },
        yellow: {
            bg: "#fffef5",
            grid: "rgba(180, 83, 9, 0.18)",
            axisText: "#292524",
            zeroLine: "#92400e",
            crosshair: "rgba(120, 53, 15, 0.45)",
            tooltipBg: "rgba(255, 251, 235, 0.98)",
            tooltipBorder: "#b45309",
            tooltipText: "#1c1917",
            profit: "#15803d",
            profitFill: "rgba(21, 128, 61, 0.20)",
            loss: "#b91c1c",
            lossFill: "rgba(185, 28, 28, 0.20)",
            t0Curve: "#0369a1",
            spotLine: "#b45309",
            ceBar: "#dc2626",
            peBar: "#15803d",
            series: ["#0369a1", "#15803d", "#b45309", "#7e22ce", "#b91c1c", "#0f766e", "#be185d", "#a16207"],
        },
        light: {
            bg: "#ffffff",
            grid: "rgba(100, 116, 139, 0.18)",
            axisText: "#1e293b",
            zeroLine: "#64748b",
            crosshair: "rgba(15, 23, 42, 0.35)",
            tooltipBg: "rgba(255, 255, 255, 0.98)",
            tooltipBorder: "#2563eb",
            tooltipText: "#0f172a",
            profit: "#15803d",
            profitFill: "rgba(21, 128, 61, 0.18)",
            loss: "#dc2626",
            lossFill: "rgba(220, 38, 38, 0.18)",
            t0Curve: "#2563eb",
            spotLine: "#d97706",
            ceBar: "#dc2626",
            peBar: "#16a34a",
            series: ["#2563eb", "#15803d", "#d97706", "#7c3aed", "#dc2626", "#0d9488", "#db2777", "#4f46e5"],
        },
    };

    function readSavedTheme() {
        try {
            const v = localStorage.getItem(STORAGE_KEY);
            return VALID_THEMES.includes(v) ? v : "dark";
        } catch {
            return "dark";
        }
    }

    function getTheme() {
        const cur = document.documentElement.getAttribute("data-theme");
        return VALID_THEMES.includes(cur) ? cur : readSavedTheme();
    }

    function getChartPalette(themeName) {
        const t = VALID_THEMES.includes(themeName) ? themeName : getTheme();
        return CHART_PALETTES[t] || CHART_PALETTES.dark;
    }

    function applyChartJsTheme(themeName, force = false) {
        if (!window.Chart) return;
        const t = VALID_THEMES.includes(themeName) ? themeName : getTheme();
        const p = getChartPalette(t);
        try {
            window.Chart.defaults.color = p.axisText;
            window.Chart.defaults.borderColor = p.grid;
            const instances = window.Chart.instances
                ? (Array.isArray(window.Chart.instances)
                    ? window.Chart.instances
                    : Object.values(window.Chart.instances))
                : [];
            instances.forEach((ch) => {
                if (!ch || !ch.options) return;
                if (!force && ch.__iqThemeApplied === t) return;
                ch.options.plugins = ch.options.plugins || {};
                if (ch.options.plugins.legend) {
                    ch.options.plugins.legend.labels = ch.options.plugins.legend.labels || {};
                    ch.options.plugins.legend.labels.color = p.axisText;
                }
                ch.options.plugins.tooltip = ch.options.plugins.tooltip || {};
                ch.options.plugins.tooltip.backgroundColor = p.tooltipBg;
                ch.options.plugins.tooltip.titleColor = p.tooltipText;
                ch.options.plugins.tooltip.bodyColor = p.tooltipText;
                ch.options.plugins.tooltip.borderColor = p.tooltipBorder;
                ch.options.plugins.tooltip.borderWidth = 1;
                if (ch.options.scales) {
                    Object.values(ch.options.scales).forEach((sc) => {
                        if (!sc) return;
                        sc.ticks = sc.ticks || {};
                        sc.ticks.color = p.axisText;
                        sc.grid = sc.grid || {};
                        sc.grid.color = p.grid;
                        if (sc.title) sc.title.color = p.axisText;
                    });
                }
                ch.__iqThemeApplied = t;
                try { ch.update("none"); } catch { /* ignore */ }
            });
        } catch { /* ignore */ }
    }

    function syncSwitcherButtons(themeName) {
        document.querySelectorAll(".iq-theme-btn[data-set-theme]").forEach((btn) => {
            btn.classList.toggle("active", btn.getAttribute("data-set-theme") === themeName);
        });
    }

    function setTheme(themeName, { persist = true } = {}) {
        const next = VALID_THEMES.includes(themeName) ? themeName : "dark";
        document.documentElement.setAttribute("data-theme", next);
        if (persist) {
            try { localStorage.setItem(STORAGE_KEY, next); } catch { /* ignore */ }
        }
        syncSwitcherButtons(next);
        applyChartJsTheme(next, true);
        window.dispatchEvent(new CustomEvent("isoquant:themechange", { detail: { theme: next, palette: getChartPalette(next) } }));
    }

    function createSwitcherElement(floating = false) {
        const wrap = document.createElement("div");
        wrap.className = "iq-theme-switcher" + (floating ? " iq-theme-floating" : "");
        wrap.setAttribute("role", "group");
        wrap.setAttribute("aria-label", "Theme selector");
        wrap.innerHTML =
            '<span class="iq-theme-lbl">Theme</span>' +
            '<button type="button" class="iq-theme-btn" data-set-theme="dark">🌑 Dark</button>' +
            '<button type="button" class="iq-theme-btn" data-set-theme="yellow">☀️ Yellow</button>' +
            '<button type="button" class="iq-theme-btn" data-set-theme="light">⬜ Light</button>';
        wrap.querySelectorAll(".iq-theme-btn").forEach((btn) => {
            btn.addEventListener("click", () => setTheme(btn.getAttribute("data-set-theme")));
        });
        return wrap;
    }

    function createNiftyLinkElement() {
        const a = document.createElement("a");
        a.href = "/nifty/";
        a.className = "iq-nifty-nav-pill";
        a.textContent = "📈 NIFTY 50";
        a.title = "Open isolated NIFTY 50 Suite (Spot, Futures, Weekly/Monthly Options & India VIX)";
        a.style.cssText =
            "display:inline-flex;align-items:center;gap:4px;padding:4px 10px;border-radius:999px;" +
            "font-size:12px;font-weight:700;text-decoration:none;margin-left:4px;" +
            "background:rgba(14,165,233,0.16);color:#38bdf8;border:1px solid rgba(56,189,248,0.42);white-space:nowrap;";
        return a;
    }

    function mountNiftyLink(nav) {
        if (!nav) return;
        if (window.location.pathname.startsWith("/nifty")) return;
        if (nav.querySelector(".iq-nifty-nav-pill")) return;
        const switcher = nav.querySelector(".iq-theme-switcher");
        if (switcher) {
            nav.insertBefore(createNiftyLinkElement(), switcher);
        } else {
            nav.appendChild(createNiftyLinkElement());
        }
    }

    function mountSwitcher() {
        if (document.querySelector(".iq-theme-switcher")) {
            const nav = document.querySelector("nav.nav, nav.top-nav, nav.navigation");
            mountNiftyLink(nav);
            syncSwitcherButtons(getTheme());
            return;
        }
        // Prefer mounting cleanly at the right end of any top nav bar
        const nav = document.querySelector("nav.nav, nav.top-nav, nav.navigation");
        if (nav) {
            mountNiftyLink(nav);
            nav.appendChild(createSwitcherElement(false));
        } else {
            document.body.appendChild(createSwitcherElement(true));
        }
        syncSwitcherButtons(getTheme());
    }

    // Apply immediately in <head> before first paint to prevent flash
    const initialTheme = readSavedTheme();
    document.documentElement.setAttribute("data-theme", initialTheme);

    // Expose global API for all pages & canvas renderers
    window.ISOQUANT_THEME = {
        getTheme,
        setTheme,
        getChartPalette,
        applyChartJsTheme,
    };

    // Sync across open tabs automatically when theme changes on Overview/Home
    window.addEventListener("storage", (e) => {
        if (e.key === STORAGE_KEY && e.newValue && VALID_THEMES.includes(e.newValue)) {
            setTheme(e.newValue, { persist: false });
        }
    });

    function onReady() {
        mountSwitcher();
        applyChartJsTheme(getTheme(), true);
        // React pages (Futures, Options, Indicators) render nav + Chart.js asynchronously;
        // watch DOM so switcher mounts inside React nav and newly created Chart.js charts restyle automatically!
        let chartTimer = null;
        const obs = new MutationObserver(() => {
            const nav = document.querySelector("nav.nav, nav.top-nav, nav.navigation");
            const existing = document.querySelector(".iq-theme-switcher");
            if (nav && (!existing || existing.classList.contains("iq-theme-floating"))) {
                if (existing) existing.remove();
                mountNiftyLink(nav);
                nav.appendChild(createSwitcherElement(false));
                syncSwitcherButtons(getTheme());
            } else if (nav) {
                mountNiftyLink(nav);
            }
            if (window.Chart && window.Chart.instances && !chartTimer) {
                chartTimer = setTimeout(() => {
                    chartTimer = null;
                    applyChartJsTheme(getTheme(), false);
                }, 120);
            }
        });
        obs.observe(document.body, { childList: true, subtree: true });
        [400, 1200, 2500].forEach((ms) => setTimeout(() => applyChartJsTheme(getTheme(), false), ms));
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", onReady);
    } else {
        onReady();
    }
})();
