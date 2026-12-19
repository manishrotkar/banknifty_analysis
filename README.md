<div align="center">

# ISOQUANT — BANKNIFTY Quantitative Research, RL v2 & Options Analytics Suite

**End-to-end quantitative trading research, options-aware PPO reinforcement learning, online Bayesian self-learning meta-agent, multi-scenario backtesting, and paper-trading platform for NSE `BANKNIFTY` & its 11 banking stocks.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-6.1-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-PPO%20v2%20(SB3)-7C3AED?style=for-the-badge)](https://stable-baselines3.readthedocs.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Mode](https://img.shields.io/badge/Execution-Paper%20%26%20Research%20Only-F59E0B?style=for-the-badge)](#disclaimer)

<p>
  <a href="#-architecture">Architecture</a> •
  <a href="#-10-integrated-terminal-modules">Modules</a> •
  <a href="#-ai--quantitative-engines">AI & Quant Math</a> •
  <a href="#-multi-scenario-backtesting">Backtesting</a> •
  <a href="#-docker-quick-start">Docker Quick Start</a> •
  <a href="#-disclaimer">Disclaimer</a>
</p>

</div>

---

## ⚡ Project Highlights

- **Focused NSE Banking Universe:** Purpose-built exclusively for **`BANKNIFTY`** and its **11 component banking stocks** (`AXISBANK`, `BANKBARODA`, `CANBK`, `FEDERALBNK`, `HDFCBANK`, `ICICIBANK`, `IDFCFIRSTB`, `INDUSINDBK`, `KOTAKBANK`, `PNB`, `SBIN`).
- **Autonomous Self-Learning Meta-Agent:** Combines per-symbol **89-feature Options-Aware PPO v2** specialists with a strictly causal **Batch Online Bayesian Logistic + Beta-Binomial Meta-Agent** (MacKay variance shrinkage, Lower Confidence Bound cost-aware EV gate, Quarter-Kelly sizing, and minimum-hold hysteresis).
- **Automatic Expiry Rollover:** Automatically rolls futures & options from expiring near-month contracts to next-month expiry after `15:30 IST` on expiry day, with back-adjusted Day-1 indicator warmup stitching.
- **18-Strategy Option Builder & Live Paper Portfolio:** Black-Scholes payoff & Greeks, What-If spot/DTE/IV sliders, Strategy Wizard, OI Change %, Multi Straddle-Strangle Decay Tracker, and official NSE FII/DII & Delivery % analytics.
- **5-Scenario Backtesting Engine:** Option Data-Wise, Futures Buildup, Per-Scrip Technicals, Option Strategies with dynamic **Iron Fly / Butterfly Adjustments**, and Combined Multi-Factor — with **flexible trading cost %** (`0.14% → 0.06%`) sensitivity analysis and CSV export.
- **Portable Docker Stack:** Full 3-container setup (`PostgreSQL 16` + `Django/Gunicorn` + `IST Scheduler`) ready for any Linux PC or Cloud VPS.

---

## 🗺️ Architecture

```mermaid
flowchart LR
    subgraph Sources["Read-Only Market & Exchange Feeds"]
        F1["Futures 1m / 5m / 15m / 1h / 1d"]
        F2["Option Chain Snapshots (OI, IV, Greeks)"]
        F3["1-Year Cash Equity 1m (-EQ)"]
        F4["NSE FII/DII, Participant OI & Delivery %"]
    end

    subgraph Storage["Isolated Multi-Database Layer"]
        DB1[("PostgreSQL\n6 Isolated DBs")]
        DB2[("SQLite Stores\nEquity 1m · Paper Portfolio · Brain")]
    end

    subgraph Engines["Quant, AI & Simulation Engines"]
        E1["89-Feature PPO v2\n+ Online Bayesian Brain"]
        E2["Black-Scholes Greeks\n& 18-Strategy Builder"]
        E3["5-Scenario Backtester\n+ Dynamic Adjustments"]
        E4["Technicals Engine\nEMA · RSI · ST · VWAP · MACD · ADX"]
    end

    subgraph UI["10-Module ISOQUANT Terminal (Django + Gunicorn)"]
        U1["Overview · Futures · Option Chain · Indicators"]
        U2["Strategy Builder · Backtesting · Paper Trading"]
        U3["Data Centre · RL Agent · RL Prediction"]
    end

    Sources --> Storage
    Storage --> Engines
    Engines --> UI
```

---

## 🖥️ 10 Integrated Terminal Modules

| Module | Route | Key Capabilities |
|---|---|---|
| **Market Overview** | `/overview/` | 5-second executive pulse: Advance/Decline breadth, 12-scrip heatmap, FII/DII cash, delivery leaders, ATM straddle decay, Adaptive Brain signals & expiry countdown |
| **Futures Terminal** | `/` | Contract-level futures price action, volume & open interest history |
| **Option Chain** | `/options/` | Multi-symbol live option chain with strike-level OI, PCR & buildup |
| **Advanced Indicators** | `/indicators/` | Interactive EMA 9/21/50, Supertrend(10,3), Session VWAP, Bollinger Bands(20,2), RSI(14) 80/20, MACD(12,26,9), ADX(14) +DI/−DI, ATR & 5m/15m/1h/1d Confluence Strip |
| **Strategy Builder** | `/advanced-strategy/` | 19-tool suite: 18 multi-leg presets, What-If sliders, Strategy Wizard, Expiry Trades, OI/Multistrike/Straddle-Strangle charts, Monthly/Weekly/Daily Decay Tracker, NSE FII/DII & Live Paper Portfolio |
| **Backtesting Engine** | `/backtesting/` | 5 backtest scenarios, individual per-scrip technical portfolios, dynamic option adjustments, flexible broker cost % (`0.14% → 0.06%`), 1D/1W/1M/3M Cumulative & Net P&L + CSV export |
| **Live Paper Trading** | `/rl-prediction/paper-trading/` | Adaptive Bayesian Brain signals, NSE Hybrid overnight rules, manual SL (`1.5×ATR`), pop-up modal + Web Audio beep alerts, learned feature IC panel & 5m/15m/1h/1d best-timeframe matrix |
| **Unified Data Centre** | `/data-centre/` | Live health cards & cascading dropdown explorer (`Database → Category → Scrip → Timeframe → Date`) across all PostgreSQL & SQLite stores with 1-click CSV export |
| **RL Agent & Prediction** | `/rl-agent/`, `/rl-prediction/` | PPO `v2` model training dashboard, validation weights, and live signal diagnostics |

---

## 🧠 AI & Quantitative Engines

<details>
<summary><strong>1. Options-Aware PPO v2 + Online Bayesian Self-Learning Meta-Agent (Click to expand)</strong></summary>

- **89-Feature Observation Matrix:** Futures OHLCV + next-contract rollover positioning, Option Chain OI/PCR/IV/Greeks/Support-Resistance walls, EMA 9/21/50, RSI(14) 80/20, Supertrend(10,3), and volume-confirmed candlestick patterns.
- **Timestamp-Level Batch Online Bayesian Logistic Regression:** Learns causally from real evaluated paper outcomes (`RLPredictionOutcome`) with exponential forgetting ($\lambda = 0.985$) and $1/\sqrt{B}$ correlated banking-stock scaling so one market shock never overfits across all 12 stocks.
- **MacKay Predictive Variance Shrinkage + Lower Confidence Bound (LCB) EV Gate:** High uncertainty shrinks probabilities toward 50%; new entries require conservative LCB expected return to clear round-trip NSE transaction costs (`0.14%`) + safety buffer.
- **Per-Symbol & Per-Hour Bayesian Beta-Binomial Posteriors:** Automatically throttles persistently underperforming sides or volatile session hours until statistical edge recovers.
- **Multi-Timeframe (`5m / 15m / 1h / 1d`) Causal Leaderboard:** Evaluates every scrip across all 4 timeframes after NSE costs to identify each stock's highest-accuracy horizon.

</details>

<details>
<summary><strong>2. 18-Strategy Option Builder & Risk Analytics (Click to expand)</strong></summary>

- **1-Click Live Presets:** Iron Condor, Iron Butterfly, Broken-Wing Iron Butterfly, Call/Put Butterfly (1-2-1), Jade Lizard, Reverse Jade Lizard, Call/Put Ratio Spreads (1×2), Bull/Bear Call & Put Spreads, Short/Long Straddle & Strangle, and Covered Futures + Short Strangle.
- **Real-Time Greeks & What-If Simulator:** Interactive Spot %, DTE, and IV % sliders plotting Expiry Payoff vs T+0 Black-Scholes curve, POP %, 1-SD Range, Max Pain, and Margin Estimate.
- **Live Paper Portfolio (Equity / Futures / Options):** Grouped & sortable P&L (₹ and %) per scrip and per segment, Scrip-Wise or Combined SL/Target, automatic `15:15 IST` square-off for Equity Intraday only, and Positions + Live P&L CSV downloads.

</details>

<details>
<summary><strong>3. NSE Banking Universe Covered (12 Symbols)</strong></summary>

| Index | Private Sector Banks | Public Sector Banks |
|---|---|---|
| `BANKNIFTY` | `HDFCBANK`, `ICICIBANK`, `KOTAKBANK`, `AXISBANK`, `INDUSINDBK`, `FEDERALBNK`, `IDFCFIRSTB` | `SBIN`, `BANKBARODA`, `PNB`, `CANBK` |

</details>

---

## 📊 Multi-Scenario Backtesting

<details>
<summary><strong>Explore All 5 Supported Backtesting Scenarios & Dynamic Adjustments (Click to expand)</strong></summary>

1. **Option Data-Wise:** PCR OI Percentile Extremes, Call vs Put OI Buildup Dominance, Max Pain Magnet, Unusual CE/PE Volume Spike.
2. **Futures Positioning-Wise:** Fresh Long/Short Buildup, Short Covering & Long Unwinding Reversals, OI Expansion Breakouts.
3. **Technical Indicator-Wise (Per-Scrip Custom Matrix):** Supertrend(10,3), EMA 9/21/50, RSI(14) Mean-Reversion, MACD(12,26,9), VWAP + Bollinger Bands, ADX(14)-Filtered Trend — supports assigning a **different strategy per stock** in one portfolio backtest.
4. **Option Strategy-Wise WITH Dynamic Adjustments:** Short Straddle, Short Strangle, Iron Condor, Iron Butterfly, Bull Put & Bear Call Spreads with:
   - *Roll Untested Leg Inward → Convert to Iron Fly on Spot Breach*
   - *Shift Protective Wings Inward → Butterfly Hedge*
   - *Individual Leg Stop-Loss + Trail Winning Leg*
5. **Combined Multi-Factor Consensus:** 2-of-3 or 3-of-3 alignment across Options Flow + Futures Buildup + Technicals.

**Flexible Broker Cost Sensitivity:** Enter any custom round-trip trading cost % (`0.14%`, `0.10%`, `0.08%`, `0.06%`, etc.) to instantly compare Gross vs Cost vs Net P&L across `1 Day`, `1 Week`, `1 Month`, and `3 Month` horizons.

</details>

---

## 🐳 Docker Quick Start

### 1. Clone & Configure Environment
```bash
git clone https://github.com/manishrotkar/banknifty_analysis.git
cd banknifty_analysis
```

Create `.env.docker` in the project root with your own local/cloud credentials:
```ini
ISOQUANT_PORT=8000
ISOQUANT_DEBUG=0
ISOQUANT_SECRET_KEY=replace-with-a-50-char-random-secret-key
ISOQUANT_ALLOWED_HOSTS=localhost,127.0.0.1
ISOQUANT_CSRF_TRUSTED_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
ISOQUANT_AUTO_MIGRATE=1

PGUSER=banknifty_app
PGPASSWORD=replace-with-strong-password
PGDATABASE=banknifty_analysis
OPTIONS_PGDATABASE=isoquant_options
PREDICTION_PGDATABASE=isoquant_prediction
RL_PGDATABASE=isoquant_rl
HISTORICAL_OPTIONS_PGDATABASE=isoquant_historical_options
BACKTEST_PGDATABASE=isoquant_backtest
```

### 2. Build & Launch All Services (PostgreSQL 16 + Web + IST Scheduler)
```bash
docker compose --env-file .env.docker up -d --build
```

Open **`http://127.0.0.1:8000/overview/`** in your browser.

### 3. Useful Container Commands
```bash
# Check container health
docker compose ps

# Follow web or scheduler logs
docker compose logs -f web
docker compose logs -f scheduler

# Run test suite inside container
docker compose exec web python manage.py test rl_prediction prediction_store chain.tests.test_advanced_strategy chain.tests.test_isoquant_suite

# Retrain Adaptive Brain & 5m/15m/1h/1d accuracy matrix
docker compose exec web python manage.py train_v2_adaptive_brain --timeframe 1h --apply
```

---

## 🗂️ Repository Structure

```text
banknifty_analysis/
├── Dockerfile                    # Python 3.12 + CPU-only PyTorch + Gunicorn + WhiteNoise
├── docker-compose.yml            # PostgreSQL 16 + Web + IST Market Scheduler
├── requirements.docker.txt       # Container Python dependencies
├── configs/symbols.json          # BANKNIFTY + 11 banking stocks universe config
├── docker/                       # Entrypoint, IST scheduler, export/import migration scripts
├── src/isoquant/                 # Core market-data adapters & candle ingestion helpers
├── tests/                        # Core ingestion & configuration unit tests
└── webapp/
    ├── isoquant_django/          # Django settings, multi-DB routers & URL routing
    ├── chain/                    # Overview, Futures, Options, Indicators, Strategy Suite,
    │                             # Backtesting Engine, Paper Portfolio & Data Centre
    ├── options_store/            # Option chain snapshot models & store
    ├── prediction_store/         # Multi-timeframe futures & index storage
    ├── historical_options_store/ # Historical options archive store
    └── rl_prediction/            # Options-Aware PPO v2, Adaptive Bayesian Brain & Paper Trader
```

---

## ⚠️ Disclaimer

This repository is strictly for **quantitative research, historical backtesting, educational analysis, and paper-trading simulation**. It does **not** place live broker orders, does **not** include any credentials, API keys, or proprietary market datasets, and is **not** investment or financial advice.

---

<div align="center">
  Built with Python, Django, PyTorch, PostgreSQL & Docker by <a href="https://github.com/manishrotkar">Manish Sudhakar Rotkar</a>
</div>
