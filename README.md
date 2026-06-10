# ATLAS — A Quantitative Trading Research Lab (and what 50 honest experiments found)

**TL;DR:** I built a full quant research stack — data pipelines, an event-driven backtester with
realistic execution, statistical validation (Deflated Sharpe, temporal OOS, Monte Carlo), a live
MetaTrader 5 trading bot, an experiment-tracking dashboard, and an MCP server to drive it all from
an LLM agent. Then I ran **50 registered experiments across 11 strategy classes** to answer one
question honestly: *is there deployable retail alpha?* **The answer was no — and proving it
rigorously is the point of this repo.**

## Why this matters

~93% of prop-firm challenge buyers lose their fee. Most retail "edges" are backtest illusions.
This project demonstrates, end-to-end, the institutional-grade validation discipline that
separates real edges from artifacts:

1. **Temporal out-of-sample** — rules frozen on 2014-2024, then tested on never-seen 2007-2013
   (including the 2008 GFC).
2. **Executability** — signals lagged to what a real bot can know; intraday kill-switch modeled
   with real opening gaps and conservative intraday troughs; CFD-level costs.
3. **Deflated Sharpe Ratio** (Bailey & López de Prado) — correcting for the number of trials,
   because after 50 attempts *something* always looks good by chance.

Every strategy class below produced at least one configuration that **looked deployable**
(Sharpe 1.2–2.1) before failing one of these three tests.

## The 11 strategy classes tested (all rejected)

| # | Class | Canonical source | Failure mode |
|---|-------|------------------|--------------|
| 1-3, 8 | ML direction prediction (XGBoost, triple-barrier, meta-labeling) | López de Prado (2018) | No signal OOS (MCPT p≈0.5-0.9) |
| 4-5 | Time-series momentum, single & multi-asset + vol scaling | Moskowitz, Ooi & Pedersen (2012) | Buy & hold beat it after costs |
| 6-7 | Session breakout / mean-reversion (London/NY open) | classic ORB literature | Gross edge sign-flips by year = noise |
| 9-17 | Prop-firm economics & dual sizing | original analysis | Real insight, but bounded by time limits |
| 15-21 | Macro regime filter (VIX + credit) | cross-asset risk literature | Sharpe 1.23/1.06 — **mostly same-day clairvoyance** |
| 22-25 | AI regime detection (HMM, supervised XGB, residual learning, ML sizing) | Hamilton (1989) | Crashes are too rare to learn; lags realized vol |
| 26-36 | Executable engineering (kill-switch, intraday-reactive filter) | original | Survives only at ≤2x, Sharpe 0.4 — fails DSR |
| 41-43 | FX carry (FRED rate differentials, 70 years of data) | Koijen et al. (2018) | Factor decayed post-2008; carry crashes |
| 44-45 | COT institutional positioning (CFTC, 40 years) | positioning literature | Contrarian extremes: no edge |
| 46-47 | Cointegration pairs & PCA stat-arb | Engle-Granger; Avellaneda & Lee (2010) | Dead at retail costs/granularity |
| 48-49 | Cross-sectional momentum; turn-of-month | Jegadeesh-Titman; Etula et al. | Dead |

**Conclusion:** with retail data (daily bars, free macro series) and CFD costs, systematic alpha
is not accessible in 2026. The institutional moat is not the math (it's public — I implemented it);
it's **data granularity, execution costs, and breadth**.

## What's in the repo

```
bot/          deployable MT5 bot: risk-parity portfolio, macro regime filter,
              FTMO-style risk manager, broker adapter (demo-only guard), daily runner
src/          50 experiment scripts + shared engines:
              exec_engine.py   — executable backtester (gaps, kill-switch, lag)
              ml_utils.py      — PSR, Monte Carlo permutation tests, purged splits
              ml_regime.py     — walk-forward feature/label machinery
              experiment_logger.py — every run -> versioned artifacts for the dashboard
dashboard/    Flask "ATLAS Lab": experiment table, equity curves, trade charts,
              editable research log, one-click shutdown
mcp/          MCP server exposing the bot to LLM agents (status, positions,
              regime check, rebalance, emergency flatten)
environment.yml
ROADMAP.md    the full research log, written as it happened
```

## Reproducing

```bash
conda env create -f environment.yml -p ./envs/atlas
pip install torch --index-url https://download.pytorch.org/whl/cu128
python src/download_eurusd.py      # Dukascopy M1 data
python src/download_basket.py      # 15-instrument daily basket
python src/download_macro.py       # VIX, credit, rates (Yahoo)
python src/download_rates.py       # FRED rate differentials
python src/baseline_sma.py         # first experiment; results land in the dashboard
python dashboard/app.py            # http://127.0.0.1:5000
```

Data sources are all free: Dukascopy (price), Yahoo (macro), FRED (rates), CFTC (positioning).

## Stack

Python 3.11 · pandas/numpy · XGBoost · hmmlearn · vectorbt · plotly · Flask ·
MetaTrader5 · MCP (Model Context Protocol) · conda · Windows Task Scheduler (daily live runs)

## Author

Anthony Sosa — Systems Engineering, PUCE (Ecuador).
Built with an AI pair-research workflow (Claude Code) over an intensive research sprint.

*The most valuable thing this lab produces is the word "no" — before it costs real money.*
