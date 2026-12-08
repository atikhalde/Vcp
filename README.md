# NSE BOS / CHoCH research workflow

This repository now contains a Python research and post-close scan workflow built around a causal port of the BOS/CHoCH core in `indicator script .txt`.

## Important scope and data constraint

You asked for the **full NSE stock universe**. Yahoo Finance does not publish an authoritative current NSE directory, so the CLI includes an attempt to download the current official NSE equity master (the exchange can change URLs or restrict automated access):

```bash
nse-smc universe --output data/nse_equities.csv
```

If that is blocked, download the official NSE equity/security master manually. The workflow accepts a CSV with a `SYMBOL` (or `symbol`, `ticker`, `nse_symbol`) column. Retain the instrument/series types you mean by “stocks”; the master list is current, not point-in-time history. For example:

```csv
SYMBOL
RELIANCE
TCS
INFY
```

Bare NSE codes are mapped to Yahoo symbols by appending `.NS`; existing suffixes such as `.NS` are retained. For a complete run, use the full desired equity list, not these three illustrative rows. Yahoo coverage failures are written to a separate CSV and listed in the PDF. The exact universe definition matters: active-only securities and a present-day list applied to past dates create survivorship/selection bias. Historical constituent membership is not automatically reconstructed.

## What the signal port does

- Independent swing and internal state machines (defaults: 50 and 5 bars); both identify a candidate pivot only after the configured number of bars has passed.
- A BOS/CHoCH event occurs only when a confirmed pivot level is crossed by the bar close. The first break from neutral bias is labeled BOS, matching the source script.
- Weekly context is computed from weekly bars and shifted so only the **last completed week** can filter a daily signal.
- The basic `backtest` and factor-event commands expose the raw swing/internal signals. The full `portfolio-backtest` and `scan` commands apply the strategy filters below.
- It is deliberately not a wholesale port of the indicator's visual modules (order blocks, FVGs, EQH/EQL, zones). FVG code in the original source uses `lookahead_on`; do not treat it as causal without separate validation.

## Full strategy v1 (candidate rules, not a claimed edge)

The full portfolio command uses a long-only daily swing breakout with completed-week alignment. The default entry requires: bullish swing BOS or CHoCH on the daily close; the last completed weekly swing bias bullish; close above the 50-day SMA; volume at least 1.2× the prior 20-session mean; prior average daily turnover of at least ₹1 crore; close in the top 35% of the signal candle; and 20-session excess return versus `^NSEI` at least zero. `--trigger internal` or `either` changes the structure signal. Filters and sizing are configurable to support ablation testing; these thresholds are initial hypotheses, not empirically verified findings.

A passing close signal queues a next-session-open entry. Stop is below the latest confirmed swing low by 0.25 ATR (fallback 2 ATR); entries with stop distance above 15% are rejected. Target is 2R; bearish structure or 20-session max hold exits at next open. Cash-only risk sizing budgets 0.5% of current equity to initial stop risk per entry, caps a position at 10% of equity, and allows at most 10 concurrent positions. Candidates on the same date are ordered by relative strength, then relative volume. Stops and targets are gap-aware; if both are crossed in one daily bar, stop-first is assumed.

Run the portfolio-level strategy (recommended for universe-level results):

```bash
nse-smc portfolio-backtest \
  --universe data/nse_equities.csv \\
  --start 2010-01-01 \\
  --test-start 2021-01-01 \\
  --benchmark '^NSEI' \\
  --output reports/nse_smc_portfolio.pdf
```

The PDF includes portfolio equity versus the benchmark over overlapping dates, CAGR, max drawdown, Sharpe estimate, trade statistics, yearly returns, assumptions and the trade ledger; adjacent CSVs contain daily equity and trades. Optional `--test-start` reports one chronological development/holdout split with marked-to-market open positions. Use `--min-volume-ratio`, `--min-turnover20`, `--min-close-location`, `--min-rs20`, `--no-weekly-filter`, `--no-sma50-filter`, or `--no-rs-filter` to evaluate filter ablations. The `backtest` subcommand remains a simpler independent per-symbol signal study; its pooled trade sequence is **not** a portfolio simulation.

All cost and slippage values are rough per-side basis-point estimates, not a full Indian statutory-fee calculator. Yahoo auto-adjusted OHLC (with Yahoo volume as returned) is not a guaranteed execution feed; this simulation omits exact circuit/queue behavior, market impact, point-in-time constituents and full corporate-action accounting. No strategy performance can be claimed until it is run on real data and tested out of sample.

## Install

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -e '.[test]'
pytest
```

## Run the raw per-symbol signal study

```bash
nse-smc backtest \
  --universe data/nse_equities.csv \
  --start 2010-01-01 \
  --output reports/full_nse_bos_choch.pdf \
  --workers 5
```

Outputs include the PDF, a `.trades.csv` ledger, and (if any downloads fail) a `.failures.csv`. The PDF includes strategy assumptions, data coverage, pooled stats, a trade-sequence diagnostic chart, per-symbol summaries, trade ledger and caveats. Set `--test-start YYYY-MM-DD` to show a chronological development/holdout split by trade entry date. Choose that cutoff before inspecting outcomes; it is a single holdout, not a walk-forward study. Yahoo Finance download throttling or missing history may occur with a large universe; rerun failures separately or reduce `--workers`.

Test parameter variations without changing code:

```bash
nse-smc backtest --universe data/nse_equities.csv --start 2010-01-01 \
  --trigger internal --target-r 1.5 --max-holding 10 \
  --cost-bps 30 --slippage-bps 5 --output reports/internal_15r.pdf
```

Changing rules based on the same test period is optimization, not independent validation. Compare parameter neighborhoods and reserve a later untouched date range.

## Cross-stock breakout/rally factor study

To attempt the full current NSE equity-master list against Yahoo Finance and analyze which breakout-time features tend to coincide with subsequent large rallies:

```bash
nse-smc factors --universe data/nse_equities.csv --start 2010-01-01 \
  --benchmark '^NSEI' --output reports/nse_bos_choch_factors.pdf
```

This attempts every symbol in the supplied master; symbols with unusable Yahoo `.NS` history are recorded as failures. It does not assert that Yahoo exposes every possible NSE ticker or every stock’s delisted history. The analysis samples every bullish swing/internal BOS or CHoCH and measures outcomes from the **next session open**, requiring a complete 60-session forward window. “Long rally” is reported as maximum favorable excursion (MFE) of 10%, 20%, or 30% during 60 sessions—not as a tradeable win. Features include structure type, BOS vs CHoCH, completed-week bias, prior structure bias, volume ratio, prior average turnover, ATR%, ATR compression, prior 20-session range, breakout candle range/ATR, candle close location, gap, pre-event returns, broken-level distance, moving-average state, and relative strength versus `^NSEI` if available.

Outputs: PDF, `.events.csv` with each observation/outcome, `.factors.csv` with factor bucket rates/returns, and `.failures.csv` with unavailable tickers. Continuous factors are divided into quantiles; the report ranks bucket spreads only when each bucket meets `--min-bucket-n` (default 30). These are descriptive, unadjusted associations—not causal effects or a validated prediction system. Events overlap and stocks co-move; multiple comparisons, survivorship bias, data/coverage issues, liquidity and costs remain. Confirm candidate patterns on a later untouched period before changing strategy rules.

## GitHub Actions workflows

Two workflows are available under **Actions**:

- **BOS-CHoCH Portfolio Backtest** — manually dispatch it with a history start date, optional holdout date and request worker count. It fetches the current NSE master, runs the portfolio simulation, then uploads the PDF/CSV/plot artifacts for 30 days.
- **NSE BOS-CHoCH Live Scan** — runs on weekdays at 11:00 UTC (16:30 Asia/Kolkata) and can also be manually dispatched. The schedule does not account for NSE holidays. Set repository Actions secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for scheduled Telegram delivery. Manual runs offer a dry-run option that does not need those secrets. Each run uploads a ticker error log when one exists.

Both jobs fetch the current NSE master at runtime and depend on the NSE and Yahoo endpoints being reachable from GitHub-hosted runners. Yahoo throttling, NSE access restrictions, missing symbols, or absent GitHub secrets can cause a run to fail; inspect its logs/artifacts. The live scan is a post-close daily-bar notification, not an order executor.

## Post-close Telegram scan

The scanner applies the same default entry filters as the portfolio strategy and also reports bearish structure exit signals (only relevant when held long). Entry messages include signal-close reference stop/target levels, but they are not order instructions: the next session's open can gap, so actual stop/target and quantity must be recalculated after the open. It suppresses the current day's bar before 16:00 Asia/Kolkata as potentially incomplete. Schedule it after the NSE close; Yahoo update timing can still vary. This is not a real-time quote feed, broker integration or order-management system.

Set credentials in the process environment (never in source control):

```bash
export TELEGRAM_BOT_TOKEN='...'
export TELEGRAM_CHAT_ID='...'
nse-smc scan --universe data/nse_equities.csv
```

To inspect without sending:

```bash
nse-smc scan --universe data/nse_equities.csv --dry-run
```

The Telegram API call is made only when not using `--dry-run`. Run the scheduled command in a trusted environment. For reliable production monitoring, add persistent state/deduplication, retries, observability and a licensed market-data feed; this initial workflow does not maintain an alert history or guarantee exactly-once alerts.

## Legal / licensing note

The source Pine file identifies LuxAlgo and is marked **CC BY-NC-SA 4.0**. This research port is derived from that indicator’s structure logic; attribution and applicable share-alike/non-commercial terms must be respected. If you need commercial use, obtain permission/license advice before deployment.
