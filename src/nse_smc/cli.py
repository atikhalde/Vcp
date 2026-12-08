"""Command-line entry point: backtest and post-close Telegram scanner."""
from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import os
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

from .backtest import BacktestConfig, simulate_symbol
from .data import download_history, load_universe
from .factor_report import create_factor_report
from .factors import extract_events, summarize_factors
from .portfolio import run_portfolio
from .portfolio_report import create_portfolio_report
from .report import create_report
from .strategy import StrategyRules, add_strategy_fields, initial_stop_target
from .structure import make_signals

IST = ZoneInfo("Asia/Kolkata")


def _config(args):
    return BacktestConfig(
        trigger=args.trigger, take_profit_r=args.target_r,
        max_holding_days=args.max_holding, cost_bps_per_side=args.cost_bps,
        slippage_bps_per_side=args.slippage_bps,
    )


def _fetch_one(symbol, start, end):
    return symbol, download_history(symbol, start, end)


def cmd_universe(args):
    """Fetch the current NSE equity master CSV; Yahoo history coverage is separate."""
    urls = args.url or [
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (compatible; nse-smc-research/0.1)",
               "Accept": "text/csv,text/plain,*/*", "Referer": "https://www.nseindia.com/"}
    last_error = None
    for url in urls:
        try:
            request = Request(url, headers=headers)
            with urlopen(request, timeout=30) as response:
                content = response.read()
            table = pd.read_csv(io.BytesIO(content))
            symbol_col = next((c for c in table.columns if str(c).strip().lstrip("\ufeff").upper() == "SYMBOL"), None)
            if symbol_col is None or table.empty:
                raise ValueError("response is not an NSE equity master CSV with a SYMBOL column")
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(output, index=False)
            print(f"Saved {len(table)} official NSE master rows to {output} (source: {url})")
            print("Review instrument/series types and Yahoo .NS coverage before treating this as a tradable stock universe.")
            return 0
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not fetch NSE equity master. Download it manually and pass the CSV to --universe. Last error: {last_error}")


def cmd_backtest(args):
    symbols = load_universe(args.universe)
    cfg = _config(args)
    trades, failures, successes = [], [], 0
    print(f"Downloading {len(symbols)} NSE tickers ({args.start} to {args.end or 'latest'}), workers={args.workers}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(_fetch_one, s, args.start, args.end): s for s in symbols}
        for n, future in enumerate(as_completed(jobs), 1):
            symbol = jobs.pop(future)
            try:
                _, bars = future.result()
                if len(bars) < max(args.swing_size + 2, 30):
                    raise ValueError(f"only {len(bars)} daily bars; insufficient for requested swing window")
                signals = make_signals(bars, args.swing_size, args.internal_size, args.weekly_size)
                trades.extend(simulate_symbol(symbol, signals, cfg))
                successes += 1
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})
            if n % 25 == 0 or n == len(symbols):
                print(f"Processed {n}/{len(symbols)} · usable {successes} · failures {len(failures)} · trades {len(trades)}")
    metadata = {"universe_count": len(symbols), "symbols_succeeded": successes,
                "start": args.start, "end": args.end or "latest", "test_start": args.test_start}
    output = create_report(args.output, trades, cfg, metadata, failures)
    if failures:
        pd.DataFrame(failures).to_csv(Path(args.output).with_suffix(".failures.csv"), index=False)
    print(f"Report: {output} | trades: {len(trades)} | failures: {len(failures)}")
    return 0 if successes else 2


def cmd_factors(args):
    symbols = load_universe(args.universe)
    benchmark = None
    benchmark_error = None
    try:
        _, benchmark = download_history(args.benchmark, args.start, args.end)
    except Exception as exc:
        benchmark_error = str(exc)
        print(f"Benchmark unavailable ({args.benchmark}): {exc}; relative-strength features will be blank.", file=sys.stderr)

    observations, failures, successes = [], [], 0
    print(f"Scanning {len(symbols)} candidate tickers for bullish BOS/CHoCH events ({args.start} to {args.end or 'latest'})")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(_fetch_one, symbol, args.start, args.end): symbol for symbol in symbols}
        for n, future in enumerate(as_completed(jobs), 1):
            symbol = jobs.pop(future)
            try:
                _, bars = future.result()
                if len(bars) < 62:
                    raise ValueError(f"only {len(bars)} daily bars; at least 62 are needed for the 60-session event horizon")
                signal_frame = make_signals(bars, args.swing_size, args.internal_size, args.weekly_size)
                observations.extend(extract_events(symbol, bars, signal_frame, benchmark))
                successes += 1
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})
            if n % 25 == 0 or n == len(symbols):
                print(f"Scanned {n}/{len(symbols)} · usable {successes} · failures {len(failures)} · events {len(observations)}")

    events = pd.DataFrame(observations)
    factor_table = summarize_factors(events, bins=args.bins)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(output.with_suffix(".events.csv"), index=False)
    factor_table.to_csv(output.with_suffix(".factors.csv"), index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output.with_suffix(".failures.csv"), index=False)
    metadata = {"universe_count": len(symbols), "symbols_succeeded": successes,
                "start": args.start, "end": args.end or "latest", "failure_count": len(failures),
                "benchmark": args.benchmark, "benchmark_error": benchmark_error,
                "min_bucket_n": args.min_bucket_n}
    report = create_factor_report(output, events, factor_table, metadata)
    print(f"Factor PDF: {report} | events: {len(events)} | usable symbols: {successes}/{len(symbols)} | failures: {len(failures)}")
    print(f"Data: {output.with_suffix('.events.csv')} | factor buckets: {output.with_suffix('.factors.csv')}")
    return 0 if successes else 2


def _portfolio_rules(args) -> StrategyRules:
    return StrategyRules(
        trigger=args.trigger,
        require_weekly_bull=not args.no_weekly_filter,
        require_above_sma50=not args.no_sma50_filter,
        min_volume_ratio20=args.min_volume_ratio,
        min_turnover20=args.min_turnover20,
        min_close_location=args.min_close_location,
        min_relative_strength20=args.min_rs20,
        require_relative_strength=not args.no_rs_filter,
        target_r=args.target_r,
        max_holding_days=args.max_holding,
        stop_atr_buffer=args.stop_atr_buffer,
        fallback_stop_atr=args.fallback_stop_atr,
        max_stop_pct=args.max_stop_pct,
        risk_fraction=args.risk_fraction,
        max_position_fraction=args.max_position_fraction,
        max_positions=args.max_positions,
        cost_bps_per_side=args.cost_bps,
        slippage_bps_per_side=args.slippage_bps,
    )


def cmd_portfolio_backtest(args):
    symbols = load_universe(args.universe)
    rules = _portfolio_rules(args)
    benchmark = None
    try:
        _, benchmark = download_history(args.benchmark, args.start, args.end)
    except Exception as exc:
        if rules.require_relative_strength:
            raise RuntimeError(f"Benchmark {args.benchmark} is required for the default relative-strength filter. Use --no-rs-filter to run without it. Error: {exc}") from exc
        print(f"Benchmark unavailable ({args.benchmark}); continuing without relative-strength filter.", file=sys.stderr)

    frames, failures = {}, []
    print(f"Preparing portfolio backtest for {len(symbols)} candidate Yahoo tickers")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(_fetch_one, symbol, args.start, args.end): symbol for symbol in symbols}
        for n, future in enumerate(as_completed(jobs), 1):
            symbol = jobs.pop(future)
            try:
                _, bars = future.result()
                if len(bars) < max(62, args.swing_size + 2):
                    raise ValueError(f"only {len(bars)} daily bars; insufficient history")
                structures = make_signals(bars, args.swing_size, args.internal_size, args.weekly_size)
                prepared = add_strategy_fields(structures, benchmark, rules)
                keep = ["Open", "High", "Low", "Close", "strategy_entry", "strategy_bull_event", "strategy_bear_event",
                        "strategy_atr14", "swing_pivot_low", "internal_pivot_low", "weekly_bias",
                        "strategy_volume_ratio20", "strategy_relative_strength20", "strategy_rank_rs", "strategy_rank_volume"]
                prepared = prepared[keep].copy()
                prepared["strategy_bull_event"] = prepared["strategy_bull_event"].astype("category")
                prepared["strategy_bear_event"] = prepared["strategy_bear_event"].astype("category")
                frames[symbol] = prepared
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})
            if n % 25 == 0 or n == len(symbols):
                print(f"Prepared {n}/{len(symbols)} · usable {len(frames)} · failures {len(failures)}")

    trades, equity, metrics = run_portfolio(frames, rules, args.initial_capital)
    output = Path(args.output)
    metadata = {"universe_count": len(symbols), "symbols_succeeded": len(frames),
                "start": args.start, "end": args.end or "latest", "benchmark": args.benchmark,
                "test_start": args.test_start}
    report_path = create_portfolio_report(output, trades, equity, rules, args.initial_capital, metadata, failures, benchmark)
    if failures:
        pd.DataFrame(failures).to_csv(output.with_suffix(".failures.csv"), index=False)
    print(f"Portfolio report: {report_path} | trades: {len(trades)} | final equity: {metrics.get('final_equity', args.initial_capital):,.2f} | failures: {len(failures)}")
    return 0 if frames else 2


def _telegram(message: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in the environment")
    payload = urlencode({"chat_id": chat_id, "text": message, "disable_web_page_preview": "true"}).encode()
    request = Request(f"https://api.telegram.org/bot{token}/sendMessage", data=payload, method="POST")
    with urlopen(request, timeout=20) as response:
        body = response.read().decode("utf-8", errors="replace")
        if response.status != 200 or '"ok":true' not in body:
            raise RuntimeError(f"Telegram API rejected message: HTTP {response.status}: {body[:300]}")


def _chunk_message(header: str, lines: list[str], max_chars: int = 3500) -> list[str]:
    """Keep Telegram messages below its usual 4096-character limit."""
    messages, current = [], header
    for line in lines:
        candidate = current + "\n" + line
        if len(candidate) > max_chars and current != header:
            messages.append(current)
            current = header + "\n(continued)"
            candidate = current + "\n" + line
        current = candidate
    messages.append(current)
    return messages


def cmd_scan(args):
    symbols = load_universe(args.universe)
    now = datetime.now(IST)
    start = (now - timedelta(days=args.lookback_days)).date().isoformat()
    scan_rules = StrategyRules(
        trigger=args.trigger, require_weekly_bull=not args.no_weekly_filter,
        require_above_sma50=not args.no_sma50_filter,
        min_volume_ratio20=args.min_volume_ratio, min_turnover20=args.min_turnover20,
        min_close_location=args.min_close_location,
        require_relative_strength=not args.no_rs_filter,
        min_relative_strength20=args.min_rs20,
        target_r=args.target_r,
    )
    benchmark = None
    try:
        _, benchmark = download_history(args.benchmark, start, None)
    except Exception as exc:
        if scan_rules.require_relative_strength:
            raise RuntimeError(f"Benchmark {args.benchmark} required for live relative-strength filter; use --no-rs-filter to proceed without it: {exc}") from exc
    # Yahoo daily candles for today are treated as incomplete until after 16:00 IST.
    may_use_today = now.hour >= 16
    alerts, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(_fetch_one, s, start, None): s for s in symbols}
        for n, future in enumerate(as_completed(jobs), 1):
            symbol = jobs.pop(future)
            try:
                _, bars = future.result()
                if bars.empty:
                    continue
                latest_date = bars.index[-1].date()
                if latest_date == now.date() and not may_use_today:
                    bars = bars.iloc[:-1]
                if bars.empty:
                    continue
                signals = make_signals(bars, args.swing_size, args.internal_size, args.weekly_size)
                signals = add_strategy_fields(signals, benchmark, scan_rules)
                last = signals.iloc[-1]
                if bool(last.get("strategy_entry", False)):
                    reference_levels = initial_stop_target(float(last["Close"]), last, scan_rules)
                    level_text = (f"signal-close reference stop {reference_levels[0]:.2f} / target {reference_levels[1]:.2f}; "
                                  "recalculate with next-session-open fill") if reference_levels else "risk stop exceeds configured cap"
                    alerts.append(
                        f"ENTRY CANDIDATE {symbol}: bullish {last['strategy_bull_event']} | "
                        f"close {last['Close']:.2f} | vol x{last['strategy_volume_ratio20']:.2f} | "
                        f"20d RS {last['strategy_relative_strength20']:.2%} | "
                        f"completed-week bias {int(last['weekly_bias']):+d} | signal bar {signals.index[-1].date()} | "
                        f"{level_text}; quantity must be calculated from live portfolio risk"
                    )
                bear_event = last.get("strategy_bear_event", "")
                if bear_event in {"BOS", "CHoCH"}:
                    alerts.append(f"EXIT SIGNAL {symbol}: bearish {bear_event} | close {last['Close']:.2f} | bar {signals.index[-1].date()} | applies only if held long")
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})
            if n % 50 == 0:
                print(f"Scanned {n}/{len(symbols)}")
    header = f"NSE BOS/CHoCH post-close scan · {now.strftime('%Y-%m-%d %H:%M IST')}\nYahoo Finance data; informational only, not an execution feed."
    messages = _chunk_message(header, alerts if alerts else ["No qualifying bullish signals."])
    if args.dry_run:
        print("\n\n--- next Telegram message ---\n\n".join(messages))
    else:
        for message in messages:
            _telegram(message)
        print(f"Sent Telegram scan: {len(alerts)} alerts in {len(messages)} message(s); {len(failures)} data errors")
    if failures:
        error_path = Path(args.errors)
        error_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(error_path, index=False)
        print(f"Data errors: {error_path}", file=sys.stderr)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="nse-smc", description="NSE daily/weekly BOS-CHoCH research workflow")
    subs = parser.add_subparsers(dest="command", required=True)
    univ = subs.add_parser("universe", help="download the current NSE equity master CSV")
    univ.add_argument("--output", default="data/nse_equities.csv")
    univ.add_argument("--url", action="append", help="override master CSV URL; repeat for fallbacks")
    univ.set_defaults(func=cmd_universe)
    bt = subs.add_parser("backtest", help="download Yahoo daily history and produce a PDF research report")
    bt.add_argument("--universe", required=True, help="CSV with symbol/ticker/NSE_symbol column; raw NSE symbols become .NS")
    bt.add_argument("--start", default="2010-01-01")
    bt.add_argument("--end", default=None, help="exclusive Yahoo end date")
    bt.add_argument("--test-start", default=None, help="date (YYYY-MM-DD) dividing earlier development trades from later holdout trades")
    bt.add_argument("--output", default="reports/nse_bos_choch_backtest.pdf")
    bt.add_argument("--workers", type=int, default=5)
    bt.add_argument("--swing-size", type=int, default=50)
    bt.add_argument("--internal-size", type=int, default=5)
    bt.add_argument("--weekly-size", type=int, default=10)
    _add_strategy_args(bt)
    bt.set_defaults(func=cmd_backtest)

    pt = subs.add_parser("portfolio-backtest", help="run the full long-only cash portfolio strategy across the universe")
    pt.add_argument("--universe", required=True)
    pt.add_argument("--start", default="2010-01-01")
    pt.add_argument("--end", default=None)
    pt.add_argument("--test-start", default=None, help="optional untouched holdout start date")
    pt.add_argument("--output", default="reports/nse_smc_portfolio.pdf")
    pt.add_argument("--benchmark", default="^NSEI")
    pt.add_argument("--workers", type=int, default=5)
    pt.add_argument("--initial-capital", type=float, default=1_000_000)
    pt.add_argument("--swing-size", type=int, default=50)
    pt.add_argument("--internal-size", type=int, default=5)
    pt.add_argument("--weekly-size", type=int, default=10)
    pt.add_argument("--trigger", choices=["swing", "internal", "either"], default="swing")
    pt.add_argument("--no-weekly-filter", action="store_true")
    pt.add_argument("--no-sma50-filter", action="store_true")
    pt.add_argument("--min-volume-ratio", type=float, default=1.2)
    pt.add_argument("--min-turnover20", type=float, default=10_000_000, help="minimum prior average daily traded value in INR (0 disables)")
    pt.add_argument("--min-close-location", type=float, default=0.65)
    pt.add_argument("--min-rs20", type=float, default=0.0, help="minimum 20-session excess return vs benchmark")
    pt.add_argument("--no-rs-filter", action="store_true", help="disable required benchmark relative-strength filter")
    pt.add_argument("--target-r", type=float, default=2.0)
    pt.add_argument("--max-holding", type=int, default=20)
    pt.add_argument("--stop-atr-buffer", type=float, default=0.25)
    pt.add_argument("--fallback-stop-atr", type=float, default=2.0)
    pt.add_argument("--max-stop-pct", type=float, default=0.15)
    pt.add_argument("--risk-fraction", type=float, default=0.005)
    pt.add_argument("--max-position-fraction", type=float, default=0.10)
    pt.add_argument("--max-positions", type=int, default=10)
    pt.add_argument("--cost-bps", type=float, default=30.0)
    pt.add_argument("--slippage-bps", type=float, default=5.0)
    pt.set_defaults(func=cmd_portfolio_backtest)

    fa = subs.add_parser("factors", help="study factors associated with large rallies after bullish BOS/CHoCH events")
    fa.add_argument("--universe", required=True)
    fa.add_argument("--start", default="2010-01-01")
    fa.add_argument("--end", default=None)
    fa.add_argument("--output", default="reports/nse_bos_choch_factors.pdf")
    fa.add_argument("--benchmark", default="^NSEI", help="Yahoo Finance index ticker for relative strength")
    fa.add_argument("--workers", type=int, default=5)
    fa.add_argument("--swing-size", type=int, default=50)
    fa.add_argument("--internal-size", type=int, default=5)
    fa.add_argument("--weekly-size", type=int, default=10)
    fa.add_argument("--bins", type=int, default=5)
    fa.add_argument("--min-bucket-n", type=int, default=30, help="minimum sample in each bucket before factor lift is ranked")
    fa.set_defaults(func=cmd_factors)

    sc = subs.add_parser("scan", help="scan latest completed daily bars and optionally send Telegram alerts")
    sc.add_argument("--universe", required=True)
    sc.add_argument("--lookback-days", type=int, default=1500)
    sc.add_argument("--workers", type=int, default=5)
    sc.add_argument("--swing-size", type=int, default=50)
    sc.add_argument("--internal-size", type=int, default=5)
    sc.add_argument("--weekly-size", type=int, default=10)
    sc.add_argument("--trigger", choices=["swing", "internal", "either"], default="swing")
    sc.add_argument("--benchmark", default="^NSEI")
    sc.add_argument("--no-weekly-filter", action="store_true")
    sc.add_argument("--no-sma50-filter", action="store_true")
    sc.add_argument("--min-volume-ratio", type=float, default=1.2)
    sc.add_argument("--min-turnover20", type=float, default=10_000_000)
    sc.add_argument("--min-close-location", type=float, default=0.65)
    sc.add_argument("--min-rs20", type=float, default=0.0)
    sc.add_argument("--no-rs-filter", action="store_true")
    sc.add_argument("--target-r", type=float, default=2.0)
    sc.add_argument("--dry-run", action="store_true", help="print alert text without sending to Telegram")
    sc.add_argument("--errors", default="reports/scan_errors.csv")
    sc.set_defaults(func=cmd_scan)
    return parser


def _add_strategy_args(parser):
    parser.add_argument("--trigger", choices=["swing", "internal", "either"], default="swing")
    parser.add_argument("--target-r", type=float, default=2.0)
    parser.add_argument("--max-holding", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=30.0, help="estimated transaction costs per side")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="estimated slippage per side")


def main():
    args = build_parser().parse_args()
    if getattr(args, "workers", 1) < 1:
        raise SystemExit("--workers must be >= 1")
    if args.command == "factors" and (args.bins < 2 or args.min_bucket_n < 1):
        raise SystemExit("--bins must be >= 2 and --min-bucket-n must be >= 1")
    if args.command == "portfolio-backtest" and args.initial_capital <= 0:
        raise SystemExit("--initial-capital must be positive")
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
