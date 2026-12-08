"""Portfolio-level PDF report and export helpers."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from .portfolio import portfolio_metrics
from .strategy import StrategyRules


def _fmt(value, suffix=""):
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:,.2f}{suffix}" if isinstance(value, (int, float)) else str(value)


def create_portfolio_report(path, trades: list[dict], equity: pd.DataFrame, rules: StrategyRules,
                            initial_capital: float, metadata: dict, failures: list[dict],
                            benchmark: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = portfolio_metrics(equity, trades, initial_capital)
    benchmark_stats = None
    benchmark_series = None
    if benchmark is not None and not benchmark.empty and not equity.empty and "Close" in benchmark:
        benchmark_series = benchmark["Close"].reindex(equity.index).ffill().dropna()
        if len(benchmark_series) >= 2:
            overlap_start = benchmark_series.index[0]
            portfolio_overlap = equity.loc[overlap_start:]
            benchmark_series = benchmark_series.reindex(portfolio_overlap.index).ffill().dropna()
            portfolio_overlap = portfolio_overlap.loc[benchmark_series.index]
            if len(benchmark_series) >= 2:
                benchmark_stats = {
                    "benchmark_return_pct": (benchmark_series.iloc[-1] / benchmark_series.iloc[0] - 1) * 100,
                    "portfolio_return_pct": (portfolio_overlap["equity"].iloc[-1] / portfolio_overlap["equity"].iloc[0] - 1) * 100,
                    "excess_return_pct": ((portfolio_overlap["equity"].iloc[-1] / portfolio_overlap["equity"].iloc[0]) - (benchmark_series.iloc[-1] / benchmark_series.iloc[0])) * 100,
                }
    trade_path = path.with_suffix(".trades.csv")
    equity_path = path.with_suffix(".equity.csv")
    pd.DataFrame(trades).to_csv(trade_path, index=False)
    equity_out = equity.copy()
    if not equity_out.empty:
        equity_out.to_csv(equity_path, index_label="date")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PortfolioTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#12304a")))
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=14*mm, bottomMargin=14*mm)
    story = [Paragraph("NSE BOS / CHoCH Portfolio Strategy Report", styles["PortfolioTitle"]),
             Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Research-only, no performance guarantee", styles["Normal"]),
             Spacer(1, 4*mm)]

    metrics_rows = [["Initial capital", "Final equity", "Total return", "CAGR", "Max drawdown", "Sharpe*"],
                    [_fmt(metrics["initial_capital"]), _fmt(metrics["final_equity"]), _fmt(metrics["total_return_pct"], "%"),
                     _fmt(metrics["cagr_pct"], "%"), _fmt(metrics["max_drawdown_pct"], "%"), _fmt(metrics["sharpe"])],
                    ["Closed trades", "Win rate", "Profit factor", "Exposure", "Median holding", "Yahoo usable"],
                    [str(metrics["trades"]), _fmt(metrics["win_rate_pct"], "%"), _fmt(metrics["profit_factor"]),
                     _fmt(metrics["exposure_pct"], "%"), _fmt(metrics.get("median_holding_days", 0), " sessions"),
                     f"{metadata.get('symbols_succeeded', 0)}/{metadata.get('universe_count', 0)}"]]
    mt = Table(metrics_rows, colWidths=[29*mm, 29*mm, 28*mm, 24*mm, 29*mm, 29*mm])
    mt.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                            ("BACKGROUND", (0,2), (-1,2), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,2), (-1,2), colors.white),
                            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTNAME", (0,2), (-1,2), "Helvetica-Bold"),
                            ("FONTSIZE", (0,0), (-1,-1), 7), ("GRID", (0,0), (-1,-1), .35, colors.grey), ("ALIGN", (0,0), (-1,-1), "CENTER")]))
    story.extend([mt, Paragraph("*Daily Sharpe is a simple annualized estimate using 252 sessions and zero risk-free rate.", styles["BodyText"])])
    if benchmark_stats:
        story.append(Paragraph(
            f"Benchmark comparison over overlapping dates ({metadata.get('benchmark', '^NSEI')}): "
            f"portfolio {benchmark_stats['portfolio_return_pct']:.2f}% vs index {benchmark_stats['benchmark_return_pct']:.2f}%; "
            f"simple excess return {benchmark_stats['excess_return_pct']:.2f} percentage points.", styles["BodyText"]))
    else:
        story.append(Paragraph("Benchmark comparison unavailable for the selected period.", styles["BodyText"]))
    if metadata.get("test_start") and not equity.empty:
        cutoff = pd.Timestamp(metadata["test_start"])
        dev_curve = equity.loc[equity.index < cutoff]
        hold_curve = equity.loc[equity.index >= cutoff]
        dev_trades = [t for t in trades if pd.Timestamp(t["entry_date"]) < cutoff]
        hold_trades = [t for t in trades if pd.Timestamp(t["entry_date"]) >= cutoff]
        dev_metrics = portfolio_metrics(dev_curve, dev_trades, initial_capital)
        hold_base = float(dev_curve["equity"].iloc[-1]) if not dev_curve.empty else initial_capital
        hold_metrics = portfolio_metrics(hold_curve, hold_trades, hold_base)
        split_rows = [["Period", "Start capital", "End equity", "Return", "Max DD", "Trades", "Win rate"],
                      [f"Development (< {cutoff.date()})", f"{dev_metrics['initial_capital']:,.0f}", f"{dev_metrics['final_equity']:,.0f}", f"{dev_metrics['total_return_pct']:.2f}%", f"{dev_metrics['max_drawdown_pct']:.2f}%", str(dev_metrics['trades']), f"{dev_metrics['win_rate_pct']:.1f}%"],
                      [f"Holdout (≥ {cutoff.date()})", f"{hold_metrics['initial_capital']:,.0f}", f"{hold_metrics['final_equity']:,.0f}", f"{hold_metrics['total_return_pct']:.2f}%", f"{hold_metrics['max_drawdown_pct']:.2f}%", str(hold_metrics['trades']), f"{hold_metrics['win_rate_pct']:.1f}%"]]
        split_table = Table(split_rows, colWidths=[43*mm, 24*mm, 24*mm, 22*mm, 22*mm, 18*mm, 19*mm], repeatRows=1)
        split_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7), ("GRID", (0,0), (-1,-1), .35, colors.grey)]))
        story.extend([Paragraph(f"Chronological split at {cutoff.date()}", styles["Heading1"]), split_table,
                      Paragraph("Choose this cutoff before reviewing results. Open positions crossing the cutoff remain marked-to-market in the holdout curve; trade statistics are partitioned by entry date. This is one holdout, not walk-forward validation.", styles["BodyText"]), Spacer(1, 4*mm)])
    story.extend([Spacer(1, 4*mm), Paragraph("Rule set and execution assumptions", styles["Heading1"])])
    trigger = rules.trigger
    filter_text = (f"Long-only; bullish daily {trigger} BOS/CHoCH; weekly bullish={rules.require_weekly_bull}; "
                   f"close above SMA50={rules.require_above_sma50}; prior-volume ratio ≥ {rules.min_volume_ratio20:.2f}; "
                   f"prior average turnover ≥ ₹{rules.min_turnover20:,.0f}; close-location ≥ {rules.min_close_location:.2f}; "
                   f"relative strength filter={rules.require_relative_strength} "
                   f"(minimum {rules.min_relative_strength20:.2%} vs index).")
    assumptions = [
        ["Universe / period", f"{metadata.get('universe_count', 0)} candidate symbols; {metadata.get('start', '—')} to {metadata.get('end', 'latest')}"],
        ["Benchmark", metadata.get("benchmark", "^NSEI")],
        ["Entry filter", filter_text],
        ["Execution", "Signal at close; enter at next symbol session open; one position per name; no same-open re-entry after a held position exits."],
        ["Stops / targets", f"Swing pivot low minus {rules.stop_atr_buffer:g} ATR; fallback {rules.fallback_stop_atr:g} ATR; {rules.target_r:g}R target; max {rules.max_holding_days} sessions; bearish structure exit at next open."],
        ["Position sizing", f"Risk budget {rules.risk_fraction:.2%} of current portfolio equity per entry; cap {rules.max_position_fraction:.1%} equity per name; max {rules.max_positions} concurrent names; cash-only."],
        ["Friction", f"{rules.cost_bps_per_side:g} bps estimated costs and {rules.slippage_bps_per_side:g} bps slippage per side; not a full Indian statutory-fee model."],
        ["Risk handling", "Gaps through stops fill at open; if stop and target touch in one bar, stop is assumed first; integer shares; no borrowing."],
    ]
    at = Table([["Item", "Value"]] + assumptions, colWidths=[38*mm, 132*mm], repeatRows=1)
    at.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7),
                            ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#ccd5dd")), ("VALIGN", (0,0), (-1,-1), "TOP"),
                            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")])]))
    story.extend([at, Spacer(1, 4*mm)])

    if not equity.empty:
        plot_path = path.with_suffix(".equity.png")
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        if benchmark_stats and benchmark_series is not None:
            overlap_start = benchmark_series.index[0]
            portfolio_overlap = equity.loc[overlap_start:].reindex(benchmark_series.index)
            base_equity = float(portfolio_overlap["equity"].iloc[0])
            base_benchmark = float(benchmark_series.iloc[0])
            ax.plot(pd.to_datetime(benchmark_series.index), portfolio_overlap["equity"] / base_equity * 100, label="Strategy", color="#1b7891", linewidth=1.35)
            ax.plot(pd.to_datetime(benchmark_series.index), benchmark_series / base_benchmark * 100, label="^NSEI", color="#d87937", linewidth=1.15)
            ax.set_ylabel("Growth of 100")
            ax.legend()
            ax.set_title("Portfolio vs benchmark (overlapping dates, rebased)")
        else:
            ax.plot(pd.to_datetime(equity.index), equity["equity"], color="#1b7891", linewidth=1.35)
            ax.set_title("Daily marked-to-market portfolio equity")
            ax.set_ylabel("INR")
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=145)
        plt.close(fig)
        story.extend([Image(str(plot_path), width=168*mm, height=73*mm), Paragraph("Yearly performance", styles["Heading1"])])
        year_ends = equity["equity"].groupby(equity.index.year).last()
        first_year = int(equity.index[0].year)
        yearly_rows = [["Year", "Return", "Year-end equity"]]
        previous = initial_capital
        for year, value in year_ends.items():
            if int(year) == first_year:
                year_return = value / initial_capital - 1
            else:
                year_return = value / previous - 1 if previous else 0
            yearly_rows.append([str(year), f"{year_return*100:.2f}%", f"{value:,.2f}"])
            previous = value
        yt = Table(yearly_rows, colWidths=[35*mm, 45*mm, 50*mm], repeatRows=1)
        yt.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), .35, colors.grey)]))
        story.append(yt)

    story.extend([PageBreak(), Paragraph("Trade ledger (first 200 trades)", styles["Heading1"])])
    ledger = [["Ticker", "Entry", "Exit", "Shares", "Net PnL", "Net %", "Days", "Reason"]]
    for trade in sorted(trades, key=lambda t: t["entry_date"])[:200]:
        ledger.append([trade["symbol"], str(trade["entry_date"])[:10], str(trade["exit_date"])[:10], str(trade["shares"]),
                       f"{trade['net_pnl']:,.0f}", f"{trade['net_return_pct']:.2f}", str(trade["holding_days"]), trade["exit_reason"]])
    ledger_table = Table(ledger, colWidths=[23*mm, 23*mm, 23*mm, 17*mm, 26*mm, 20*mm, 15*mm, 27*mm], repeatRows=1)
    ledger_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 6.5), ("GRID", (0,0), (-1,-1), .3, colors.grey), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")])]))
    story.append(ledger_table)
    story.extend([Spacer(1, 5*mm), Paragraph("Interpretation and data limitations", styles["Heading1"])])
    notes = [
        "The filter values are a transparent baseline, not parameters empirically proven to predict rallies. A backtest result is not a promise of future returns.",
        "Yahoo Finance is an unofficial feed. Historical membership, delisted securities, corporate actions, liquidity, market impact, exchange circuits and order queues are not fully modeled.",
        "Current NSE master constituents used historically cause survivorship bias. This portfolio simulator has no sector constraints, corporate-action cash accounting or point-in-time universe reconstruction.",
        "Estimated costs/slippage are configurable approximations. Tax, brokerage plan, STT, exchange charges, GST, stamp duty and slippage vary by instrument, broker and date.",
        "Use the trade and equity CSVs to inspect execution assumptions. Hold out later periods and compare filter ablations before making any live decision.",
        f"Yahoo download failures: {len(failures)}. See the adjacent failures CSV for ticker-level detail.",
    ]
    for note in notes:
        story.append(Paragraph("• " + note, styles["BodyText"]))
        story.append(Spacer(1, 1.5*mm))
    doc.build(story)
    return path
