"""PDF and CSV outputs for a reproducible research run."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import math
import tempfile
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from .backtest import summarize


def _fmt(value, suffix=""):
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if isinstance(value, float):
        return f"{value:,.2f}{suffix}"
    return str(value)


def create_report(output: str | Path, trades: list[dict], config, metadata: dict,
                  failures: list[dict] | None = None) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trade_df = pd.DataFrame(trades)
    summary = summarize(trades)
    failures = failures or []
    if not trade_df.empty:
        trade_df.to_csv(output.with_suffix(".trades.csv"), index=False)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#12304a")))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=16*mm, bottomMargin=16*mm)
    story = [Paragraph("NSE BOS / CHoCH Strategy Research Report", styles["Cover"]),
             Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Research only; not investment advice", styles["Small"]),
             Spacer(1, 5*mm), Paragraph("Run definition", styles["Heading1"])]
    meta_rows = [["Field", "Value"], ["Universe requested", str(metadata.get("universe_count", "—"))],
                 ["Symbols with usable history", str(metadata.get("symbols_succeeded", "—"))],
                 ["Date range", f"{metadata.get('start', '—')} to {metadata.get('end', 'latest')}"],
                 ["Holdout cutoff", metadata.get("test_start") or "Not specified; full-period results are not out-of-sample"],
                 ["Yahoo data mode", "Daily OHLC, auto-adjusted; bars/coverage vary by symbol"],
                 ["Direction / sizing", "Long-only; per-symbol trade returns, no shared portfolio sizing"],
                 ["Entry / exit execution", "Signal on close; market fill at next session open"],
                 ["Weekly filter", "Last completed weekly swing bias only"],
                 ["Signal", f"{config.trigger} bullish BOS/CHoCH; weekly bias must be bullish"],
                 ["Stop / target", f"Confirmed swing low less {config.stop_atr_buffer:g} ATR; fallback {config.fallback_stop_atr:g} ATR; target {config.take_profit_r:g}R"],
                 ["Exit / holding", f"Bearish structure exit enabled={config.exit_on_bearish_structure}; max {config.max_holding_days} sessions"],
                 ["Trading frictions", f"{config.cost_bps_per_side:g} bps costs + {config.slippage_bps_per_side:g} bps slippage per side"],
                 ["Stop/target same-day conflict", "Stop-first conservative assumption"],
                 ["Rejected entries", f"Risk stop distance above {config.max_stop_pct:.0%} are skipped"]]
    table = Table(meta_rows, colWidths=[47*mm, 125*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                               ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8),
                               ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#ccd5dd")), ("VALIGN", (0,0), (-1,-1), "TOP"),
                               ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")]),
                               ("LEFTPADDING", (0,0), (-1,-1), 6), ("RIGHTPADDING", (0,0), (-1,-1), 6)]))
    story.extend([table, Spacer(1, 5*mm), Paragraph("Pooled trade statistics", styles["Heading1"])])
    stats_rows = [["Trades", "Win rate", "Mean net trade", "Profit factor", "Trade-sequence DD*", "Median hold"]]
    stats_rows.append([summary["trades"], _fmt(summary["win_rate_pct"], "%"), _fmt(summary["avg_net_return_pct"], "%"),
                       _fmt(summary["profit_factor"]), _fmt(summary["max_trade_drawdown_pct"], "%"), _fmt(summary["median_holding_days"], " sessions")])
    st = Table(stats_rows, colWidths=[20*mm, 25*mm, 30*mm, 25*mm, 34*mm, 34*mm])
    st.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7),
                            ("GRID", (0,0), (-1,-1), .4, colors.grey), ("ALIGN", (0,0), (-1,-1), "CENTER"),
                            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f2f6f8")])]))
    story.extend([st, Paragraph("*Trade-sequence drawdown compounds each trade return in exit-date order with equal weight; it is not a capital-constrained portfolio backtest.", styles["Small"]), Spacer(1, 3*mm)])
    if metadata.get("test_start"):
        cutoff = pd.Timestamp(metadata["test_start"])
        development = [r for r in trades if pd.Timestamp(r["entry_date"]) < cutoff]
        holdout = [r for r in trades if pd.Timestamp(r["entry_date"]) >= cutoff]
        development_stats, holdout_stats = summarize(development), summarize(holdout)
        split_rows = [["Entry-date period", "Trades", "Win rate", "Mean net", "Profit factor", "Trade-seq. DD"]]
        for label, stats in ((f"Before {cutoff.date()} (development)", development_stats), (f"From {cutoff.date()} (holdout)", holdout_stats)):
            split_rows.append([label, stats["trades"], _fmt(stats["win_rate_pct"], "%"), _fmt(stats["avg_net_return_pct"], "%"), _fmt(stats["profit_factor"]), _fmt(stats["max_trade_drawdown_pct"], "%")])
        split_table = Table(split_rows, colWidths=[50*mm, 18*mm, 24*mm, 27*mm, 25*mm, 30*mm], repeatRows=1)
        split_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7), ("GRID", (0,0), (-1,-1), .35, colors.grey), ("ALIGN", (1,0), (-1,-1), "CENTER")]))
        story.extend([Paragraph("Chronological development / holdout split", styles["Heading2"]), split_table, Paragraph("The cutoff must be chosen before reviewing results. This is a single holdout, not a walk-forward study; trades are partitioned by entry date.", styles["Small"]), Spacer(1, 3*mm)])

    if not trade_df.empty:
        plot_path = output.with_suffix(".equity.png")
        ordered = trade_df.sort_values("exit_date")
        equity = (1 + ordered["net_return_pct"].astype(float)/100).cumprod()
        fig, ax = plt.subplots(figsize=(8, 3.1))
        ax.plot(pd.to_datetime(ordered["exit_date"]), equity, color="#1b7891", linewidth=1.5)
        ax.set_title("Equal-weight compounded trade sequence (diagnostic only)")
        ax.set_ylabel("Growth of 1.0")
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        story.extend([Spacer(1, 2*mm), Image(str(plot_path), width=170*mm, height=65*mm), Paragraph("Per-symbol results", styles["Heading1"])])
        by_symbol = trade_df.groupby("symbol").agg(trades=("net_return_pct", "size"), win_rate=("net_return_pct", lambda x: (x > 0).mean()*100), mean_net=("net_return_pct", "mean"), total_net=("net_return_pct", "sum"))
        by_symbol = by_symbol.sort_values("mean_net", ascending=False).head(18)
        rows = [["Ticker", "Trades", "Win rate", "Mean net", "Sum of trade returns"]]
        rows.extend([[str(idx), int(r.trades), f"{r.win_rate:.1f}%", f"{r.mean_net:.2f}%", f"{r.total_net:.2f}%"] for idx, r in by_symbol.iterrows()])
        t = Table(rows, colWidths=[45*mm, 24*mm, 30*mm, 32*mm, 40*mm], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                               ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8),
                               ("GRID", (0,0), (-1,-1), .35, colors.grey), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")])]))
        story.append(t)
        story.extend([Spacer(1, 3*mm), Paragraph("Outcomes by signal and exit", styles["Heading2"])])
        grouped = trade_df.groupby(["entry_signal", "exit_reason"]).agg(
            trades=("net_return_pct", "size"),
            win_rate=("net_return_pct", lambda x: (x > 0).mean()*100),
            mean_net=("net_return_pct", "mean"),
            median_hold=("holding_days", "median"),
        ).sort_values("trades", ascending=False).head(16)
        group_rows = [["Entry event", "Exit reason", "Trades", "Win rate", "Mean net", "Median days"]]
        group_rows.extend([[str(signal), str(reason), int(r.trades), f"{r.win_rate:.1f}%", f"{r.mean_net:.2f}%", f"{r.median_hold:.1f}"] for (signal, reason), r in grouped.iterrows()])
        gt = Table(group_rows, colWidths=[27*mm, 42*mm, 20*mm, 25*mm, 30*mm, 25*mm], repeatRows=1)
        gt.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#24617f")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 7), ("GRID", (0,0), (-1,-1), .35, colors.grey), ("ALIGN", (2,0), (-1,-1), "CENTER"), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")])]))
        story.append(gt)

        story.extend([PageBreak(), Paragraph("Trade ledger (first 150 rows)", styles["Heading1"])])
        ledger = [["Ticker", "Entry", "Exit", "Entry px", "Exit px", "Net %", "Days", "Reason"]]
        for _, r in trade_df.sort_values("entry_date").head(150).iterrows():
            ledger.append([str(r.symbol), str(r.entry_date)[:10], str(r.exit_date)[:10], f"{r.entry_price:.2f}", f"{r.exit_price:.2f}", f"{r.net_return_pct:.2f}", str(r.holding_days), str(r.exit_reason)])
        led = Table(ledger, colWidths=[22*mm, 24*mm, 24*mm, 21*mm, 21*mm, 20*mm, 14*mm, 28*mm], repeatRows=1)
        led.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                 ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 6.5),
                                 ("GRID", (0,0), (-1,-1), .3, colors.grey), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")])]))
        story.append(led)
    else:
        story.append(Paragraph("No trades were generated with this universe, period and rule set. This is a result, not proof of data/strategy correctness; inspect coverage and signal settings.", styles["BodyText"]))

    story.extend([Spacer(1, 5*mm), Paragraph("Data quality and interpretation", styles["Heading1"])])
    failure_summary = "; ".join("{}: {}".format(x.get("symbol"), x.get("error")) for x in failures[:8]) if failures else "None recorded."
    caveats = [
        "This is a research backtest, not a recommendation or a promise of future performance. A high historical win rate can coexist with poor expectancy or severe tail risk.",
        "Yahoo Finance is an unofficial data source, not an execution or guaranteed real-time feed. Coverage, delisted-stock history, corporate actions, and timestamps can vary. NSE symbol CSV completeness and historical membership are not inferred by Yahoo.",
        "No historical constituent membership correction is applied unless the supplied universe is point-in-time. A present-day full-market list used for the entire history creates survivorship/selection bias.",
        "This simulation is per-symbol and does not model shared capital, overlapping-position constraints, taxes in full detail, circuit limits, liquidity/market impact, auction fills, or order queue. Costs are configurable approximations.",
        "Parameters have not been optimized or validated out of sample by this report generator. Reserve an untouched test period and use walk-forward analysis before drawing conclusions.",
        f"Data download failures: {len(failures)}. {failure_summary}",
    ]
    for item in caveats:
        story.append(Paragraph("• " + item, styles["Small"]))
        story.append(Spacer(1, 1.5*mm))
    doc.build(story)
    return output
