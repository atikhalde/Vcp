"""PDF report for descriptive BOS/CHoCH post-breakout factor research."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak


def _table(rows, widths, font=7):
    result = Table(rows, colWidths=widths, repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12304a")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), font),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#ccd5dd")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f6f8")]),
    ]))
    return result


def create_factor_report(path, events: pd.DataFrame, factor_table: pd.DataFrame, metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="FactorTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#12304a")))
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), rightMargin=15*mm, leftMargin=15*mm, topMargin=13*mm, bottomMargin=13*mm)
    story = [Paragraph("NSE BOS / CHoCH Breakout Factor Study", styles["FactorTitle"]),
             Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Descriptive event study, not a trading recommendation", styles["Normal"]), Spacer(1, 5*mm)]

    n_events = len(events)
    win20 = float(events["rally_20pct_60d"].mean()*100) if n_events and "rally_20pct_60d" in events else 0.0
    rows = [["Universe requested", "Yahoo history usable", "Break events", "20%+ 60d MFE rate", "Date range"],
            [str(metadata.get("universe_count", "—")), str(metadata.get("symbols_succeeded", "—")), str(n_events), f"{win20:.1f}%", f"{metadata.get('start', '—')} – {metadata.get('end', 'latest')}"]]
    story.extend([_table(rows, [43*mm, 43*mm, 35*mm, 43*mm, 70*mm], 8), Spacer(1, 4*mm), Paragraph("Outcome and feature definitions", styles["Heading1"])])
    story.append(Paragraph(
        "Each observation is a bullish swing or internal BOS/CHoCH. Entry is the next session open. "
        "A ‘rally’ means the highest daily high during the next 60 sessions reaches at least 20% above that entry; "
        "it is a maximum-favorable-excursion label, not a realizable exit return. The dataset also stores 10%/30% rally labels, "
        "5/10/20/40/60-session forward close returns, MFE and MAE. Features measured at the breakout include prior weekly bias, "
        "prior trend bias, event type, volume ratio, prior average turnover, ATR%, ATR compression, prior 20-session range, breakout candle range/ATR, "
        "close location, gap, pre-event momentum, distance through the broken pivot, price vs moving averages, and relative strength vs ^NSEI when available.", styles["BodyText"]))
    story.extend([Spacer(1, 3*mm), Paragraph("Strongest descriptive bucket spreads", styles["Heading1"])])

    ranked = []
    if not factor_table.empty:
        for factor, group in factor_table.groupby("factor"):
            reliable = group[group["n"] >= int(metadata.get("min_bucket_n", 30))]
            if len(reliable) >= 2:
                low = reliable.loc[reliable["rally_rate_pct"].idxmin()]
                high = reliable.loc[reliable["rally_rate_pct"].idxmax()]
                ranked.append((factor, float(high["rally_rate_pct"]-low["rally_rate_pct"]), high, low))
    ranked.sort(key=lambda x: x[1], reverse=True)
    ranking_rows = [["Factor", "Spread (pp)", "Higher-rate bucket", "Rate / n", "Lower-rate bucket", "Rate / n", "Spearman r"]]
    for factor, spread, high, low in ranked[:14]:
        corr_vals = factor_table.loc[factor_table["factor"] == factor, "spearman_r"].dropna()
        corr = f"{corr_vals.iloc[0]:.2f}" if len(corr_vals) else "—"
        ranking_rows.append([str(factor), f"{spread:.1f}", str(high["bucket"]), f"{high['rally_rate_pct']:.1f}% / {int(high['n'])}", str(low["bucket"]), f"{low['rally_rate_pct']:.1f}% / {int(low['n'])}", corr])
    if len(ranking_rows) == 1:
        ranking_rows.append(["Insufficient events / bucket sample sizes", "—", "—", "—", "—", "—", "—"])
    story.append(_table(ranking_rows, [34*mm, 21*mm, 50*mm, 28*mm, 50*mm, 28*mm, 20*mm], 6.5))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        f"Bucket spreads require at least {metadata.get('min_bucket_n', 30)} observations in each compared bucket. "
        "For continuous variables, buckets are equal-frequency quantiles; for categorical variables, native categories are compared. "
        "Spearman r is an unadjusted rank correlation with 60-session MFE. These are exploratory associations only: "
        "events can overlap, stocks are cross-correlated, multiple comparisons are not corrected, and a factor may proxy for market regime or liquidity.", styles["BodyText"]))

    story.extend([PageBreak(), Paragraph("Full factor bucket table", styles["Heading1"])])
    full_rows = [["Factor", "Bucket", "n", "20% rally rate", "Mean MFE 60d", "Mean close return 60d", "Spearman r"]]
    for _, r in factor_table.iterrows():
        full_rows.append([str(r.factor), str(r.bucket), int(r.n), f"{r.rally_rate_pct:.1f}%", f"{r.mean_mfe_60d_pct:.1f}%", f"{r.mean_close_return_60d_pct:.1f}%", f"{r.spearman_r:.2f}" if pd.notna(r.spearman_r) else "—"])
    if len(full_rows) == 1:
        full_rows.append(["No supported factor buckets", "—", "—", "—", "—", "—", "—"])
    story.append(_table(full_rows, [38*mm, 58*mm, 16*mm, 30*mm, 29*mm, 38*mm, 23*mm], 6.5))

    story.extend([Spacer(1, 5*mm), Paragraph("Coverage and interpretation limits", styles["Heading1"])])
    notes = [
        "The requested universe is only a candidate list. The scan attempts Yahoo Finance .NS tickers and records downloads that succeed; Yahoo does not expose a guaranteed complete ticker catalog or guaranteed historical coverage.",
        "The NSE master is current. It does not recover delisted securities or point-in-time NSE membership, so historical coverage has survivorship and availability bias.",
        "No costs, fills, circuit constraints, liquidity filters, dividends/tax modeling, or portfolio capital allocation are applied in this event study. The benchmark is ^NSEI, if Yahoo provides enough daily data.",
        "A high MFE-based rally rate is not a win rate: it says the price reached an excursion threshold at some point during the horizon, and does not specify whether a stop or target was hit first.",
        "Do not call the top-ranked rows ‘common causes’ or deploy them directly. Confirm candidate patterns on a later untouched period, use point-in-time constituents, control event dependence and trading costs, and assess executable returns.",
        f"Data failures recorded: {metadata.get('failure_count', 0)}. Full event observations and failure details are saved beside this PDF as CSV files.",
    ]
    for note in notes:
        story.append(Paragraph("• " + note, styles["BodyText"]))
        story.append(Spacer(1, 1.5*mm))
    doc.build(story)
    return path
