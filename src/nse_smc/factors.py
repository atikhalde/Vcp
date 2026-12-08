"""Event study of bullish BOS/CHoCH breakouts and subsequent rallies."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 10, 20, 40, 60)


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous = frame["Close"].shift(1)
    tr = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - previous).abs(),
        (frame["Low"] - previous).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def extract_events(symbol: str, bars: pd.DataFrame, signals: pd.DataFrame,
                   benchmark: pd.DataFrame | None = None) -> list[dict]:
    """Create one observation per bullish swing/internal break.

    Outcomes start at the next session's open. Events without the complete
    60-session forward window are omitted rather than treated as failures.
    """
    if len(bars) != len(signals) or not bars.index.equals(signals.index):
        raise ValueError("bars and signals must have matching index and length")
    if len(bars) < 62:
        return []
    atr = _atr(bars)
    volume = bars["Volume"] if "Volume" in bars else pd.Series(np.nan, index=bars.index)
    prior_volume_mean = volume.shift(1).rolling(20, min_periods=10).mean()
    prior_turnover20 = (bars["Close"] * volume).shift(1).rolling(20, min_periods=10).mean()
    atr_mean20 = atr.rolling(20, min_periods=15).mean()
    atr_mean60 = atr.rolling(60, min_periods=45).mean()
    prior_high20 = bars["High"].shift(1).rolling(20, min_periods=15).max()
    prior_low20 = bars["Low"].shift(1).rolling(20, min_periods=15).min()
    stock_return20 = bars["Close"].pct_change(20)
    stock_return60 = bars["Close"].pct_change(60)
    sma20 = bars["Close"].rolling(20, min_periods=20).mean()
    sma50 = bars["Close"].rolling(50, min_periods=50).mean()

    market_return20 = pd.Series(np.nan, index=bars.index)
    market_return60 = pd.Series(np.nan, index=bars.index)
    market_sma50 = pd.Series(np.nan, index=bars.index)
    if benchmark is not None and not benchmark.empty:
        bench_close = benchmark["Close"].reindex(bars.index).ffill()
        market_return20 = bench_close.pct_change(20)
        market_return60 = bench_close.pct_change(60)
        market_sma50 = bench_close / bench_close.rolling(50, min_periods=50).mean()

    observations = []
    n = len(bars)
    for i in range(n - max(HORIZONS)):
        for structure in ("swing", "internal"):
            event = signals.iloc[i].get(f"{structure}_bull", "")
            if event not in {"BOS", "CHoCH"}:
                continue
            entry_i = i + 1
            entry = float(bars.iloc[entry_i]["Open"])
            if not np.isfinite(entry) or entry <= 0:
                continue
            a = float(atr.iloc[i]) if np.isfinite(atr.iloc[i]) else np.nan
            high_signal = float(bars.iloc[i]["High"])
            low_signal = float(bars.iloc[i]["Low"])
            close_signal = float(bars.iloc[i]["Close"])
            pivot = signals.iloc[i].get(f"{structure}_pivot_high", np.nan)
            pivot = float(pivot) if pd.notna(pivot) else np.nan
            width = high_signal - low_signal
            previous_bias = int(signals.iloc[i - 1].get(f"{structure}_bias", 0)) if i else 0
            weekly_bias = int(signals.iloc[i].get("weekly_bias", 0))
            base = {
                "symbol": symbol, "signal_date": bars.index[i], "entry_date": bars.index[entry_i],
                "structure": structure, "event_type": event,
                "weekly_bias": {-1: "bearish", 0: "neutral", 1: "bullish"}.get(weekly_bias, "neutral"),
                "pre_event_bias": {-1: "bearish", 0: "neutral", 1: "bullish"}.get(previous_bias, "neutral"),
                "close_signal": close_signal, "next_open_entry": entry,
                "break_level": pivot,
                "break_distance_atr": ((close_signal - pivot) / a) if np.isfinite(pivot) and np.isfinite(a) and a > 0 else np.nan,
                "atr_pct": a / close_signal if np.isfinite(a) and close_signal > 0 else np.nan,
                "range_atr": width / a if np.isfinite(a) and a > 0 else np.nan,
                "close_location": (close_signal - low_signal) / width if width > 0 else np.nan,
                "gap_pct": float(bars.iloc[i]["Open"]) / float(bars.iloc[i - 1]["Close"]) - 1 if i else np.nan,
                "volume_ratio20": float(volume.iloc[i] / prior_volume_mean.iloc[i]) if pd.notna(volume.iloc[i]) and pd.notna(prior_volume_mean.iloc[i]) and prior_volume_mean.iloc[i] > 0 else np.nan,
                "avg_turnover20_pre": float(prior_turnover20.iloc[i]) if pd.notna(prior_turnover20.iloc[i]) else np.nan,
                "atr_compression20_60": float(atr_mean20.iloc[i] / atr_mean60.iloc[i]) if pd.notna(atr_mean20.iloc[i]) and pd.notna(atr_mean60.iloc[i]) and atr_mean60.iloc[i] > 0 else np.nan,
                "prior_range20_pct": float(prior_high20.iloc[i] / prior_low20.iloc[i] - 1) if pd.notna(prior_high20.iloc[i]) and pd.notna(prior_low20.iloc[i]) and prior_low20.iloc[i] > 0 else np.nan,
                "return_20d_pre": float(stock_return20.iloc[i]) if pd.notna(stock_return20.iloc[i]) else np.nan,
                "return_60d_pre": float(stock_return60.iloc[i]) if pd.notna(stock_return60.iloc[i]) else np.nan,
                "relative_strength20": float(stock_return20.iloc[i] - market_return20.iloc[i]) if pd.notna(stock_return20.iloc[i]) and pd.notna(market_return20.iloc[i]) else np.nan,
                "relative_strength60": float(stock_return60.iloc[i] - market_return60.iloc[i]) if pd.notna(stock_return60.iloc[i]) and pd.notna(market_return60.iloc[i]) else np.nan,
                "above_sma20": bool(close_signal > sma20.iloc[i]) if pd.notna(sma20.iloc[i]) else np.nan,
                "above_sma50": bool(close_signal > sma50.iloc[i]) if pd.notna(sma50.iloc[i]) else np.nan,
                "market_above_sma50": bool(market_sma50.iloc[i] > 1) if pd.notna(market_sma50.iloc[i]) else np.nan,
            }
            for horizon in HORIZONS:
                end_i = entry_i + horizon - 1
                window = bars.iloc[entry_i : end_i + 1]
                final_close = float(bars.iloc[end_i]["Close"])
                base[f"close_return_{horizon}d"] = final_close / entry - 1
                base[f"mfe_{horizon}d"] = float(window["High"].max()) / entry - 1
                base[f"mae_{horizon}d"] = float(window["Low"].min()) / entry - 1
            base["rally_10pct_60d"] = base["mfe_60d"] >= 0.10
            base["rally_20pct_60d"] = base["mfe_60d"] >= 0.20
            base["rally_30pct_60d"] = base["mfe_60d"] >= 0.30
            observations.append(base)
    return observations


def summarize_factors(events: pd.DataFrame, outcome: str = "rally_20pct_60d", bins: int = 5) -> pd.DataFrame:
    """Descriptive bucket analysis; not causal inference or a predictive model."""
    if events.empty or outcome not in events:
        return pd.DataFrame(columns=["factor", "bucket", "n", "rally_rate_pct", "mean_mfe_60d_pct", "mean_close_return_60d_pct", "spearman_r"])
    categorical = {"structure", "event_type", "weekly_bias", "pre_event_bias", "above_sma20", "above_sma50", "market_above_sma50"}
    excluded = {"symbol", "signal_date", "entry_date", "close_signal", "next_open_entry", "break_level", outcome,
                "rally_10pct_60d", "rally_20pct_60d", "rally_30pct_60d"}
    features = [c for c in events.columns if c not in excluded and not c.startswith(("mfe_", "mae_", "close_return_"))]
    rows = []
    for factor in features:
        series = events[factor]
        if factor not in categorical and (not pd.api.types.is_numeric_dtype(series) or series.nunique(dropna=True) < 3):
            continue
        valid = events[[factor, outcome, "mfe_60d", "close_return_60d"]].dropna()
        if len(valid) < 20:
            continue
        if factor in categorical or pd.api.types.is_bool_dtype(valid[factor]) or not pd.api.types.is_numeric_dtype(valid[factor]):
            bucket = valid[factor].astype(str)
        else:
            try:
                bucket = pd.qcut(valid[factor], q=bins, duplicates="drop")
            except (ValueError, TypeError):
                continue
        corr = valid[factor].astype(float).rank().corr(valid["mfe_60d"].rank()) if pd.api.types.is_numeric_dtype(valid[factor]) else np.nan
        grouped = valid.assign(_bucket=bucket).groupby("_bucket", observed=True)
        for name, group in grouped:
            rows.append({
                "factor": factor, "bucket": str(name), "n": len(group),
                "rally_rate_pct": float(group[outcome].astype(bool).mean() * 100),
                "mean_mfe_60d_pct": float(group["mfe_60d"].mean() * 100),
                "mean_close_return_60d_pct": float(group["close_return_60d"].mean() * 100),
                "spearman_r": float(corr) if pd.notna(corr) else np.nan,
            })
    return pd.DataFrame(rows)
