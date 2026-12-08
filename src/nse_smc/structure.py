"""Causal port of the source indicator's swing/internal BOS-CHoCH core.

A pivot at bar t-size is only *known* at bar t. Events are emitted on the
bar whose close crosses a previously confirmed pivot; nothing is backdated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _structure_events(frame: pd.DataFrame, size: int, prefix: str) -> pd.DataFrame:
    if size < 1:
        raise ValueError("pivot size must be >= 1")
    high = frame["High"].to_numpy(dtype=float)
    low = frame["Low"].to_numpy(dtype=float)
    close = frame["Close"].to_numpy(dtype=float)
    n = len(frame)
    bull_event = np.full(n, "", dtype=object)
    bear_event = np.full(n, "", dtype=object)
    pivot_high_series = np.full(n, np.nan)
    pivot_low_series = np.full(n, np.nan)
    bias_series = np.zeros(n, dtype=np.int8)

    leg = 0  # source indicator starts with leg state 0 (bearish leg)
    pivot_high = pivot_low = np.nan
    high_crossed = low_crossed = False
    bias = 0

    for i in range(n):
        # Pine's high[size] > ta.highest(size) compares the candidate at i-size
        # strictly against the following `size` bars, including this bar.
        new_high = new_low = False
        if i >= size:
            candidate = i - size
            following_highs = high[candidate + 1 : i + 1]
            following_lows = low[candidate + 1 : i + 1]
            new_high = bool(len(following_highs) and high[candidate] > np.nanmax(following_highs))
            new_low = bool(len(following_lows) and low[candidate] < np.nanmin(following_lows))

        # Mirror the source's leg transition and only store a pivot on a change.
        old_leg = leg
        if new_high:
            leg = 0
        elif new_low:
            leg = 1
        if leg != old_leg:
            candidate = i - size
            if leg == 1:
                pivot_low = low[candidate]
                low_crossed = False
            else:
                pivot_high = high[candidate]
                high_crossed = False

        pivot_high_series[i] = pivot_high
        pivot_low_series[i] = pivot_low
        prev_close = close[i - 1] if i else np.nan

        # Source checks bullish break before bearish break and mutates bias.
        if (np.isfinite(pivot_high) and not high_crossed and i > 0
                and prev_close <= pivot_high < close[i]):
            bull_event[i] = "CHoCH" if bias == -1 else "BOS"
            high_crossed = True
            bias = 1
        if (np.isfinite(pivot_low) and not low_crossed and i > 0
                and prev_close >= pivot_low > close[i]):
            bear_event[i] = "CHoCH" if bias == 1 else "BOS"
            low_crossed = True
            bias = -1
        bias_series[i] = bias

    return pd.DataFrame(
        {
            f"{prefix}_bull": bull_event,
            f"{prefix}_bear": bear_event,
            f"{prefix}_pivot_high": pivot_high_series,
            f"{prefix}_pivot_low": pivot_low_series,
            f"{prefix}_bias": bias_series,
        }, index=frame.index,
    )


def add_structure(frame: pd.DataFrame, swing_size: int = 50, internal_size: int = 5) -> pd.DataFrame:
    """Return input OHLCV plus causal swing/internal structure columns."""
    missing = {"High", "Low", "Close"} - set(frame.columns)
    if missing:
        raise ValueError(f"OHLC data missing columns: {sorted(missing)}")
    result = frame.copy()
    result = result.join(_structure_events(frame, swing_size, "swing"))
    result = result.join(_structure_events(frame, internal_size, "internal"))
    return result


def weekly_bias(daily: pd.DataFrame, swing_size: int = 10) -> pd.Series:
    """Map only the last *completed* week's swing bias onto each daily bar.

    Weekly candles are resampled with Friday labels. Shifting by one whole
    weekly bar prevents use of the current, still-forming week.
    """
    weekly = daily[["Open", "High", "Low", "Close"]].resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna(subset=["Close"])
    if weekly.empty:
        return pd.Series(0, index=daily.index, dtype="int8", name="weekly_bias")
    events = _structure_events(weekly, swing_size, "weekly")
    known_bias = events["weekly_bias"].shift(1).fillna(0).astype("int8")
    known_bias.index = weekly.index
    daily_week = daily.index.to_period("W-FRI").to_timestamp(how="end").normalize()
    mapped = pd.Series(daily_week, index=daily.index).map(known_bias).fillna(0).astype("int8")
    mapped.name = "weekly_bias"
    return mapped


def make_signals(daily: pd.DataFrame, swing_size: int = 50, internal_size: int = 5,
                 weekly_size: int = 10) -> pd.DataFrame:
    result = add_structure(daily, swing_size, internal_size)
    result["weekly_bias"] = weekly_bias(daily, weekly_size)
    return result
