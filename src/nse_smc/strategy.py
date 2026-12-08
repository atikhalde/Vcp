"""Explicit long-only daily strategy rules layered over causal BOS/CHoCH events."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyRules:
    """Version-one research rules; parameters are hypotheses, not proven edge."""
    trigger: str = "swing"  # swing, internal, or either
    require_weekly_bull: bool = True
    require_above_sma50: bool = True
    min_volume_ratio20: float = 1.2
    min_turnover20: float = 10_000_000.0  # approximate ₹1 crore prior average daily traded value
    min_close_location: float = 0.65
    min_relative_strength20: float = 0.0
    require_relative_strength: bool = True
    target_r: float = 2.0
    max_holding_days: int = 20
    stop_atr_buffer: float = 0.25
    fallback_stop_atr: float = 2.0
    max_stop_pct: float = 0.15
    risk_fraction: float = 0.005
    max_position_fraction: float = 0.10
    max_positions: int = 10
    cost_bps_per_side: float = 30.0
    slippage_bps_per_side: float = 5.0

    def __post_init__(self):
        if self.trigger not in {"swing", "internal", "either"}:
            raise ValueError("trigger must be swing, internal, or either")
        if self.min_volume_ratio20 < 0 or self.min_turnover20 < 0 or not 0 <= self.min_close_location <= 1:
            raise ValueError("invalid volume, turnover or close-location filter")
        if self.target_r <= 0 or self.max_holding_days < 1 or self.max_positions < 1:
            raise ValueError("target_r, max_holding_days and max_positions must be positive")
        if not 0 < self.risk_fraction <= 0.05 or not 0 < self.max_position_fraction <= 1:
            raise ValueError("risk_fraction must be in (0, 0.05] and position fraction in (0, 1]")
        if self.max_stop_pct <= 0 or self.stop_atr_buffer < 0 or self.fallback_stop_atr <= 0:
            raise ValueError("invalid stop parameters")
        if self.cost_bps_per_side < 0 or self.slippage_bps_per_side < 0:
            raise ValueError("cost and slippage cannot be negative")


def initial_stop_target(entry_price: float, signal, rules: StrategyRules) -> tuple[float, float] | None:
    """Return valid initial stop/target, or None if the configured risk cap fails."""
    if not np.isfinite(entry_price) or entry_price <= 0:
        return None
    atr = signal.get("strategy_atr14", np.nan)
    atr = float(atr) if pd.notna(atr) and float(atr) > 0 else entry_price * 0.02
    pivot = signal.get("swing_pivot_low", np.nan)
    if rules.trigger == "internal" and pd.isna(pivot):
        pivot = signal.get("internal_pivot_low", np.nan)
    if pd.notna(pivot) and 0 < float(pivot) < entry_price:
        stop = float(pivot) - rules.stop_atr_buffer * atr
    else:
        stop = entry_price - rules.fallback_stop_atr * atr
    risk = entry_price - stop
    if risk <= 0 or risk / entry_price > rules.max_stop_pct:
        return None
    return stop, entry_price + rules.target_r * risk


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    prior_close = frame["Close"].shift(1)
    tr = pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - prior_close).abs(),
        (frame["Low"] - prior_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def add_strategy_fields(frame: pd.DataFrame, benchmark: pd.DataFrame | None,
                        rules: StrategyRules) -> pd.DataFrame:
    """Add causal entry filters. Rolling filters exclude today's volume baseline."""
    data = frame.copy()
    data["strategy_atr14"] = _atr(data)
    prior_volume_avg = data["Volume"].shift(1).rolling(20, min_periods=15).mean() if "Volume" in data else pd.Series(np.nan, index=data.index)
    data["strategy_volume_ratio20"] = data["Volume"] / prior_volume_avg if "Volume" in data else np.nan
    data["strategy_turnover20"] = (data["Close"] * data["Volume"]).shift(1).rolling(20, min_periods=15).mean() if "Volume" in data else np.nan
    spread = data["High"] - data["Low"]
    data["strategy_close_location"] = np.where(spread > 0, (data["Close"] - data["Low"]) / spread, np.nan)
    data["strategy_sma50"] = data["Close"].rolling(50, min_periods=50).mean()

    data["strategy_relative_strength20"] = np.nan
    if benchmark is not None and not benchmark.empty:
        benchmark_close = benchmark["Close"].reindex(data.index).ffill()
        data["strategy_relative_strength20"] = data["Close"].pct_change(20) - benchmark_close.pct_change(20)

    if rules.trigger == "swing":
        data["strategy_bull_event"] = data["swing_bull"]
        data["strategy_bear_event"] = data["swing_bear"]
    elif rules.trigger == "internal":
        data["strategy_bull_event"] = data["internal_bull"]
        data["strategy_bear_event"] = data["internal_bear"]
    else:
        data["strategy_bull_event"] = [s or i for s, i in zip(data["swing_bull"], data["internal_bull"])]
        data["strategy_bear_event"] = [s or i for s, i in zip(data["swing_bear"], data["internal_bear"])]

    confirmed_event = data["strategy_bull_event"].isin(["BOS", "CHoCH"])
    if rules.require_weekly_bull:
        confirmed_event &= data["weekly_bias"].astype(int) > 0
    if rules.require_above_sma50:
        confirmed_event &= data["Close"] > data["strategy_sma50"]
    if rules.min_volume_ratio20 > 0:
        confirmed_event &= data["strategy_volume_ratio20"] >= rules.min_volume_ratio20
    if rules.min_turnover20 > 0:
        confirmed_event &= data["strategy_turnover20"] >= rules.min_turnover20
    confirmed_event &= data["strategy_close_location"] >= rules.min_close_location
    if rules.require_relative_strength:
        confirmed_event &= data["strategy_relative_strength20"] >= rules.min_relative_strength20
    else:
        valid_rs = data["strategy_relative_strength20"].isna() | (data["strategy_relative_strength20"] >= rules.min_relative_strength20)
        confirmed_event &= valid_rs
    data["strategy_entry"] = confirmed_event.fillna(False)
    data["strategy_rank_rs"] = data["strategy_relative_strength20"].fillna(-1e6)
    data["strategy_rank_volume"] = data["strategy_volume_ratio20"].fillna(0)
    return data
