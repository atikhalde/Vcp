"""Single-symbol, long-only, next-session-open historical simulation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    trigger: str = "swing"        # swing, internal, or either
    take_profit_r: float = 2.0
    max_holding_days: int = 20
    stop_atr_buffer: float = 0.25
    fallback_stop_atr: float = 2.0
    max_stop_pct: float = 0.15
    cost_bps_per_side: float = 30.0
    slippage_bps_per_side: float = 5.0
    exit_on_bearish_structure: bool = True

    def __post_init__(self):
        if self.trigger not in {"swing", "internal", "either"}:
            raise ValueError("trigger must be swing, internal, or either")
        if self.take_profit_r <= 0 or self.max_holding_days < 1:
            raise ValueError("take_profit_r and max_holding_days must be positive")
        if self.cost_bps_per_side < 0 or self.slippage_bps_per_side < 0:
            raise ValueError("cost and slippage cannot be negative")


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous = frame["Close"].shift(1)
    true_range = pd.concat(
        [frame["High"] - frame["Low"], (frame["High"] - previous).abs(),
         (frame["Low"] - previous).abs()], axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=1).mean()


def simulate_symbol(symbol: str, frame: pd.DataFrame,
                    config: BacktestConfig | None = None) -> list[dict]:
    """Simulate one ticker. Stop wins if stop and target are both hit on a bar.

    Signal at close t -> entry at open t+1. A bear structure exit similarly
    executes at the next open. No portfolio-level capital allocation is implied.
    """
    cfg = config or BacktestConfig()
    if frame.empty:
        return []
    data = frame.sort_index().copy()
    data["atr"] = _atr(data)
    trades: list[dict] = []
    position = None
    pending_entry = None
    pending_exit = False
    dates = list(data.index)

    def close_position(date, px, reason):
        nonlocal position
        exit_fill = px * (1 - cfg.slippage_bps_per_side / 10000)
        gross = exit_fill / position["entry"] - 1
        round_trip_cost = 2 * cfg.cost_bps_per_side / 10000
        net = gross - round_trip_cost
        trades.append({
            "symbol": symbol, "entry_date": position["entry_date"], "exit_date": date,
            "entry_price": position["entry"], "exit_price": exit_fill,
            "stop": position["stop"], "target": position["target"],
            "initial_risk_pct": position["risk_pct"] * 100,
            "holding_days": position["bars_held"], "exit_reason": reason,
            "gross_return_pct": gross * 100, "net_return_pct": net * 100,
            "entry_signal": position["signal"],
        })
        position = None

    for i, (date, row) in enumerate(data.iterrows()):
        # Pending structure/time exits are market exits at this session's open.
        if position is not None and pending_exit:
            close_position(date, float(row["Open"]), "bearish_structure")
            pending_exit = False

        # Delayed entry: the signal bar cannot receive its own close as a fill.
        if position is None and pending_entry is not None:
            signal = pending_entry
            raw_entry = float(row["Open"])
            entry = raw_entry * (1 + cfg.slippage_bps_per_side / 10000)
            atr = max(float(signal["atr"]), entry * 0.005)
            pivot = signal["pivot_low"]
            if np.isfinite(pivot) and 0 < pivot < entry:
                stop = float(pivot) - cfg.stop_atr_buffer * atr
            else:
                stop = entry - cfg.fallback_stop_atr * atr
            risk = entry - stop
            risk_pct = risk / entry if entry > 0 else np.inf
            if risk > 0 and risk_pct <= cfg.max_stop_pct:
                position = {
                    "entry": entry, "entry_date": date, "stop": stop,
                    "target": entry + cfg.take_profit_r * risk,
                    "risk_pct": risk_pct, "bars_held": 0,
                    "signal": signal["signal"],
                }
            pending_entry = None

        if position is not None:
            position["bars_held"] += 1
            op, hi, lo = float(row["Open"]), float(row["High"]), float(row["Low"])
            if op <= position["stop"]:
                close_position(date, op, "stop_gap")
            elif op >= position["target"]:
                close_position(date, position["target"], "target")
            elif lo <= position["stop"] and hi >= position["target"]:
                close_position(date, position["stop"], "stop_same_bar_ambiguous")
            elif lo <= position["stop"]:
                close_position(date, position["stop"], "stop")
            elif hi >= position["target"]:
                close_position(date, position["target"], "target")
            elif position["bars_held"] >= cfg.max_holding_days:
                pending_exit = True
            elif cfg.exit_on_bearish_structure:
                if cfg.trigger == "swing":
                    bear = row.get("swing_bear", "")
                elif cfg.trigger == "internal":
                    bear = row.get("internal_bear", "")
                else:
                    bear = row.get("swing_bear", "") or row.get("internal_bear", "")
                if bear:
                    pending_exit = True

        if position is None and pending_entry is None:
            if cfg.trigger == "swing":
                event = row.get("swing_bull", "")
            elif cfg.trigger == "internal":
                event = row.get("internal_bull", "")
            else:
                event = row.get("swing_bull", "") or row.get("internal_bull", "")
            if event and int(row.get("weekly_bias", 0)) > 0 and i < len(data) - 1:
                pending_entry = {
                    "signal": str(event), "atr": float(row["atr"]),
                    "pivot_low": float(row.get("swing_pivot_low", np.nan)),
                }

    # Close any remaining trade at the final available close, never leave it hidden.
    if position is not None:
        close_position(dates[-1], float(data.iloc[-1]["Close"]), "end_of_data")
    return trades


def summarize(trades: list[dict]) -> dict:
    if not trades:
        return {"trades": 0, "win_rate_pct": 0.0, "avg_net_return_pct": 0.0,
                "profit_factor": 0.0, "expectancy_pct": 0.0,
                "max_trade_drawdown_pct": 0.0, "median_holding_days": 0.0}
    table = pd.DataFrame(trades).sort_values("exit_date")
    returns = table["net_return_pct"].astype(float)
    wins = returns[returns > 0]
    losses = returns[returns <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else (float("inf") if len(wins) else 0.0)
    equity = (1 + returns / 100).cumprod()
    drawdown = equity / equity.cummax() - 1
    return {
        "trades": len(table), "win_rate_pct": float((returns > 0).mean() * 100),
        "avg_net_return_pct": float(returns.mean()), "profit_factor": pf,
        "expectancy_pct": float(returns.mean()),
        "max_trade_drawdown_pct": float(drawdown.min() * 100),
        "median_holding_days": float(table["holding_days"].median()),
    }
