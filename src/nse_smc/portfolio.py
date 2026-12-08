"""Multi-symbol, cash-only portfolio simulation with next-session execution."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from .strategy import StrategyRules, initial_stop_target


def run_portfolio(frames: dict[str, pd.DataFrame], rules: StrategyRules,
                  initial_capital: float = 1_000_000.0) -> tuple[list[dict], pd.DataFrame, dict]:
    """Run one long-only portfolio across daily bars.

    Signals are queued after close and filled at the next symbol session open.
    Cash, integer shares, slot limits, risk-per-trade sizing, fees/slippage,
    gap behavior, conservative same-day stop/target conflicts and end-of-data
    liquidation are modeled. It is still a simplified backtest, not a broker.
    """
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    valid = {s: f.sort_index().copy() for s, f in frames.items() if f is not None and not f.empty}
    if not valid:
        return [], pd.DataFrame(columns=["equity", "cash", "open_positions"]), {}

    calendars = set()
    candidates_by_date: dict[pd.Timestamp, list[dict]] = {}
    last_close = {}
    for symbol, frame in valid.items():
        calendars.update(frame.index)
        last_close[symbol] = float(frame.iloc[0]["Close"])
        for i in range(len(frame) - 1):
            signal = frame.iloc[i]
            if bool(signal.get("strategy_entry", False)):
                candidates_by_date.setdefault(frame.index[i + 1], []).append({
                    "symbol": symbol, "signal_date": frame.index[i], "signal": signal,
                })
    dates = sorted(calendars)
    cash = float(initial_capital)
    positions: dict[str, dict] = {}
    pending_exits: dict[str, str] = {}
    trades: list[dict] = []
    equity_rows = []
    cost_rate = rules.cost_bps_per_side / 10000
    slip_rate = rules.slippage_bps_per_side / 10000

    def record_exit(symbol: str, date, price: float, reason: str):
        nonlocal cash
        p = positions.pop(symbol)
        fill = price * (1 - slip_rate)
        exit_fee = fill * p["shares"] * cost_rate
        proceeds = fill * p["shares"] - exit_fee
        cash += proceeds
        net_pnl = proceeds - p["entry_notional"] - p["entry_fee"]
        trades.append({
            "symbol": symbol, "entry_date": p["entry_date"], "exit_date": date,
            "entry_price": p["entry_fill"], "exit_price": fill, "shares": p["shares"],
            "entry_notional": p["entry_notional"], "stop": p["stop"], "target": p["target"],
            "initial_risk_pct": p["risk_pct"] * 100, "holding_days": max(1, p["held"]),
            "exit_reason": reason, "gross_pnl": (fill - p["entry_fill"]) * p["shares"],
            "fees": p["entry_fee"] + exit_fee, "net_pnl": net_pnl,
            "net_return_pct": net_pnl / p["entry_notional"] * 100 if p["entry_notional"] else 0.0,
            "entry_signal": p["entry_signal"], "weekly_bias": p["weekly_bias"],
            "volume_ratio20": p["volume_ratio20"], "relative_strength20": p["relative_strength20"],
        })
        pending_exits.pop(symbol, None)

    def test_intraday(symbol: str, row, date):
        p = positions.get(symbol)
        if p is None:
            return
        op, hi, lo = float(row["Open"]), float(row["High"]), float(row["Low"])
        if op <= p["stop"]:
            record_exit(symbol, date, op, "stop_gap")
        elif op >= p["target"]:
            record_exit(symbol, date, p["target"], "target_gap")
        elif lo <= p["stop"] and hi >= p["target"]:
            record_exit(symbol, date, p["stop"], "stop_same_bar_ambiguous")
        elif lo <= p["stop"]:
            record_exit(symbol, date, p["stop"], "stop")
        elif hi >= p["target"]:
            record_exit(symbol, date, p["target"], "target")

    for date in dates:
        todays = {s: f.loc[date] for s, f in valid.items() if date in f.index}
        held_at_open = set(positions)
        # 1) Execute previously scheduled structure/time exits at the open.
        for symbol, reason in list(pending_exits.items()):
            if symbol in positions and symbol in todays:
                record_exit(symbol, date, float(todays[symbol]["Open"]), reason)

        # 2) Existing positions get gap-aware stops/targets before new entries.
        for symbol in list(positions):
            if symbol in todays:
                test_intraday(symbol, todays[symbol], date)

        # 3) Rank simultaneous candidates from information known at signal close.
        candidates = candidates_by_date.get(date, [])
        candidates.sort(key=lambda c: (
            -float(c["signal"].get("strategy_rank_rs", -1e6)),
            -float(c["signal"].get("strategy_rank_volume", 0)), c["symbol"],
        ))
        for candidate in candidates:
            symbol, signal = candidate["symbol"], candidate["signal"]
            if symbol in held_at_open or symbol in positions or symbol not in todays or len(positions) >= rules.max_positions:
                continue
            row = todays[symbol]
            op = float(row["Open"])
            if not np.isfinite(op) or op <= 0:
                continue
            entry_fill = op * (1 + slip_rate)
            levels = initial_stop_target(entry_fill, signal, rules)
            if levels is None:
                continue
            stop, target = levels
            risk_per_share = entry_fill - stop
            risk_pct = risk_per_share / entry_fill
            equity_open = cash + sum(
                p["shares"] * float(todays[s]["Open"] if s in todays else p["last_close"])
                for s, p in positions.items()
            )
            risk_budget = equity_open * rules.risk_fraction
            risk_shares = math.floor(risk_budget / risk_per_share)
            allocation_shares = math.floor(equity_open * rules.max_position_fraction / entry_fill)
            affordable_shares = math.floor(cash / (entry_fill * (1 + cost_rate)))
            shares = min(risk_shares, allocation_shares, affordable_shares)
            if shares < 1:
                continue
            notional = entry_fill * shares
            entry_fee = notional * cost_rate
            cash -= notional + entry_fee
            positions[symbol] = {
                "entry_fill": entry_fill, "entry_date": date, "entry_notional": notional,
                "entry_fee": entry_fee, "shares": shares, "stop": stop,
                "target": target,
                "risk_pct": risk_pct, "held": 0, "entry_signal": str(signal.get("strategy_bull_event", "")),
                "weekly_bias": int(signal.get("weekly_bias", 0)),
                "volume_ratio20": float(signal.get("strategy_volume_ratio20", np.nan)),
                "relative_strength20": float(signal.get("strategy_relative_strength20", np.nan)),
                "last_close": op,
            }
            test_intraday(symbol, row, date)

        # 4) Close-of-day rules queue next-open exits; end-of-symbol data closes now.
        for symbol, p in list(positions.items()):
            if symbol not in todays:
                continue
            row = todays[symbol]
            p["held"] += 1
            p["last_close"] = float(row["Close"])
            if date == valid[symbol].index[-1]:
                record_exit(symbol, date, float(row["Close"]), "end_of_data")
                continue
            if p["held"] >= rules.max_holding_days:
                pending_exits[symbol] = "max_holding"
            elif row.get("strategy_bear_event", "") in {"BOS", "CHoCH"}:
                pending_exits[symbol] = "bearish_structure"

        # Mark the portfolio at the daily close. Missing-symbol prices carry forward.
        market_value = 0.0
        for symbol, p in positions.items():
            if symbol in todays:
                p["last_close"] = float(todays[symbol]["Close"])
            market_value += p["shares"] * p["last_close"]
        equity_rows.append({"date": date, "equity": cash + market_value, "cash": cash,
                            "open_positions": len(positions), "market_value": market_value})

    equity = pd.DataFrame(equity_rows).set_index("date") if equity_rows else pd.DataFrame()
    metrics = portfolio_metrics(equity, trades, initial_capital)
    return trades, equity, metrics


def portfolio_metrics(equity: pd.DataFrame, trades: list[dict], initial_capital: float) -> dict:
    if equity.empty:
        return {"initial_capital": initial_capital, "final_equity": initial_capital, "total_return_pct": 0.0,
                "cagr_pct": 0.0, "max_drawdown_pct": 0.0, "sharpe": 0.0, "trades": 0,
                "win_rate_pct": 0.0, "profit_factor": 0.0, "exposure_pct": 0.0}
    values = equity["equity"].astype(float)
    daily_returns = values.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 252)
    total_return = values.iloc[-1] / initial_capital - 1
    cagr = (values.iloc[-1] / initial_capital) ** (1 / years) - 1 if values.iloc[-1] > 0 else -1
    dd = values / values.cummax() - 1
    std = daily_returns.std(ddof=1)
    sharpe = float(daily_returns.mean() / std * np.sqrt(252)) if pd.notna(std) and std > 0 else 0.0
    returns = pd.Series([t["net_pnl"] for t in trades], dtype=float)
    wins, losses = returns[returns > 0], returns[returns <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() else (float("inf") if len(wins) else 0.0)
    return {
        "initial_capital": float(initial_capital), "final_equity": float(values.iloc[-1]),
        "total_return_pct": float(total_return * 100), "cagr_pct": float(cagr * 100),
        "max_drawdown_pct": float(dd.min() * 100), "sharpe": sharpe,
        "trades": len(trades), "win_rate_pct": float((returns > 0).mean() * 100) if len(returns) else 0.0,
        "profit_factor": pf, "exposure_pct": float((equity["open_positions"] > 0).mean() * 100),
        "median_holding_days": float(pd.DataFrame(trades)["holding_days"].median()) if trades else 0.0,
    }
