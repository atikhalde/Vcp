import numpy as np
import pandas as pd

from nse_smc.strategy import StrategyRules, add_strategy_fields
from nse_smc.portfolio import run_portfolio


def test_strategy_filters_weekly_trend_volume_strength_and_close_quality():
    idx = pd.date_range("2022-01-03", periods=80, freq="B")
    close = pd.Series(100 * (1.004 ** np.arange(80)), index=idx)
    raw = pd.DataFrame({"Open": close * .998, "High": close * 1.001, "Low": close * .99,
                        "Close": close, "Volume": 5000}, index=idx)
    raw["swing_bull"] = ""
    raw["swing_bear"] = ""
    raw["internal_bull"] = ""
    raw["internal_bear"] = ""
    raw["swing_pivot_high"] = close * .99
    raw["swing_pivot_low"] = close * .95
    raw["internal_pivot_low"] = close * .96
    raw["weekly_bias"] = 1
    raw["swing_bias"] = 1
    raw["internal_bias"] = 1
    raw.loc[idx[70], "swing_bull"] = "BOS"
    benchmark = pd.DataFrame({"Close": 100 * (1.002 ** np.arange(80))}, index=idx)
    rules = StrategyRules(min_volume_ratio20=1, min_turnover20=0, min_close_location=.5)
    result = add_strategy_fields(raw, benchmark, rules)
    assert bool(result.loc[idx[70], "strategy_entry"])
    result.loc[idx[70], "weekly_bias"] = 0
    assert not bool(add_strategy_fields(result, benchmark, rules).loc[idx[70], "strategy_entry"])


def _portfolio_frame():
    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    close = [100., 101., 102., 103.]
    frame = pd.DataFrame({
        "Open": [100., 100., 101., 102.], "High": [101., 102., 103., 104.],
        "Low": [99., 99., 100., 101.], "Close": close,
        "strategy_entry": [True, False, False, False],
        "strategy_bull_event": ["BOS", "", "", ""],
        "strategy_bear_event": ["", "", "", ""],
        "strategy_atr14": [1., 1., 1., 1.], "swing_pivot_low": [95., 95., 95., 95.],
        "internal_pivot_low": [95., 95., 95., 95.], "weekly_bias": [1, 1, 1, 1],
        "strategy_volume_ratio20": [2., 2., 2., 2.], "strategy_relative_strength20": [.1, .1, .1, .1],
        "strategy_rank_rs": [.1, .1, .1, .1], "strategy_rank_volume": [2., 2., 2., 2.],
    }, index=idx)
    return frame


def test_portfolio_entry_is_next_bar_and_risk_sized_cash_only():
    rules = StrategyRules(min_turnover20=0, risk_fraction=.01, max_position_fraction=.5)
    trades, equity, metrics = run_portfolio({"TEST.NS": _portfolio_frame()}, rules, 100_000)
    assert len(trades) == 1
    assert trades[0]["entry_date"] == pd.Timestamp("2024-01-02")
    assert trades[0]["shares"] > 0
    assert trades[0]["exit_reason"] == "end_of_data"
    assert equity["equity"].iloc[0] == 100_000
    assert metrics["trades"] == 1


def test_portfolio_assumes_stop_first_when_stop_and_target_both_touched():
    frame = _portfolio_frame()
    frame.loc[frame.index[1], "High"] = 120.0
    frame.loc[frame.index[1], "Low"] = 90.0
    rules = StrategyRules(min_turnover20=0, risk_fraction=.01, max_position_fraction=.5)
    trades, _, _ = run_portfolio({"TEST.NS": frame}, rules, 100_000)
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "stop_same_bar_ambiguous"
    assert trades[0]["exit_price"] < trades[0]["entry_price"]
