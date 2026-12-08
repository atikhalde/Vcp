import pandas as pd

from nse_smc.backtest import BacktestConfig, simulate_symbol


def test_signal_executes_no_earlier_than_next_session_open():
    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    bars = pd.DataFrame({
        "Open": [100, 101, 102, 103], "High": [101, 102, 103, 104],
        "Low": [99, 100, 101, 102], "Close": [100, 101, 102, 103],
        "swing_bull": ["BOS", "", "", ""], "swing_bear": ["", "", "", ""],
        "internal_bull": ["", "", "", ""], "internal_bear": ["", "", "", ""],
        "swing_pivot_low": [95, 95, 95, 95], "weekly_bias": [1, 1, 1, 1],
    }, index=idx)
    trades = simulate_symbol("TEST.NS", bars, BacktestConfig())
    assert len(trades) == 1
    assert trades[0]["entry_date"] == idx[1]
    assert trades[0]["entry_price"] > bars.iloc[1]["Open"]
    assert trades[0]["exit_reason"] == "end_of_data"
