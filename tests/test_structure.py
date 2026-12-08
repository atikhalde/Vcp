import numpy as np
import pandas as pd

from nse_smc.structure import add_structure, weekly_bias


def test_pivot_is_not_visible_until_confirmation_bar():
    idx = pd.date_range("2024-01-01", periods=8, freq="B")
    frame = pd.DataFrame({
        "Open": [10, 9, 8, 9, 10, 11, 10, 9],
        "High": [11, 10, 9, 10, 11, 12, 11, 10],
        "Low": [10, 9, 8, 9, 10, 11, 10, 9],
        "Close": [10.5, 9.5, 8.5, 9.5, 10.5, 11.5, 10.5, 9.5],
    }, index=idx)
    result = add_structure(frame, swing_size=2, internal_size=2)
    assert np.isnan(result.iloc[3]["swing_pivot_low"])
    assert result.iloc[4]["swing_pivot_low"] == 8


def test_weekly_bias_is_mapped_from_completed_weeks_only():
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    close = np.linspace(100, 140, len(dates))
    frame = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close}, index=dates)
    result = weekly_bias(frame, swing_size=2)
    assert result.index.equals(frame.index)
    assert set(result.unique()).issubset({-1, 0, 1})
    # The first weekly candle must never be known to the daily bars in that week.
    assert (result.loc["2024-01-01":"2024-01-05"] == 0).all()
