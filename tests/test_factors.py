import numpy as np
import pandas as pd

from nse_smc.factors import extract_events, summarize_factors


def test_rally_event_entry_is_next_open_and_forward_window_is_causal():
    index = pd.date_range("2022-01-03", periods=70, freq="B")
    close = pd.Series(100 * (1.01 ** np.arange(70)), index=index)
    bars = pd.DataFrame({"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": 1000.0}, index=index)
    signals = pd.DataFrame(index=index, data={
        "swing_bull": [""] * 9 + ["BOS"] + [""] * 60,
        "internal_bull": [""] * 70, "swing_bias": [0] * 70, "internal_bias": [0] * 70,
        "weekly_bias": [1] * 70, "swing_pivot_high": [close.iloc[9] * 0.99] * 70,
        "internal_pivot_high": [close.iloc[9] * 0.99] * 70,
    })
    observations = extract_events("TEST.NS", bars, signals)
    assert len(observations) == 1
    event = observations[0]
    assert event["entry_date"] == index[10]
    assert event["next_open_entry"] == bars.iloc[10]["Open"]
    assert event["rally_20pct_60d"] is True


def test_factor_buckets_emit_counts_and_forward_outcomes():
    n = 50
    factor = np.arange(n, dtype=float)
    events = pd.DataFrame({
        "volume_ratio20": factor,
        "structure": ["swing", "internal"] * 25,
        "rally_20pct_60d": factor > 24,
        "mfe_60d": factor / 100,
        "close_return_60d": factor / 200,
    })
    summary = summarize_factors(events, bins=5)
    assert "volume_ratio20" in set(summary["factor"])
    assert (summary["n"] > 0).all()
