import pandas as pd

from nse_smc.data import load_universe


def test_nse_symbols_are_mapped_and_deduplicated(tmp_path):
    path = tmp_path / "symbols.csv"
    pd.DataFrame({"SYMBOL": ["RELIANCE", "TCS", "RELIANCE", "INFY.NS"]}).to_csv(path, index=False)
    assert load_universe(path) == ["RELIANCE.NS", "TCS.NS", "INFY.NS"]
