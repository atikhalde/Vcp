"""Yahoo Finance data access and explicit NSE-universe input handling."""
from __future__ import annotations

from pathlib import Path
import time
import pandas as pd
import yfinance as yf


def load_universe(path: str | Path) -> list[str]:
    """Read CSV with a `symbol` column (NSE codes or Yahoo `.NS` tickers)."""
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(
            f"Universe file not found: {file}. Supply a CSV with a 'symbol' column; "
            "Yahoo Finance does not provide an authoritative complete NSE listing."
        )
    table = pd.read_csv(file)
    column = next((c for c in table.columns if str(c).strip().lstrip("\ufeff").lower() in {"symbol", "ticker", "nse_symbol"}), None)
    if column is None:
        raise ValueError("Universe CSV must have a symbol, ticker, or nse_symbol column")
    symbols = []
    for item in table[column].dropna().astype(str):
        code = item.strip().upper()
        if not code or code in {"SYMBOL", "NAN"}:
            continue
        ticker = code if "." in code else f"{code}.NS"
        if ticker not in symbols:
            symbols.append(ticker)
    if not symbols:
        raise ValueError("No usable symbols in universe CSV")
    return symbols


def download_history(symbol: str, start: str, end: str | None = None,
                     retries: int = 2, pause: float = 1.0) -> pd.DataFrame:
    """Download daily bars; yfinance may return incomplete or unavailable history."""
    last_error = None
    for attempt in range(retries + 1):
        try:
            bars = yf.download(
                symbol, start=start, end=end, interval="1d", auto_adjust=True,
                actions=False, progress=False, threads=False, group_by="column",
            )
            if bars is None or bars.empty:
                raise ValueError("Yahoo Finance returned no daily bars")
            if isinstance(bars.columns, pd.MultiIndex):
                bars.columns = bars.columns.get_level_values(0)
            needed = ["Open", "High", "Low", "Close"]
            bars = bars.loc[:, [c for c in needed + ["Volume"] if c in bars.columns]].copy()
            missing = set(needed) - set(bars.columns)
            if missing:
                raise ValueError(f"Yahoo data missing columns: {sorted(missing)}")
            bars.index = pd.to_datetime(bars.index).tz_localize(None).normalize()
            bars = bars[~bars.index.duplicated(keep="last")].sort_index()
            bars = bars.dropna(subset=needed)
            if (bars[needed] <= 0).any().any():
                bars = bars[(bars[needed] > 0).all(axis=1)]
            return bars
        except Exception as exc:  # network/data failures should be reported per symbol
            last_error = exc
            if attempt < retries:
                time.sleep(pause * (attempt + 1))
    raise RuntimeError(f"{symbol}: failed to download Yahoo Finance history: {last_error}") from last_error
