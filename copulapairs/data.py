"""Price data: NSE universe via yfinance (cached to CSV), or a synthetic market for tests and demos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Liquid NSE large caps grouped by sector (Yahoo tickers use the .NS suffix).
SECTORS: dict[str, list[str]] = {
    "banks": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS", "INDUSINDBK.NS"],
    "it": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"],
    "fmcg": ["HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "DABUR.NS", "MARICO.NS"],
    "auto": ["MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS", "HEROMOTOCO.NS", "EICHERMOT.NS"],
    "pharma": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "LUPIN.NS"],
    "metals": ["TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "VEDL.NS", "SAIL.NS"],
}


def load_nse(start="2015-01-01", end="2025-12-31", cache: str | Path = "data/nse_close.csv") -> pd.DataFrame:
    """Adjusted closes for every ticker in SECTORS. Downloads once, then reads the CSV cache."""
    cache = Path(cache)
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf  # optional dependency, only needed for the real-data run

    tickers = [t for names in SECTORS.values() for t in names]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(cache)
    return px


def synthetic_market(n_days=1000, n_sectors=3, per_sector=4, seed=0) -> tuple[pd.DataFrame, dict]:
    """Stocks sharing a sector factor plus a mean-reverting idiosyncratic spread, with occasional
    joint crashes (lower-tail dependence), so both strategies have something to find."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols, sectors = {}, {}
    market = rng.normal(0.0003, 0.009, n_days)
    for s in range(n_sectors):
        factor = market + rng.normal(0, 0.008, n_days)
        crash = rng.uniform(size=n_days) < 0.01
        factor = np.where(crash, factor - rng.uniform(0.03, 0.06, n_days), factor)
        names = []
        for k in range(per_sector):
            ou = np.zeros(n_days)
            for t in range(1, n_days):
                ou[t] = 0.93 * ou[t - 1] + rng.normal(0, 0.006)
            r = factor + np.diff(ou, prepend=0) + rng.normal(0, 0.004, n_days)
            name = f"S{s}_{k}"
            cols[name] = 100 * np.exp(np.cumsum(r))
            names.append(name)
        sectors[f"sector{s}"] = names
    return pd.DataFrame(cols, index=idx), sectors
