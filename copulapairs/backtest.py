"""Walk-forward backtest: form on `formation` days, trade the next `trading` days, roll forward."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import strategy as S


@dataclass
class Config:
    formation: int = 252          # ~1 year
    trading: int = 126            # ~6 months
    n_pairs: int = 5              # capital is split equally across this many slots
    cost_bps: float = 10.0        # per leg, per unit of traded notional
    copula_entry: float = 0.6
    z_entry: float = 2.0
    test_symmetry: bool = True


@dataclass
class Result:
    daily: pd.DataFrame                       # columns: copula, coint
    trades: dict = field(default_factory=dict)
    windows: list = field(default_factory=list)


def run(prices: pd.DataFrame, sectors: dict[str, list[str]], cfg: Config = Config()) -> Result:
    prices = prices.dropna(axis=1, thresh=int(0.95 * len(prices))).ffill().dropna()
    logp = np.log(prices)
    rets = prices.pct_change().iloc[1:]
    logret = logp.diff().iloc[1:]
    logp = logp.iloc[1:]
    pairs = S.sector_pairs(sectors, set(prices.columns))

    out = {"copula": [], "coint": []}
    trades = {"copula": 0, "coint": 0}
    windows = []
    start = 0
    while start + cfg.formation + 5 <= len(rets):
        f = slice(start, start + cfg.formation)
        t = slice(start + cfg.formation, min(start + cfg.formation + cfg.trading, len(rets)))
        idx = rets.index[t]

        # Copula strategy: highest Kendall tau pairs, best-AIC copula per pair.
        chosen = S.rank_by_tau(logret.iloc[f], pairs)[: cfg.n_pairs]
        cop = np.zeros(len(idx))
        info = []
        for tau, (a, b) in chosen:
            m = S.form_copula(logret[a].values[f], logret[b].values[f], cfg.test_symmetry)
            pos = S.copula_positions(m, logret[a].values[t], logret[b].values[t], cfg.copula_entry)
            cop += S.pair_returns(pos, rets[a].values[t], rets[b].values[t], cfg.cost_bps) / cfg.n_pairs
            trades["copula"] += S.count_trades(pos)
            info.append({"pair": f"{a}/{b}", "tau": round(tau, 3), "copula": m.fit.family,
                         "sym_p": round(m.sym_pvalue, 3)})

        # Baseline: most strongly cointegrated pairs (Engle–Granger, 5% level).
        models = sorted(((S.form_coint(logp[a].values[f], logp[b].values[f]), (a, b)) for a, b in pairs),
                        key=lambda x: x[0].adf)
        co = np.zeros(len(idx))
        for m, (a, b) in [x for x in models if x[0].cointegrated][: cfg.n_pairs]:
            pos = S.coint_positions(m, logp[a].values[t], logp[b].values[t], cfg.z_entry)
            co += S.pair_returns(pos, rets[a].values[t], rets[b].values[t], cfg.cost_bps) / cfg.n_pairs
            trades["coint"] += S.count_trades(pos)

        out["copula"].append(pd.Series(cop, idx))
        out["coint"].append(pd.Series(co, idx))
        windows.append({"trade_start": str(idx[0].date()), "pairs": info})
        start += cfg.trading

    daily = pd.DataFrame({k: pd.concat(v) for k, v in out.items()})
    return Result(daily, trades, windows)


def metrics(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    vol = r.std() * np.sqrt(252)
    years = len(r) / 252
    return {
        "annual_return": float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0,
        "annual_vol": float(vol),
        "sharpe": float(r.mean() * 252 / vol) if vol > 0 else 0.0,
        "max_drawdown": float(dd.min()),
        "total_return": float(eq.iloc[-1] - 1),
        "days": int(len(r)),
    }
