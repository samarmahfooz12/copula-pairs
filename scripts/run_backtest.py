"""Run the walk-forward backtest and write results/metrics.json and results/equity.png.

    python -m scripts.run_backtest --source nse        # real NSE data (needs yfinance; downloads once)
    python -m scripts.run_backtest --source synthetic  # offline demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from copulapairs import backtest as B
from copulapairs import data as D


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["nse", "synthetic"], default="nse")
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--pairs", type=int, default=5)
    a = ap.parse_args()

    if a.source == "nse":
        prices, sectors = D.load_nse(), D.SECTORS
    else:
        prices, sectors = D.synthetic_market(n_days=2500)
    res = B.run(prices, sectors, B.Config(cost_bps=a.cost_bps, n_pairs=a.pairs))

    out = Path("results")
    out.mkdir(exist_ok=True)
    report = {
        "source": a.source,
        "period": [str(res.daily.index[0].date()), str(res.daily.index[-1].date())],
        "cost_bps": a.cost_bps,
        "copula": {**B.metrics(res.daily["copula"]), "trades": res.trades["copula"]},
        "cointegration": {**B.metrics(res.daily["coint"]), "trades": res.trades["coint"]},
        "windows": res.windows,
    }
    (out / f"metrics_{a.source}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("period", "copula", "cointegration")}, indent=1))

    import matplotlib.pyplot as plt

    ax = (1 + res.daily).cumprod().plot(figsize=(9, 4), title=f"Walk-forward equity ({a.source}, {a.cost_bps:g} bps)")
    ax.set_ylabel("growth of 1")
    plt.tight_layout()
    plt.savefig(out / f"equity_{a.source}.png", dpi=120)


if __name__ == "__main__":
    main()
