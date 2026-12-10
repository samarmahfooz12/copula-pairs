# Copula Pairs Trading

This project is a pairs-trading backtester for NSE stocks. Entry and exit signals come from **conditional probabilities under a fitted copula**, not from a z-score on the price spread. A **test for radial symmetry** flags pairs whose joint crashes and joint rallies behave differently, which a Gaussian model would misprice. The copula strategy is compared with the textbook **Engle–Granger cointegration** strategy under the same walk-forward protocol and the same costs.

```
prices ─► log returns ─► formation window (252 d)                  trading window (next 126 d)
                         ├ empirical CDFs (kept fixed out of sample) ─► u_t, v_t
                         ├ Kendall τ within sector → top pairs
                         ├ fit Gaussian / Student-t / Clayton / Gumbel / Frank by MLE, pick by AIC
                         └ radial-symmetry test (Cramér–von Mises, bootstrap p-value)
                                                                     m1 = P(U≤u | V=v) − ½,  m2 = P(V≤v | U=u) − ½
                                                                     M1, M2 = running sums → enter at ±0.6, exit at 0
                         roll forward 126 days and repeat ─► daily P&L net of 10 bps per leg
```

## Why copulas
A correlation coefficient summarizes dependence with one number. Real stock pairs can be far more dependent in crashes than in rallies (lower-tail dependence, like a Clayton copula), or the reverse (Gumbel). A copula separates that dependence structure from each stock's own return distribution. The conditional probability `P(U ≤ u | V = v)` then says how unusual today's move in stock 1 is, *given* stock 2's move, which gives a mispricing signal that does not assume normality.

The radial-symmetry test asks whether `(U, V)` and `(1−U, 1−V)` have the same distribution. A rejection means a symmetric family (Gaussian, t, Frank) is the wrong model for that pair. The test is related to my bachelor's thesis, an entropy-based test of the same hypothesis. This repo uses the standard Cramér–von Mises statistic so the backtest does not depend on unpublished work.

## Correctness checks (`pytest`, 32 tests, ~5 s)
- Every copula density integrates to 1, and every h-function is a valid conditional CDF and matches the numerical derivative of the density.
- MLE recovers the true parameter (within 15%) from 2,000 simulated draws, and AIC picks the true family.
- The symmetry test rejects a Clayton sample and keeps its false-rejection rate near 5% on Gaussian data.
- **No look-ahead:** changing future prices does not change any earlier position.
- Costs are charged on traded notional, including closing at the end of each window.
- The end-to-end walk-forward backtest runs on a synthetic market.

## Run
```bash
pip install -r requirements.txt
pytest -q
python -m scripts.run_backtest --source nse         # downloads NSE closes once (yfinance), writes results/
python -m scripts.run_backtest --source synthetic   # offline demo
```

## Design choices worth defending in an interview
- **Margins are fitted only on the formation window** and applied out of sample, clipped to `[1/(n+1), n/(n+1)]`. Re-ranking on trading-window data would leak the future.
- **Signals use the close of day t and trade over day t+1.** A position never earns the return that triggered it.
- **The cointegration baseline picks its own pairs** (most negative ADF statistic, 5% Engle–Granger critical value −3.34), so each method is judged on the pairs it would actually choose.
- **Capital is split equally across 5 slots.** Idle slots earn zero, so returns are on committed capital, not only on capital in open trades.
