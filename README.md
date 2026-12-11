# q-variance-crypto

Testing David Orrell's q-variance relation on intraday Bitcoin data.

Q-variance predicts that, for price moves over a window of length T, the variance conditional on the scaled move z = x/√T follows

$$\sigma^2(z) = \sigma_0^2 + \frac{(z - z_0)^2}{2}$$

so a plot of σ² against z should be a parabola with curvature fixed at 1/2. This repo checks that on BTCUSDT minute data from Binance (Aug 2017 to Nov 2026), across horizons from 15 minutes to 30 days, and compares it against null models that should not show the effect.

Results are preliminary.

![Free slope vs horizon](figures/fig_slope_vs_horizon.png)

## Method

1. Download Binance BTCUSDT 1-minute klines (monthly zips, SHA-256 checked) and build log returns at a 5-minute step to reduce bid-ask noise.
2. Split into non-overlapping windows of length T. Windows that touch an exchange outage are dropped.
3. For each window compute the log move x and the realised variance σ² (annualised with 365 days, ddof = 1), and set z = x/√T (de-meaned).
4. Bin z into 20 equal-count bins within |z| ≤ 0.6 and average σ² in each bin.
5. Fit σ² = σ₀² + a(z − z₀)² two ways, weighted by the bin standard errors:
   - free slope a, compared with the predicted 0.5
   - a fixed at 0.5, reporting χ²/dof and R²
6. Confidence intervals come from a 14-day block bootstrap (200 reps).
7. Repeat on three nulls built from the same data:
   - **Shuffled**: returns randomly reordered (keeps fat tails, destroys volatility clustering)
   - **GBM**: constant-volatility Gaussian returns
   - **GARCH(1,1)** with Student-t innovations, fitted to the BTC returns

## Results

Free slope a with 95% bootstrap CI (5-minute returns, |z| ≤ 0.6). Prediction is 0.5.

| Horizon | Real BTC | Shuffled | GBM | GARCH(1,1)-t | χ²/dof with a = 0.5 |
|---|---|---|---|---|---|
| 1 hour | 1.278 [1.126, 1.438] | 0.321 | −0.008 | 0.880 | 28.2 |
| 4 hours | 1.369 [1.143, 1.528] | 0.184 | 0.005 | 0.672 | 13.9 |
| 1 day | 1.342 [0.875, 1.808] | 0.051 | 0.002 | 0.483 | 2.6 |
| 5 days | 0.762 [0.435, 1.356] | 0.004 | −0.004 | 0.205 | 2.5 |

![q-variance panels](figures/fig_qvariance_panels.png)

![Linearised fits](figures/fig_linearised.png)

![Null models](figures/fig_nulls.png)

What this shows so far:

- BTC has a clear parabola at every horizon, which GBM doesn't, and it is much stronger than in shuffled returns, so it comes from volatility clustering rather than fat tails alone.
- At intraday horizons the slope is well above 0.5 and above what GARCH produces, so a = 0.5 is rejected there.
- At daily and longer horizons the intervals are wide and include 0.5.

## Caveats

The slope depends on the period and the fit range, so none of these numbers should be read as final.

Free slope by subperiod (no bootstrap):

| Period | Step | 1 hour | 4 hours | 1 day | 5 days |
|---|---|---|---|---|---|
| 2017-09 to 2021-12 | 5m | 1.379 | 1.579 | 1.139 | 0.772 |
| 2022-01 to 2026-11 | 5m | 0.888 | 0.973 | 0.602 | 0.442 |
| Full | 1m | 1.514 | 1.422 | 1.119 | 0.793 |
| Full | 30m | n/a | 1.268 | 0.869 | 0.794 |

Free slope by fit range (5-minute, full period):

| \|z\| ≤ | 1 hour | 4 hours | 1 day | 5 days |
|---|---|---|---|---|
| 0.4 | 1.556 | 1.595 | 1.436 | 0.597 |
| 0.6 | 1.278 | 1.369 | 1.342 | 0.762 |
| 1.0 | 1.135 | 1.172 | 0.722 | 0.564 |
| 1.5 | 1.044 | 1.012 | 0.671 | 0.629 |

The 2022–2026 period sits much closer to 0.5 than 2017–2021.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads about 110 monthly zips from Binance and caches them as `btc_1m.parquet`. A full run takes about a minute after that and writes `figures/` and `results.csv`.

Options:

| Flag | Effect |
|---|---|
| `--quick` | fewer bootstrap reps, coarser scan, no robustness checks (about 20 s) |
| `--boot N` | number of bootstrap reps (default 200) |
| `--zmax X` | fit range \|z\| ≤ X (default 0.6) |
| `--bins uniform` | equal-width bins instead of equal-count |
| `--ddof 0` | population variance in each window |
| `--block-days N` | bootstrap block length in days (default 14) |
| `--garch-dist normal` | Gaussian GARCH innovations instead of Student-t |
| `--skip-nulls` | real data only |
| `--skip-robustness` | skip the subperiod and step checks |
| `--show` | open the figures |

## Next steps

- Compare with Orrell's daily-data benchmark (σ₀ = 0.259, z₀ = 0.021) on the same footing
- Look into why the slope changes between 2017–2021 and 2022–2026
- Extend to ETH and other liquid pairs
- Move on to implied volatility (Deribit options) and hedging

## References

- D. Orrell, q-variance preprint and the [q-variance challenge](https://github.com/q-variance/challenge)
- [Binance public data](https://data.binance.vision)
