# q-variance-crypto

Testing David Orrell's q-variance relation, σ²(z) = σ₀² + (z − z₀)²/2 with z = x/√T, on BTC, from seconds to months. Results are preliminary.

## 1. First pass: intraday BTC

Binance BTCUSDT 1-minute klines (Sep 2017 – Nov 2026), resampled to 5-minute returns. Non-overlapping windows, 20 equal-width bins on [−1, 1], slope from a least-squares fit of σ² against z².

| Horizon | 1 hour | 4 hours | 1 day | 5 days |
|---|---|---|---|---|
| Fitted slope | 0.900 | 0.888 | 0.565 | 0.956 |

<p align="center">
  <img src="figures/step1_qvar_1_hour.png" alt="Step 1, 1 hour" width="22%" />
  <img src="figures/step1_qvar_4_hours.png" alt="Step 1, 4 hours" width="22%" />
  <img src="figures/step1_qvar_1_day.png" alt="Step 1, 1 day" width="22%" />
  <img src="figures/step1_qvar_5_days.png" alt="Step 1, 5 days" width="22%" />
</p>

Led to: the numbers were fragile (handling exchange outages alone changed them), so the next step added uncertainty estimates and null models.

## 2. Upgrade: bootstrap CIs, nulls, robustness (`main.py`)

Same data, with |z| ≤ 0.6, 20 quantile bins, fits weighted by bin standard errors, a 14-day block bootstrap (200 reps), and windows touching outages dropped. Null models: shuffled returns, GBM, GARCH(1,1)-t. Horizon scan from 15 minutes to 30 days.

Free slope a [95% CI], prediction 0.5:

| Horizon | Real BTC | Shuffled | GBM | GARCH(1,1)-t |
|---|---|---|---|---|
| 1 hour | 1.278 [1.126, 1.438] | 0.321 | −0.008 | 0.880 |
| 4 hours | 1.369 [1.143, 1.528] | 0.184 | 0.005 | 0.672 |
| 1 day | 1.342 [0.875, 1.808] | 0.051 | 0.002 | 0.483 |
| 5 days | 0.762 [0.435, 1.356] | 0.004 | −0.004 | 0.205 |

By period (5-minute, no bootstrap):

| Period | 1 hour | 4 hours | 1 day | 5 days |
|---|---|---|---|---|
| 2017-09 to 2021-12 | 1.379 | 1.579 | 1.139 | 0.772 |
| 2022-01 to 2026-11 | 0.888 | 0.973 | 0.602 | 0.442 |

By fit range (full period): |z| ≤ 1.0 gives 1.135 / 1.172 / 0.722 / 0.564.

![Slope vs horizon](figures/fig_slope_vs_horizon.png)
![Null models](figures/fig_nulls.png)
![q-variance panels](figures/fig_qvariance_panels.png)
![Linearised fits](figures/fig_linearised.png)

Led to: an apparently steep intraday slope, well above 0.5 and above GARCH, but strongly dependent on the period.

## 3. Daily reproduction of Orrell's BTC figure (`daily_repro/`)

Challenge method on Yahoo BTC-USD, Jul 2015 – Jul 2025 (the ten years before his Wilmott July 2025 figure): T = 5…130 days in steps of 5, √252 annualisation, ddof = 0, |z| ≤ 0.6, 60 bins, 180-day block bootstrap.

| | σ₀ | z₀ | free slope |
|---|---|---|---|
| This reproduction | 0.417 [0.37, 0.47] | 0.016 [−0.05, 0.07] | 0.44 [0.31, 0.60] |
| Orrell's curve (digitised) | ≈ 0.430 | ≈ 0.020 | |

With 365-day annualisation σ₀ = 0.505, which does not match.

![Daily reproduction](daily_repro/figures/btc_daily_repro.png)

Led to: the pipeline reproduces his daily result.

## 4. Seconds-level test (`seconds/`)

Mirrors the AAPL 10–60 s figure in Orrell & Qadir (SSRN 7630979). Binance aggTrades for 8 UTC days (2019-03-11, 2020-01-08, 2021-10-07, 2021-11-26, 2022-01-20, 2023-10-12, 2023-11-21, 2025-06-26), each chosen near the 15th (quiet) or 85th (volatile) percentile of its year's daily high/low range. 1-second last-trade prices, T = 10…60 s, 20 quantile bins, trimmed to the 1st–99th percentile of z, block bootstrap within day.

| Day | 2019-03-11 | 2020-01-08 | 2021-10-07 | 2021-11-26 | 2022-01-20 | 2023-10-12 | 2023-11-21 | 2025-06-26 |
|---|---|---|---|---|---|---|---|---|
| Slope | 1.54 | 0.56 | 0.41 | 0.51 | 0.63 | 0.54 | 0.84 | 0.53 |

6 of 8 days fall between 0.4 and 0.65.

| Pooled | All days, raw | Day-normalised, 2019–21 | Day-normalised, 2022–26 |
|---|---|---|---|
| Slope | 1.13 [0.97, 1.27], χ²/dof ≈ 1300 | 0.51 [0.43, 0.58] | 0.63 [0.57, 0.69] |

Bid-ask bounce checks (2 s and 5 s sampling, VWAP, bid-side, ask-side, bid/ask mid proxy, futures book mid on 2 days: 0.40 and 0.76) move single days by up to about 0.9, but every per-day slope stays below 1.2.

![Seconds, day-normalised](seconds/figures/fig_seconds_pooled_normalised.png)
![Seconds, per day](seconds/figures/fig_seconds_per_day_trim.png)
![Bounce robustness](seconds/figures/fig_bounce_robustness.png)

Led to: at seconds BTC is close to 0.5, while pooling days with very different volatility levels gives about 1.1. This suggested the steep slope in step 2 comes from pooling regimes.

## 5. Pooling check on the step-2 data (`seconds/heterogeneity_check.py`)

Each window's variance and z² are divided by the mean variance of its calendar month, quarter or week. Trimmed fit range (1st–99th percentile of z).

| Horizon | Raw, \|z\| ≤ 0.6 | Raw, trimmed | Month-scaled | Quarter-scaled | Week-scaled |
|---|---|---|---|---|---|
| 1 hour | 1.278 | 0.996 | 0.659 | 0.721 | 0.548 |
| 4 hours | 1.369 | 1.124 | 0.493 | 0.657 | 0.453 |
| 1 day | 1.342 | 0.713 | 0.364 | 0.459 | 0.231 |

Caveat: the scaling uses the mean of the same period, so it looks ahead. It is a diagnostic, not a clean test.

Led to: most of the steep intraday slope comes from pooling periods with different volatility levels.

## Current conclusion

Once volatility regimes are accounted for, q-variance with a slope near 0.5 holds for BTC from seconds to months. The apparent steep intraday slope is mostly a pooling effect, so how periods with different volatility levels are combined matters a lot. Preliminary.

## Next

- ETH
- A clean out-of-sample regime adjustment
- Deribit implied-vol smile vs Orrell's eq. 9 across expiries, including dailies
- Hedging

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads the monthly Binance zips and caches `btc_1m.parquet`. Output: `figures/`, `results.csv`.

| Flag | Effect |
|---|---|
| `--quick` | fewer bootstrap reps, coarser scan, no robustness checks |
| `--boot N` | bootstrap reps (default 200) |
| `--zmax X` | fit range \|z\| ≤ X (default 0.6) |
| `--bins uniform` | equal-width bins instead of equal-count |
| `--ddof 0` | population variance in each window |
| `--block-days N` | bootstrap block length in days (default 14) |
| `--garch-dist normal` | Gaussian GARCH innovations |
| `--skip-nulls` | real data only |
| `--skip-robustness` | skip subperiod and step checks |
| `--show` | open the figures |

Daily reproduction, from `daily_repro/` (Yahoo data included in `data/`):

```bash
python main.py      # results.csv, results.json
python figure.py    # figures/btc_daily_repro.png, vs_digitised.json
python compare.py   # R² against Orrell's digitised curve
```

Seconds-level test, from `seconds/`:

```bash
python fetch.py                # downloads aggTrades and bookTicker zips into data/raw
python prepare.py              # builds 1-second series in data/series
python main.py                 # results_spot.csv, results_futures.csv, figures/
python horizon_extra.py        # horizon_extra.csv
python heterogeneity_check.py  # step 5, heterogeneity_check.csv; needs ../btc_1m.parquet
```

`chosen_days.csv` holds the 8 days used. `select_days.py` regenerates it, but the 2019 quiet day is a near tie, so re-running it can pick a different day depending on the pandas version.

## References

- D. Orrell, Quantum Jump preprint
- D. Orrell & S. Qadir, [SSRN 7630979](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7630979)
- [q-variance challenge](https://github.com/q-variance/challenge)
- [Binance public data](https://data.binance.vision)
