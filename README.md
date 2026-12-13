# q-variance-crypto

Testing David Orrell's q-variance relation, σ²(z) = σ₀² + (z − z₀)²/2 with z = x/√T, on BTC, from seconds to months. Results are preliminary.

## Summary

- **Daily:** reproduces Orrell's BTC figure (σ₀ = 0.417, z₀ = 0.016 vs his ≈ 0.430, 0.020), free slope 0.44 [0.31, 0.60].
- **Seconds (10–60 s):** slope between 0.4 and 0.65 on 6 of 8 days; day-normalised pooled slope 0.51 [0.43, 0.58] (2019–21) and 0.63 [0.57, 0.69] (2022–26).
- **Intraday (1 hour – 1 day):** pooling 2017–2026 in one fit gives about 1.3, but scaling each window by its month's volatility brings it to 0.36–0.66 (look-ahead caveat, see step 5).
- **So far:** with volatility regimes accounted for, a slope near 0.5 holds from seconds to months; the steep intraday slope is mostly a pooling effect. Preliminary.
- **Follow-up, low-trade filter:** dropping low-trade periods changes the per-day slopes on the four flagged days by at most 0.06. The dip at z = 0 comes from windows with almost no price changes. The futures mid price removes the dip on 2023-10-12 only (slope 0.40 [0.35, 0.45]). Unweighted fits change σ₀ from 0.028 to 0.086 and from 0.045 to 0.092. Pooled over the 8 days, the slope goes from 1.13 to 0.80.
- **Follow-up, convergence (method suggested by D. Orrell):** with the coefficient fixed at 1/2, the daily R² is 0.19 for 1 year, 0.37 for 2, 0.53 for 3 and 0.89 for all 12. Shuffled returns go from −0.34 to −1.55. GARCH paths have a median of 0.65, and 1 of 50 reaches 0.89. Seconds data go from 0.88 to 0.94.
- **Follow-up, pooling:** daily raw slope 0.58 [0.37, 0.72], and 0.53 when scaled by trailing 60-day volatility. Seconds raw slope 0.79, against a toy-model prediction of 0.71.

![Daily reproduction](daily_repro/figures/btc_daily_repro.png)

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

## 6. Follow-up: low-trade filter, convergence, pooling (`followup/`)

Run order: `low_trade.py`, `convergence.py`, `pooling.py` (shared code in `common.py`). Outputs in `followup/results/` and `followup/figures/`. Fixed-coefficient fits here are unweighted fits of σ₀ and z₀ to 20 quantile bins, as in Orrell's code; the free slope is still reported for comparison.

**Low-trade filter.** Seconds with no trades are counted per window and per 5-minute block. Main filter: drop 5-minute blocks with more than 10% empty seconds. Alternatives: 5% and 20% blocks, windows with at most 10% empty seconds, windows with no empty seconds, and the same on zero 1-second returns.

| Day | Empty seconds | Kept | Free slope before → after | R² (slope 0.5) before → after |
|---|---|---|---|---|
| 2022-01-20 | 2.8% | 99% | 0.63 → 0.63 | 0.969 → 0.968 |
| 2023-10-12 | 10.8% | 51% | 0.54 → 0.52 | 0.907 → 0.857 |
| 2023-11-21 | 4.3% | 91% | 0.84 → 0.81 | 0.930 → 0.937 |
| 2025-06-26 | 8.3% | 71% | 0.53 → 0.49 | 0.859 → 0.789 |

Per-day slopes move by 0.05 or less under every filter. The dip in the centre bin on quiet days stays, because it comes from windows with very few price changes (21% of centre-bin windows on 2023-10-12 have two or fewer, against 0.3–0.5% on the 2021 days), not from seconds with no trades. On 2023-10-12 the futures best bid/ask mid has no dip (slope 0.40 [0.35, 0.45], R² 0.887). The low σ₀ values in the step 4 figure (0.028, 0.045) also came partly from the standard-error weighting, which gives the centre bins most of the weight. Unweighted fits give 0.086 and 0.092.

Pooled over all 8 days the slope falls from 1.13 [0.96, 1.28] to 0.80 [0.67, 0.97] (0.63 to 0.94 across the alternatives), mainly because the filter removes quiet periods and so narrows the spread of volatility levels.

![Before and after](followup/figures/low_trade_before_after.png)

**Convergence (method suggested by D. Orrell).** Instead of fitting the coefficient, calendar years are added to the daily sample in random order (20 orders), and the R² of the slope-0.5 curve is tracked. Daily data: T = 5…130 days, |z| ≤ 0.6, 20 quantile bins.

| Years mixed | 1 | 2 | 3 | 12 |
|---|---|---|---|---|
| BTC, mean R² | 0.19 | 0.37 | 0.53 | 0.89 |
| Shuffled returns | −0.34 | −0.48 | −0.67 | −1.55 |

A single year has only about 280 windows, so its R² is noisy. For 50 GARCH(1,1)-t paths fitted to BTC, the full-sample R² has median 0.65 (5–95%: 0.14–0.86), and 1 of 50 reaches BTC's 0.89. For seconds data after the filter, adding days gives R² 0.88 for one day and 0.94 for all 8.

![Convergence, daily](followup/figures/convergence_daily_controls.png)

**Pooling.** A toy model where every regime follows q-variance exactly (variance inverse-gamma with shape 3/2, z normal given variance) shows that pooling regimes with different σ₀ steepens the pooled curve. The effect is small when log σ₀² varies by up to about 0.4 and large beyond that. On BTC:

- Daily, |z| ≤ 0.6: raw pooled slope 0.58 [0.37, 0.72]. Scaled by trailing 60-day variance (no look-ahead, same share of windows): 0.53 [0.34, 0.69]. The toy predicts about 0.75 if σ₀ really varied as much as trailing variance does, so most of that variation looks like the variance noise q-variance already contains rather than separate regimes.
- Seconds: raw pooled 0.79 [0.65, 0.97], with most single days near 0.5. The toy with the between-day spread gives 0.71. Scaling by trailing 30-minute variance over-corrects (0.43 [0.38, 0.49]), and scaling by each day's mean variance (look-ahead) gives 0.57 [0.51, 0.67].

![Pooling](followup/figures/pooling.png)

**In short (checks suggested by D. Orrell).** Filtering out low-trade periods barely changes the per-day slopes, and the dip at z = 0 stays, because it comes from windows where the price hardly moves. The futures mid price removes that dip on 2023-10-12, but not on the other day checked. With the coefficient fixed at 1/2, the daily data fit the q-variance curve better as more years are added, while shuffled returns get worse. GARCH paths sometimes reach a similar R², so the convergence supports the fixed 1/2 but does not rule out other models. Scaling the daily windows by trailing volatility barely changes the slope, while at the seconds scale pooling days with very different volatility still steepens it. Preliminary.

## Current conclusion

Once volatility regimes are accounted for, q-variance with a slope near 0.5 holds for BTC from seconds to months. The apparent steep intraday slope is mostly a pooling effect, so how periods with different volatility levels are combined matters a lot. Preliminary.

## Next

- ETH
- A clean out-of-sample regime adjustment
- Deribit implied-vol smile vs Orrell's eq. 9 across expiries, including dailies
- Hedging

## References

- D. Orrell, Quantum Jump preprint
- D. Orrell & S. Qadir, [SSRN 7630979](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7630979)
- [q-variance challenge](https://github.com/q-variance/challenge)
- [Binance public data](https://data.binance.vision)
