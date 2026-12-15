# q-variance-crypto

Testing David Orrell's q-variance relation, σ²(z) = σ₀² + (z − z₀)²/2 with z = x/√T, on BTC, from seconds to months. Results are preliminary.

## Summary

- **Daily:** reproduces Orrell's BTC figure (σ₀ = 0.417, z₀ = 0.016 vs his ≈ 0.430, 0.020), free slope 0.44 [0.31, 0.60].
- **Seconds (10–60 s):** slope between 0.4 and 0.65 on 6 of 8 days; day-normalised pooled slope 0.51 [0.43, 0.58] (2019–21) and 0.63 [0.57, 0.69] (2022–26).
- **Intraday (1 hour – 1 day):** pooling 2017–2026 in one fit gives about 1.3, but scaling each window by its month's volatility brings it to 0.36–0.66 (look-ahead caveat, see step 5).
- **So far:** with volatility regimes accounted for, a slope near 0.5 holds from seconds to months; the steep intraday slope is mostly a pooling effect. Preliminary.
- **Follow-up, low-trade filter:** dropping low-trade periods changes the per-day slopes on the four flagged days by at most 0.04 under the main filter (up to 0.21 under the stricter alternatives). The dip at z = 0 comes from windows with almost no price changes. The futures mid price removes the dip on 2023-10-12 only (slope 0.40 [0.35, 0.45]). Unweighted fits change σ₀ from 0.028 to 0.086 and from 0.045 to 0.092. Pooled over the 8 days, the slope goes from 1.13 to 0.80.
- **Follow-up, convergence (method suggested by D. Orrell):** with the coefficient fixed at 1/2, the daily R² is 0.19 for 1 year, 0.37 for 2, 0.53 for 3 and 0.89 for all 12. Shuffled returns go from −0.34 to −1.55. GARCH paths have a median of 0.65, and 1 of 50 reaches 0.89. Seconds data go from 0.88 to 0.94.
- **Follow-up, pooling:** daily raw slope 0.58 [0.37, 0.72], and 0.53 when scaled by trailing 60-day volatility. Seconds raw slope 0.79, against a toy-model prediction of 0.71.
- **Follow-up, round 2 (bid-ask bounce):** the vertical line at z = 0 and the parabolas through the origin come from windows where the price only moves between two values, usually the bid and the ask one cent apart. On 2023-10-12, 34% of windows are like that. Dropping them takes the pooled seconds-scale slope from 1.13 to 0.66. Figures A to F are in section 7.
- **ETH:** the seconds-scale results mostly carry over: pooled, filtered 10–60 s data follow the fixed curve closely (R² 0.967), with free slope 0.61 [0.50, 0.69] (BTC 0.79), falling to 0.44 when scaled by the day's mean variance (BTC 0.57). The low-trade filter keeps 29% of ETH windows over the 8 days (BTC 75%); without it the pooled ETH slope is 1.03 [0.90, 1.13] (BTC 1.13). The daily convergence is weaker than for BTC: with the coefficient fixed at 1/2, R² goes from 0.06 for 1 year to 0.27 for all 9 years, against 0.89 for BTC over 12 years (0.74 over the same dates). 38% of GARCH paths reach the ETH value. The daily free slope is 0.38 [0.17, 0.52] (BTC 0.58). Figures in section 8.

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

Under the main filter the per-day slopes of these four days move by 0.04 or less; under the stricter alternatives they move by up to 0.21 (2023-11-21 with 5% blocks). The dip in the centre bin on quiet days stays, because it comes from windows with very few price changes (21% of centre-bin windows on 2023-10-12 have two or fewer, against 0.3–0.5% on the 2021 days), not from seconds with no trades. On 2023-10-12 the futures best bid/ask mid has no dip (slope 0.40 [0.35, 0.45], R² 0.887). The low σ₀ values in the step 4 figure (0.028, 0.045) also came partly from the standard-error weighting, which gives the centre bins most of the weight. Unweighted fits give 0.086 and 0.092.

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

## 7. Round 2: the vertical line and the parabolas (`followup/round2/`)

If a window of one-second returns only contains two prices, every non-zero return is +d or −d and they alternate. A window that ends where it started then has z = 0 (the vertical line), and one that ends one tick away has v = (nT − 1)/(T − 1) · z², a parabola through the origin. On the 8 days, every two-price window follows this to rounding error. The two prices are the bid and the ask: in these windows over 99.9% of the trades at the lower price are sell orders and over 99.9% of the trades at the higher price are buy orders (pooled over the 8 days; the lowest single day is 2019-03-11 at 97% and 99%).

Such windows are mostly in quiet periods. They are 34% of all windows on 2023-10-12, 23% on 2025-06-26 and 17% on 2023-11-21, and 2% or less on the other five days. These percentages are of windows in which the price moves at all; windows where it never moves (1.0% on 2023-10-12) are left out, as elsewhere in the repo.

Removing them changes the pooled slope over the 8 days as follows (free-fit coefficient, 95% block-bootstrap interval):

| Filter | Windows kept | Pooled slope |
|---|---|---|
| none | 100% | 1.13 [0.96, 1.28] |
| at least 3 distinct prices | 90% | 0.66 [0.58, 0.73] |
| drop pure alternation | 91% | 0.66 [0.58, 0.74] |
| price range above 3 cents | 90% | 0.65 [0.57, 0.73] |
| drop windows dominated by one jump | 89% | 0.87 [0.73, 1.02] |
| low-trade filter | 75% | 0.80 [0.67, 0.97] |
| low-trade filter and at least 3 distinct prices | 70% | 0.63 [0.56, 0.70] |

The filter also removes the quietest genuine windows, so it is not a perfectly clean fix, and the dip near z = 0 on some days is still there. Figures A to E are in `followup/round2/figures/`, Figure F is the daily convergence figure on a common −1 to 1 scale, and `Round2_Figures.pdf` has all six. Numbers are in `followup/round2/results/` and the derivation is in `followup/round2/FINDINGS.md`.

Run order: `features.py`, `trades.py`, `analysis.py`, `characterise.py`, `figA.py` to `figF.py`, `build.py`. The paths are set for the layout on my machine (`/workspace/qvariance`), and `figF.py` reads the output of `followup/convergence.py`. The per-window tables go in `followup/round2/data/` and are not committed.

## 8. ETH (`eth/`)

The same pipeline on ETH: Yahoo ETH-USD daily data for the convergence test (9 calendar years, 2018 to 2026) and 8 days of Binance ETHUSDT aggTrades at the seconds scale. See `eth/README.md` for the run order and `eth/results/eth_vs_btc.csv` for the side-by-side table.

- Seconds scale: pooled, filtered data follow the fixed curve closely (R² 0.967), with free slope 0.61 [0.50, 0.69] (BTC 0.79). The filter keeps 29% of ETH windows over the 8 days (BTC 75%), and without it the pooled slope is 1.03 [0.90, 1.13] (BTC 1.13). Seven of the eight single ETH days have a free slope between 0.23 and 0.49, and the pooled value is above 1/2. Scaling by the day's mean variance gives 0.44 and by trailing 30-minute variance 0.38.
- Daily convergence: with the coefficient fixed at 1/2, the R² goes from 0.06 for 1 year to 0.27 for all 9 years (BTC 0.89 over 12 years, 0.74 over the same dates). 4% of shuffled-return series and 38% of GARCH paths reach the ETH value, so the daily ETH data is not clearly separated from GARCH.
- The low-trade filter keeps only 0.4% and 5.7% of windows on the two 2023 days checked. With the futures mid price the dip near z = 0 is largely removed on 2023-10-28 (R² 0.950 to 0.987) but only partly on 2023-08-22 (0.606 to 0.835).

The figures below are the four ETH figures in `ETH Figures.pdf` (in `eth/email_figs/`).

![ETH Figure 1](eth/email_figs/src/fig1.png)

ETH Figure 1. ETH variance against z for 10–60 s windows on 2023-10-28 (top) and 2023-08-22 (bottom): all spot last-trade windows (left), windows in 5-minute blocks with at most 10% of seconds without trades (middle), and the futures bid-ask mid price (right). The binned means of the trade price dip near z = 0 on both days. The low-trade filter keeps only 0.4% and 5.7% of windows, so the middle panels say little. With the mid price the dip is largely removed on 2023-10-28 (R² 0.950 to 0.987) but only partly on 2023-08-22 (0.606 to 0.835).

![ETH Figure 2](eth/email_figs/src/fig2.png)

ETH Figure 2. R² of the daily ETH data against the fixed q-variance curve as more calendar years are added. (a) The average rises from about 0.06 with one year to 0.27 with all 9 years, much less than the 0.89 for BTC over 12 years. (b) 4% of shuffled-return series and 38% of GARCH paths reach the ETH value. (c) Over the same dates, BTC rises to 0.74. (d) Scaled by trailing 60-day variance, the ETH average ends at −0.31.

![ETH Figure 3](eth/email_figs/src/fig3.png)

ETH Figure 3. ETH at 10–60 s, with the low-trade filter, on 8 days. (a) As days are added, the average R² rises from 0.61 to 0.97; (b) after scaling by trailing 30-minute variance, from 0.46 to 0.87. (c) Pooled over the 8 days the binned means follow the fixed curve closely (R² 0.967), but the free-fit coefficient is 0.61. (d) Scaling by each day's mean variance brings it to 0.44. (e) Free-fit coefficients by day and pooled, with 95% block-bootstrap intervals.

![ETH Figure 4](eth/email_figs/src/fig4.png)

ETH Figure 4. (a) Free-fit coefficients for BTC and ETH with 95% intervals. ETH daily: 0.38 unscaled and 0.29 after scaling by trailing volatility (BTC 0.58 and 0.53). ETH 10–60 s: 0.61 pooled (BTC 0.79), 0.44 scaled by the day's mean variance (BTC 0.57), 0.38 scaled by trailing 30-minute variance (BTC 0.43). (b) Toy model: pooling regimes that each obey q-variance exactly raises the coefficient above 1/2; at the spread between days, the curve gives about 0.82 for BTC and 0.69 for ETH, and running the toy model on each asset's 8 actual day variances gives 0.71 for BTC and 0.72 for ETH.

## Current conclusion

Once volatility regimes are accounted for, q-variance with a slope near 0.5 holds for BTC from seconds to months. The apparent steep intraday slope is mostly a pooling effect, so how periods with different volatility levels are combined matters a lot. Preliminary.

## Next

- A clean out-of-sample regime adjustment
- Deribit implied-vol smile vs Orrell's eq. 9 across expiries, including dailies
- Hedging

## References

- D. Orrell, Quantum Jump preprint
- D. Orrell & S. Qadir, [SSRN 7630979](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7630979)
- [q-variance challenge](https://github.com/q-variance/challenge)
- [Binance public data](https://data.binance.vision)
