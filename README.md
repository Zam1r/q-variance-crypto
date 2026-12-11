# q-variance-crypto

Testing David Orrell's **q-variance** property on Bitcoin, at intraday as well as daily timescales.

Q-variance is a prediction from the quantum model of financial markets: over a window of length *T*, the expected variance of returns, conditional on the scaled log price move *z*, follows

$$\sigma^2(z) = \sigma_0^2 + \frac{z^2}{2}, \qquad z = \frac{x}{\sqrt{T}}$$

where *x* is the log price change over the window and σ₀ is a minimum volatility. See the [q-variance challenge](https://github.com/q-variance/challenge) for the original statement and tests on equities.

## Data

- Binance spot **BTCUSDT 1-minute klines**, September 2017 to November 2026, from the public archive at [data.binance.vision](https://data.binance.vision).
- About 4.9 million minutes, resampled to **5-minute closes** to reduce microstructure noise.

`main.py` downloads the monthly files on first run and caches them as `btc_1m.parquet` (data files are not committed).

## Method

For each window length *m* (in 5-minute steps):

1. Split the 5-minute log returns into non-overlapping windows of *m* returns.
2. For each window, compute the log move *x* (sum of returns) and the annualised variance σ² (365-day year, since BTC trades continuously).
3. Scale *z = x/√T* with *T* in years, and subtract the mean of *z*.
4. Bin *z* into 20 equal bins on [−1, 1], average σ² in each bin (bins with fewer than 10 windows dropped), and fit σ² against *z*² by least squares.

Q-variance predicts a slope of **0.5**.

## Results

| Window | Windows | Fitted slope (theory 0.5) | σ₀ | R² |
|---|---|---|---|---|
| 1 hour | 80,930 | 0.900 | 0.455 | 0.976 |
| 4 hours | 20,232 | 0.888 | 0.501 | 0.863 |
| 1 day | 3,372 | 0.565 | 0.556 | 0.769 |
| 5 days | 674 | 0.956 | 0.520 | 0.679 |

The curvature is clearly present at every timescale. At the daily horizon the slope is close to the predicted 0.5; at intraday horizons it is noticeably steeper. These are preliminary results: the fit range, binning, annualisation convention and return sampling all affect the slope and are still being checked.

### 1 hour
![1 hour](qvar_1_hour.png)

### 4 hours
![4 hours](qvar_4_hours.png)

### 1 day
![1 day](qvar_1_day.png)

### 5 days
![5 days](qvar_5_days.png)

## Next steps

- Restrict the fit to the challenge range |z| ≤ 0.6 and compare annualisation conventions.
- Check robustness to the return sampling interval (1, 5, 30 minutes).
- Run the same test on simulated GBM and GARCH paths as null models.
- Extend to implied volatility and hedging using BTC options data.

## Running

```bash
pip install -r requirements.txt
python main.py
```
