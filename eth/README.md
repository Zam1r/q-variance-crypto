# ETH q-variance replication (same pipeline as the BTC follow-up)

Run order: fetch_daily.py; seconds/select_days.py, seconds/fetch.py, seconds/prepare.py (run inside seconds/); then convergence.py, low_trade.py, pooling.py, compare_period.py, shuffle_distribution.py, compare_btc.py.

Data:
- Daily: Yahoo ETH-USD adjusted close, 2017-11-09 to 2026-12-12 (data/eth_usd_yahoo_daily.csv). Binance ETHUSDT daily klines 2017-08-17 to 2026-11-30 for day selection.
- Seconds: Binance spot ETHUSDT aggTrades for 8 UTC days picked with the BTC rule (seconds/chosen_days.csv); Binance USDT-M futures ETHUSDT aggTrades and bookTicker for the two 2023 days (bookTicker files stop after 2024-03-30).
- Convergence units: calendar years 2018 to 2026 (Nov-Dec 2017 merged into 2018), 9 units against 12 for BTC.

Code is the BTC follow-up code with paths and labels changed. BTC reference results are in btc_ref/followup/results (taken from the follow-up patch).
Results: results/; figures (PNG and PDF): figures/. Side-by-side table: results/eth_vs_btc.csv.

Figures for the email are in email_figs/ (fig1.py to fig4.py, controls.py, make_pdf.py). make_pdf.py builds ETH Figures.pdf (4 pages) from src/fig1.png to src/fig4.png. Paths in the scripts are absolute and set for the layout on my machine (/workspace/qvariance); edit them to run elsewhere.
