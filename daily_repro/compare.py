import numpy as np
from main import HORIZONS, load, windows, bins_uniform, r2, model, fit_all

p = load("data/btc_usd_yahoo_daily.csv", "2015-07-01", "2025-07-01")
for hname, hz in HORIZONS.items():
    for py in [252.0, 365.0]:
        df = windows(p, hz, py, 0)
        c, m, _, n = bins_uniform(df, 0.6)
        pred = model(c, 0.430, 0.020)
        f = fit_all(df, 0.6)
        print(hname, int(py), "R2 vs Orrell's curve (0.430,0.020):", round(r2(m, pred), 3), "| own fit sigma0", round(f["sigma0_free_z0"], 3), "R2", round(f["R2_fixed_half"], 3), "windows", len(df))
p2 = load("data/btc_usd_yahoo_daily.csv", "2015-07-01", "2025-07-01")
print(p2.index[0], p2.index[-1], len(p2))
