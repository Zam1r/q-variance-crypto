import numpy as np
import pandas as pd

d = pd.read_csv("../data/ethusdt_binance_daily.csv", parse_dates=["date"])
d["rng"] = np.log(d.high / d.low)
d["y"] = d.date.dt.year
bad = pd.to_datetime([
    "2019-05-07", "2020-03-12", "2020-03-13", "2021-05-19", "2021-05-12",
    "2022-05-12", "2022-11-08", "2022-11-09", "2023-03-10", "2023-03-11",
    "2023-03-12", "2023-03-13",
])
ok = d[(d.n_trades >= 200000) & (~d.date.isin(bad))].copy()
plan = [
    (2019, "quiet", 0.15, None), (2020, "volatile", 0.85, None),
    (2021, "quiet", 0.15, None), (2021, "volatile", 0.85, None),
    (2022, "volatile", 0.85, None), (2023, "quiet", 0.15, ("2023-05-16", "2024-03-30")),
    (2023, "volatile", 0.85, ("2023-05-16", "2024-03-30")), (2025, "quiet", 0.15, None),
]
out = []
for y, kind, q, win in plan:
    pool = ok[ok.y == y]
    target = pool.rng.quantile(q)
    if win:
        w = pool[(pool.date >= win[0]) & (pool.date <= win[1])]
        target = pool.rng.quantile(q)
        pool = w
    pool = pool[~pool.date.isin([pd.Timestamp(x[0]) for x in out])]
    r = pool.iloc[(pool.rng - target).abs().argsort()[:1]].iloc[0]
    out.append((str(r.date.date()), y, kind, round(float(r.rng), 4), int(r.n_trades), round(float(target), 4)))
o = pd.DataFrame(out, columns=["date", "year", "kind", "hl_range", "n_trades", "year_quantile_target"])
o["regime"] = np.where(o.year <= 2021, "2017-21", "2022-26")
print(o.to_string())
o.to_csv("chosen_days.csv", index=False)
