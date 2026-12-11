import numpy as np
import pandas as pd
import main as M

btc = pd.read_parquet("../btc_1m.parquet")
t = pd.to_numeric(btc["time"]) if not pd.api.types.is_datetime64_any_dtype(btc["time"]) else btc["time"]
if not pd.api.types.is_datetime64_any_dtype(btc["time"]):
    t = pd.to_datetime(np.where(t > 1e14, t // 1000, t), unit="ms")
btc = btc.assign(time=t).sort_values("time").drop_duplicates("time")
close = btc.set_index("time")["close"].resample("5min").last()
r = np.log(close).diff().iloc[1:]
times = r.index.values
v = r.values
per_year = 365 * 24 * 12
rows = []
for label, m in [("1 hour", 12), ("4 hours", 48), ("1 day", 288)]:
    n = len(v) // m
    b = v[: n * m].reshape(n, m)
    ok = ~np.isnan(b).any(axis=1)
    b = b[ok]
    st = pd.to_datetime(times[: n * m].reshape(n, m)[ok][:, 0])
    x = b.sum(axis=1)
    var = b.var(axis=1, ddof=1) * per_year
    z = x / np.sqrt(m / per_year)
    z = z - z.mean()
    df = pd.DataFrame({"z": z, "var": var, "t": st})
    df = df[df["var"] > 0].reset_index(drop=True)
    for name, key in [("raw pooled (as v2)", None), ("scaled by calendar-month mean variance", df["t"].dt.to_period("M")),
                      ("scaled by calendar-quarter mean variance", df["t"].dt.to_period("Q")),
                      ("scaled by calendar-week mean variance", df["t"].dt.to_period("W"))]:
        d = df.copy()
        if key is not None:
            s = d.groupby(key)["var"].transform("mean")
            cnt = d.groupby(key)["var"].transform("size")
            d = d[cnt >= 5].copy()
            s = s[cnt >= 5]
            d["var"] = d["var"] / s
            d["z"] = d["z"] / np.sqrt(s)
        for regime, sel in [("all", d["t"] >= "2000"), ("2017-21", d["t"] < "2022-01-01"), ("2022-26", d["t"] >= "2022-01-01")]:
            dd = d[sel]
            for zmax in [0.6, "trim"] if key is None else ["trim"]:
                res = M.analyse(dd, zmax, 0)
                if res:
                    rows.append(dict(horizon=label, scaling=name, regime=regime, zmax=str(zmax), n_windows=res["n_windows"], a=res["a"], a_err=res["a_err"], chi2dof_fixed=res["chi2dof_fixed"]))
out = pd.DataFrame(rows)
out.to_csv("heterogeneity_check.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(2).to_string())
