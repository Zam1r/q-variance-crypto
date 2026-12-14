import numpy as np
import pandas as pd
import common as c
import convergence as cv
import compare_period as cp


def full_r2(p):
    w = c.daily_windows(p)
    b = c.qbins(w["z"].values, w["var"].values, 0.6, 20)
    return c.fit_fixed(b)["R2"], c.fit_free(b)["a"]


def main():
    btc_full = pd.read_csv("/workspace/qvariance/data/btc_usd_yahoo_daily.csv", parse_dates=["date"]).set_index("date")["adj_close"].dropna().sort_index()
    btc_full = btc_full[btc_full.index <= "2026-12-09"]
    series = {"ETH": c.load_daily(), "BTC same dates as ETH": cp.load_btc(), "BTC full": btc_full}
    rows = []
    for name, p in series.items():
        r0, a0 = full_r2(p)
        sh = []
        for k in range(50):
            rng = np.random.default_rng(500 + k)
            sh.append(full_r2(cv.shuffled_daily(p, rng)))
        sh = np.array(sh)
        rows.append(dict(series=name, n_days=len(p), R2_data=r0, a_data=a0, R2_shuffled_median=float(np.median(sh[:, 0])),
                         R2_shuffled_p95=float(np.percentile(sh[:, 0], 95)), share_shuffles_ge_data=float((sh[:, 0] >= r0).mean()),
                         a_shuffled_median=float(np.median(sh[:, 1]))))
    res = pd.DataFrame(rows)
    res.to_csv("results/shuffle_distribution.csv", index=False)
    print(res.round(3).to_string())
    g = pd.read_csv("results/convergence_garch_paths.csv")
    r0 = rows[0]["R2_data"]
    print("ETH GARCH paths with R2_all >= ETH data:", float((g["R2_all"] >= r0).mean()))


if __name__ == "__main__":
    main()
