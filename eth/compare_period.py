import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c
import convergence as cv

START = "2017-11-09"


def load_btc():
    d = pd.read_csv("/workspace/qvariance/data/btc_usd_yahoo_daily.csv", parse_dates=["date"]).set_index("date")
    p = d["adj_close"].dropna().sort_index()
    return p[p.index >= START]


def prep(p):
    w = c.daily_windows(p)
    w["unit"] = w["start"].dt.year.clip(lower=2018)
    return w


def main():
    rng = np.random.default_rng(7)
    series = {"ETH": c.load_daily(), "BTC (same dates as ETH)": load_btc()}
    rows = []
    curves = {}
    for name, p in series.items():
        w = prep(p)
        sh = prep(cv.shuffled_daily(p, rng))
        for zr in [0.6, 0.8, 1.0]:
            R, _ = cv.curve(w, "unit", zr, rng)
            Rs, _ = cv.curve(sh, "unit", zr, rng)
            b = c.qbins(w["z"].values, w["var"].values, zr, 20)
            fx, ff = c.fit_fixed(b), c.fit_free(b)
            curves[(name, zr)] = (R, Rs)
            rows.append(dict(series=name, zr=zr, start=str(p.index[0].date()), end=str(p.index[-1].date()), units=R.shape[1],
                             R2_first=float(np.nanmean(R[:, 0])), R2_all=float(np.nanmean(R[:, -1])),
                             R2_all_shuffled=float(np.nanmean(Rs[:, -1])), a_free=ff["a"], s0=fx["s0"]))
    res = pd.DataFrame(rows)
    res.to_csv("results/compare_same_period.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    for ax, zr in zip(axs, [0.6, 0.8, 1.0]):
        for name, col in [("ETH", "tab:purple"), ("BTC (same dates as ETH)", "tab:orange")]:
            R, Rs = curves[(name, zr)]
            k = np.arange(1, R.shape[1] + 1)
            ax.plot(k, np.nanmean(R, 0), color=col, lw=2.5, label=f"{name}")
            ax.plot(k, np.nanmean(Rs, 0), color=col, lw=1.5, ls="--", label=f"{name}, shuffled returns")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(1, 9)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel("Number of calendar years mixed (2018 to 2026)")
        ax.set_title(f"|z| <= {zr}", fontsize=11)
        ax.legend(loc="lower right", fontsize=8)
    axs[0].set_ylabel("Average running R$^2$ against fixed q-variance curve (20 random orders)")
    fig.suptitle("Daily convergence test, ETH vs BTC over the same dates (Nov 2017 to Dec 2026), T = 5 to 130 days (shuffled curves below -1 are cut off)", fontsize=12)
    plt.tight_layout()
    plt.savefig("figures/compare_same_period.png", dpi=130)
    plt.savefig("figures/compare_same_period.pdf")
    plt.close()


if __name__ == "__main__":
    main()
