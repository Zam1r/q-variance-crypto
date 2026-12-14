import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12.5, "xtick.labelsize": 11, "ytick.labelsize": 11})
B = "/workspace/qvariance/eth/btc_ref/followup/results/"
Q = "/workspace/qvariance/eth/results/"


def pick(res, pre, zr):
    m = res["analysis"].str.startswith(pre)
    if zr is not None:
        m &= res["zr"].astype(str) == zr
    return res[m].iloc[0]


def main():
    P = {"BTC": pd.read_csv(B + "pooling.csv"), "ETH": pd.read_csv(Q + "pooling.csv")}
    items = [("daily raw pooled", "0.6", "Daily, unscaled\n($|z| \\leq 0.6$)"),
             ("daily scaled by trailing 60d variance, |zs|", None, "Daily, scaled by trailing\n60-day variance\n(same share of windows)"),
             ("seconds raw pooled, 8 days, filtered", "trim", "10-60 s, unscaled\n(8 days pooled)"),
             ("seconds scaled by trailing 30-min variance, filtered", "trim", "10-60 s, scaled by trailing\n30-min variance"),
             ("seconds scaled by own-day mean variance (look-ahead), filtered", "trim", "10-60 s, scaled by own day's\nmean variance (uses future data)")]
    toy = [("toy seconds: sigma0^2 = day mean var / 2 per day, pooled", "trim")]
    fig, axs = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    y = np.arange(len(items))
    allhi = []
    for k, off, col in [("BTC", -0.16, "tab:orange"), ("ETH", 0.16, "tab:purple")]:
        a, lo, hi = [], [], []
        for pre, zr, _ in items:
            x = pick(P[k], pre, zr)
            a.append(x["a"])
            lo.append(x["a"] - x["a_lo"])
            hi.append(x["a_hi"] - x["a"])
            allhi.append(x["a_hi"])
            print(k, pre, round(x["a"], 3), round(x["a_lo"], 3), round(x["a_hi"], 3))
        ax.errorbar(a, y + off, xerr=[lo, hi], fmt="o", color=col, capsize=4, ms=7, label=k)
        for yi, (aa, hh) in enumerate(zip(a, hi)):
            ax.text(aa + hh + 0.012, yi + off, f"{aa:.2f}", va="center", fontsize=10.5, color=col)
    ax.axvline(0.5, color="r", ls="--", label=r"$1/2$ (q-variance coefficient)")
    ax.set_yticks(y)
    ax.set_yticklabels([it[2] for it in items])
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(allhi) + 0.09)
    ax.set_xlabel("Fitted quadratic coefficient (free fit),\nwith 95% block-bootstrap confidence interval")
    ax.set_title("(a) Free-fit coefficients, BTC vs ETH", fontsize=12.5)
    ax.legend(fontsize=10.5, loc="lower right")
    ax = axs[1]
    d = pd.read_csv(Q + "pooling_toy_dispersion.csv")
    ax.plot(d["sd_log_sigma2"], d["a"], marker="o", color="k", lw=1.8, ms=5, label=r"toy model, pooled fit, $z$ trimmed to its 1st-99th percentile")
    emp = {k: pd.read_csv((B if k == "BTC" else Q) + "pooling_log_var_dispersion.csv", index_col=0).iloc[:, 0] for k in ["BTC", "ETH"]}
    for k, col in [("BTC", "tab:orange"), ("ETH", "tab:purple")]:
        ax.axvline(emp[k]["seconds_day"], color=col, ls=":", lw=2, label=f"{k} 10-60 s: spread of mean variance between days = {emp[k]['seconds_day']:.2f}")
        print(k, emp[k].round(3).to_dict(), "toy day", round(pick(P[k], toy[0][0], "trim")["a"], 3))
    ax.axhline(0.5, color="r", ls="--", label=r"$1/2$ (q-variance coefficient)")
    ax.set_xlabel(r"Spread of $\sigma_0^2$ across regimes:" + "\n" + r"standard deviation of $\log \sigma_0^2$")
    ax.set_ylabel("Fitted quadratic coefficient of the pooled data\n(free fit)")
    ax.set_ylim(0.4, None)
    ax.set_title("(b) Toy model: regimes that each obey q-variance\nexactly, pooled together", fontsize=12.5)
    ax.legend(fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig("src/fig4.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
