import sys
sys.path.insert(0, "/workspace/qvariance/eth")
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import common as c
import convergence as cv
import compare_period as cp

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11})
M = cv.M


def mean_curves(a):
    return np.nanmean(a, axis=1)


def band(ax, a, color, label):
    m = mean_curves(a)
    k = np.arange(1, a.shape[2] + 1)
    lo, hi = np.nanpercentile(m, [5, 95], axis=0)
    ax.fill_between(k, lo, hi, color=color, alpha=0.18, lw=0, label=label + ", 5th-95th percentile")
    ax.plot(k, np.nanmedian(m, axis=0), color=color, lw=2, ls="--", label=label + ", median")
    return lo, hi


def setup(ax, n, title):
    ax.set_xlim(1, n)
    ax.set_xticks(range(1, n + 1))
    ax.set_xlabel("Number of calendar years included")
    ax.set_ylabel(r"$R^2$ of binned means vs fixed q-variance curve")
    ax.set_title(title, fontsize=13)
    ax.axhline(0, color="k", lw=0.6, alpha=0.5)


def main():
    E = np.load("src/controls_eth.npz")
    B = np.load("src/controls_btc_same.npz")
    Rd = E["data"]
    Rs = E["data_scaled"]
    n = Rd.shape[1]
    k = np.arange(1, n + 1)
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.4))
    ax = axs.flat[0]
    for row in Rd:
        ax.plot(k, row, color="lightgrey", lw=1)
    ax.plot(k, np.nanmean(Rd, 0), color="tab:blue", lw=2.5)
    lo = min(0.0, np.nanpercentile(Rd, 2) - 0.05, np.nanmean(Rd, 0).min() - 0.05)
    ax.set_ylim(lo, 1.0)
    setup(ax, n, "(a) ETH daily data" + "\n" + r"(non-overlapping windows, $|z| \leq 0.6$)")
    ax.legend(handles=[Line2D([], [], color="lightgrey", lw=1.5, label=f"single run ({M} runs, each a random order of the years)"),
                       Line2D([], [], color="tab:blue", lw=2.5, label=f"average over the {M} runs")], fontsize=10.5, loc="lower right")
    ax = axs.flat[1]
    los = []
    his = []
    for a, col, lab in [(E["sh"], "tab:green", "50 shuffled-return series"), (E["ga"], "tab:red", "50 GARCH(1,1)-$t$ paths")]:
        l, h = band(ax, a, col, lab)
        los.append(np.nanmin(l))
        his.append(np.nanmax(h))
    ax.plot(k, np.nanmean(Rd, 0), color="tab:blue", lw=2.8, label="ETH daily data, average")
    lo = min(0.0, min(los) - 0.05, np.nanmean(Rd, 0).min() - 0.05)
    ax.set_ylim(lo, max(1.0, max(his) + 0.02))
    setup(ax, n, "(b) ETH controls: shuffled returns and GARCH(1,1)-$t$" + "\n" + r"(each control series analysed the same way, $|z| \leq 0.6$)")
    ax.legend(fontsize=10, loc="lower left")
    ax = axs.flat[2]
    ax.plot(k, np.nanmean(Rd, 0), color="tab:purple", lw=2.8, label="ETH daily data")
    ax.plot(k, np.nanmean(B["data"], 0), color="tab:orange", lw=2.8, label="BTC daily data, same dates")
    ms = mean_curves(B["sh"])
    mg = mean_curves(B["ga"])
    ax.plot(k, np.nanmedian(ms, 0), color="tab:orange", lw=1.6, ls="--", label="BTC shuffled, median of 50")
    ax.plot(k, np.nanmedian(mg, 0), color="tab:orange", lw=1.6, ls=":", label="BTC GARCH, median of 50")
    allv = np.concatenate([np.nanmean(Rd, 0), np.nanmean(B["data"], 0), np.nanmedian(ms, 0), np.nanmedian(mg, 0)])
    ax.set_ylim(min(0.0, allv.min() - 0.08), 1.0)
    setup(ax, n, "(c) ETH vs BTC over the same dates (Nov 2017 to Dec 2026)" + "\n" + r"($|z| \leq 0.6$, average over the runs)")
    ax.legend(fontsize=10, loc="center right", bbox_to_anchor=(0.99, 0.36))
    ax = axs.flat[3]
    for row in Rs:
        ax.plot(k, row, color="lightgrey", lw=1)
    ax.plot(k, np.nanmean(Rs, 0), color="tab:blue", lw=2.5, label=f"ETH daily data, average over the {M} runs")
    ax.set_ylim(-1.3, 1.0)
    setup(ax, n, "(d) ETH daily, each window scaled" + "\n" + r"by its trailing 60-day variance ($z$ trimmed 1-99%)")
    ax.legend(handles=[Line2D([], [], color="lightgrey", lw=1.5, label=f"single run ({M} runs)"),
                       Line2D([], [], color="tab:blue", lw=2.5, label=f"average over the {M} runs")], fontsize=10.5, loc="upper right")
    fig.tight_layout()
    fig.savefig("src/fig2.png", dpi=150)
    plt.close(fig)
    for lab, R in [("a", Rd), ("d", Rs)]:
        L = axs.flat[0 if lab == "a" else 3].get_ylim()
        print(lab, "ylim", np.round(L, 3), "grey below", int((R < L[0]).sum()), "mean", np.round(np.nanmean(R, 0), 3))
    L = axs.flat[1].get_ylim()
    print("b ylim", np.round(L, 3))
    for a, lab in [(E["sh"], "sh"), (E["ga"], "ga")]:
        m = mean_curves(a)
        l, h = np.nanpercentile(m, [5, 95], axis=0)
        print(lab, "band lo", np.round(l, 3), "band hi", np.round(h, 3), "median", np.round(np.nanmedian(m, 0), 3))


if __name__ == "__main__":
    main()
