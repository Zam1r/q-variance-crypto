import sys
sys.path.insert(0, "/workspace/qvariance/eth")
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common as c

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11})
FILTER = lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.10)


def pooled():
    parts = []
    for d in c.DAY_LIST:
        w = c.second_windows(d)
        w = w[FILTER(w)]
        parts.append(c.demean(w, ["T"]).assign(day=d))
    sec = pd.concat(parts, ignore_index=True)
    sec = sec.dropna(subset=["trail_var"])
    sec = sec[sec["trail_var"] > 0].reset_index(drop=True)
    sec["dayvar"] = sec.groupby("day")["var"].transform("mean")
    sec["zd"] = sec["z"] / np.sqrt(sec["dayvar"])
    sec["vd"] = sec["var"] / sec["dayvar"]
    return sec


def scatter_panel(ax, sec, zcol, vcol, title):
    b = c.qbins(sec[zcol].values, sec[vcol].values, "trim")
    fx = c.fit_fixed(b)
    ff = c.fit_free(b)
    lo, hi = b["rng"]
    sub = sec[(sec[zcol] >= lo) & (sec[zcol] <= hi)]
    if len(sub) > 30000:
        sub = sub.sample(30000, random_state=1)
    ax.scatter(sub[zcol], sub[vcol], s=1.5, color="k", alpha=0.2, linewidths=0)
    ax.plot(b["z"], b["v"], color="blue", lw=2)
    zz = np.linspace(lo, hi, 300)
    ax.plot(zz, c.qmodel(zz, fx["s0"], fx["z0"]), color="red", lw=2)
    ax.text(0.5, 0.94, rf"$\sigma_0$ = {fx['s0']:.3f},  $z_0$ = {fx['z0']:.3f}" + "\n" + rf"$R^2$ = {fx['R2']:.3f},  free $a$ = {ff['a']:.2f}",
            color="red", transform=ax.transAxes, ha="center", va="top", fontsize=11.5)
    top = max(np.percentile(sub[vcol], 97), b["v"].max() * 1.25)
    ax.set_ylim(0, top * 1.08)
    ax.set_xlim(lo, hi)
    ax.set_title(title, fontsize=12.5, pad=8)
    return dict(R2=fx["R2"], a=ff["a"], s0=fx["s0"], n=len(sec), top=top, bmax=float(b["v"].max()), p97=float(np.percentile(sub[vcol], 97)))


def conv_panel(ax, R, title):
    k = np.arange(1, R.shape[1] + 1)
    for row in R:
        ax.plot(k, row, color="lightgrey", lw=1)
    ax.plot(k, np.nanmean(R, 0), color="tab:blue", lw=2.5)
    ax.set_xlim(1, R.shape[1])
    ax.set_xticks(k)
    ax.set_ylim(min(0.0, np.nanpercentile(R, 2) - 0.05), 1.0)
    ax.set_xlabel("Number of days included")
    ax.set_ylabel(r"$R^2$ of binned means vs fixed q-variance curve")
    ax.set_title(title, fontsize=12.5)
    m = np.nanmean(R, 0)
    ax.text(0.97, 0.06, f"average: {m[0]:.2f} with 1 day, {m[-1]:.2f} with all 8", transform=ax.transAxes, ha="right", fontsize=11)
    return int((R < ax.get_ylim()[0]).sum())


def main():
    sec = pooled()
    S = np.load("src/seconds_curves.npz")
    fig = plt.figure(figsize=(17, 10.6))
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=2.6)
    a1 = fig.add_subplot(gs[0, 0:3])
    a2 = fig.add_subplot(gs[0, 3:6])
    a3 = fig.add_subplot(gs[1, 0:2])
    a4 = fig.add_subplot(gs[1, 2:4])
    a5 = fig.add_subplot(gs[1, 4:6])
    c1 = conv_panel(a1, S["raw"], "(a) ETH 10-60 s, filtered: days added, unscaled pooling")
    c2 = conv_panel(a2, S["scaled"], "(b) Same, each window scaled by its trailing 30-min variance")
    a1.legend(handles=[Line2D([], [], color="lightgrey", lw=1.5, label="single run (20 runs, each a random order of the days)"),
                       Line2D([], [], color="tab:blue", lw=2.5, label="average over the 20 runs")], fontsize=10.5, loc="center right")
    print("clipped grey", c1, c2)
    info = {}
    info["raw"] = scatter_panel(a3, sec, "z", "var", "(c) ETH 10-60 s, 8 days pooled, unscaled")
    a3.set_xlabel(r"$z = x/\sqrt{T}$  (demeaned per window length)")
    a3.set_ylabel(r"$v$ = realised variance of the window" + "\n(annualised)")
    info["day"] = scatter_panel(a4, sec, "zd", "vd", "(d) Same, scaled by each day's own mean variance")
    a4.set_xlabel(r"$z$ scaled by the day's mean variance, $z/\sqrt{\bar v_{day}}$")
    a4.set_ylabel(r"$v$ scaled by the day's mean variance, $v/\bar v_{day}$")
    res = pd.read_csv("/workspace/qvariance/eth/results/pooling.csv")
    days = c.DAY_LIST
    rows = []
    for d in days:
        g = res[res["analysis"] == f"seconds {d} raw"].iloc[0]
        rows.append(g)
    y = np.arange(len(days))
    a5.errorbar([g["a"] for g in rows], y, xerr=[[g["a"] - g["a_lo"] for g in rows], [g["a_hi"] - g["a"] for g in rows]], fmt="o", color="k", capsize=4, ms=6, label="single day")
    pr = res[res["analysis"] == "seconds raw pooled, 8 days, filtered"].iloc[0]
    pd_ = res[res["analysis"] == "seconds scaled by own-day mean variance (look-ahead), filtered"].iloc[0]
    a5.errorbar([pr["a"]], [len(days) + 0.4], xerr=[[pr["a"] - pr["a_lo"]], [pr["a_hi"] - pr["a"]]], fmt="s", color="tab:blue", capsize=4, ms=7, label="8 days pooled, unscaled")
    a5.errorbar([pd_["a"]], [len(days) + 1.2], xerr=[[pd_["a"] - pd_["a_lo"]], [pd_["a_hi"] - pd_["a"]]], fmt="D", color="tab:green", capsize=4, ms=7, label="8 days pooled, day-scaled")
    a5.axvline(0.5, color="r", ls="--", label=r"$1/2$ (q-variance coefficient)")
    a5.set_yticks(list(y) + [len(days) + 0.4, len(days) + 1.2])
    a5.set_yticklabels(days + ["pooled, unscaled", "pooled, day-scaled"], fontsize=10.5)
    a5.invert_yaxis()
    a5.set_xlabel("Fitted quadratic coefficient (free fit),\n95% block-bootstrap confidence interval")
    a5.set_title("(e) Free-fit coefficient by day and pooled", fontsize=12.5)
    a5.set_xlim(0.0, 1.12)
    a5.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    for k, v in info.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})
    print(pd.DataFrame(rows)[["analysis", "n", "a", "a_lo", "a_hi"]].round(3).to_string())
    print("xlim e", a5.get_xlim())
    fig.savefig("src/fig3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
