import sys
sys.path.insert(0, "/workspace/qvariance/eth")
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common as c
import low_trade as lt

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11})


def panel(ax, df, title):
    b = c.qbins(df["z"].values, df["var"].values, "trim")
    fx = c.fit_fixed(b)
    lo, hi = b["rng"]
    sub = df[(df["z"] >= lo) & (df["z"] <= hi)]
    if len(sub) > 30000:
        sub = sub.sample(30000, random_state=1)
    ax.scatter(sub["z"], sub["var"], s=1.5, color="k", alpha=0.25, linewidths=0)
    ax.plot(b["z"], b["v"], color="blue", lw=2)
    zz = np.linspace(lo, hi, 300)
    ax.plot(zz, c.qmodel(zz, fx["s0"], fx["z0"]), color="red", lw=2)
    ax.text(0.5, 0.94, rf"$\sigma_0$ = {fx['s0']:.3f},  $z_0$ = {fx['z0']:.3f},  $R^2$ = {fx['R2']:.3f}", color="red",
            transform=ax.transAxes, ha="center", fontsize=12)
    ax.set_ylim(0, max(np.percentile(sub["var"], 97), b["v"].max() * 1.25))
    ax.set_xlim(lo, hi)
    ax.set_xlabel(r"$z = x/\sqrt{T}$  (demeaned per window length)")
    ax.set_title(title, fontsize=12.5)
    return fx


def main():
    W = lt.load_all()
    rows = []
    fig, axs = plt.subplots(2, 3, figsize=(17, 10.2))
    for i, d in enumerate(["2023-10-28", "2023-08-22"]):
        tot = int((W[d]["var"] > 0).sum())
        fw = W[d][(W[d]["var"] > 0) & (W[d]["blk_empty"] <= 0.10)]
        variants = [("spot last trade, all windows", W[d][W[d]["var"] > 0], ""),
                    ("spot last trade, 5-min blocks <=10% empty", fw, f" ({len(fw) / tot:.1%} kept)")]
        fb = c.second_windows(d, source="book")
        variants.append(("USDT-M futures best bid/ask mid", fb[fb["var"] > 0], ""))
        for j, (lab, w, extra) in enumerate(variants):
            w = c.demean(w, ["T"]).assign(day=d)
            w["blk30"] = w["start"] // 1800
            fx = panel(axs[i, j], w, f"{d}: {lab}{extra}")
            rows.append(dict(day=d, series=lab, n=len(w), share=len(w) / tot, R2=fx["R2"], s0=fx["s0"], z0=fx["z0"]))
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$v$ = realised variance of the window" + "\n(annualised)")
    handles = [Line2D([], [], marker="o", ls="", color="k", alpha=0.5, ms=6, label="individual windows (up to 30,000 shown)"),
               Line2D([], [], color="blue", lw=2.5, label="binned mean (20 quantile bins of $z$)"),
               Line2D([], [], color="red", lw=2.5, label=r"q-variance fit: $v = \sigma_0^2 + (z - z_0)^2/2$ (coefficient fixed at $1/2$)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=12.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig("src/fig1.png", dpi=150)
    plt.close(fig)
    r = pd.DataFrame(rows)
    r.to_csv("src/fig1_check.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
