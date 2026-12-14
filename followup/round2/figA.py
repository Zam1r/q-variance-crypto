
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import figlib as L
import qcommon as c
from analysis import load

DAYS = ["2023-10-12", "2023-11-21"]
LABEL = "Figure A."
COL = dict(other="#9a9a9a", up="#2ca02c", flat="#1f77b4", curve="#d62728")


def cats(f):
    two = (f["n_distinct"] == 2).values
    net0 = (f["net_cents"] == 0).values
    return dict(other=~two & ~net0, up=~two & net0, flat=two & net0, curve=two & ~net0)


def stats(f):
    k = cats(f)
    return {n: int(m.sum()) for n, m in k.items()}


S = {d: stats(load(d)) for d in DAYS}
caption = (
    "Windows of 10 to 60 s of the BTCUSDT spot last-trade price (1 s grid), v against z = x/sqrt(T) before the per-T mean is subtracted (the subtracted mean is about 0.002 on 2023-10-12 and 0.02 on 2023-11-21). "
    "If a window's price takes only two values, its n non-zero returns are all +d or -d, they alternate in sign, and the net move is k = 0 (n even) or k = 1 (n odd); then v = Y n d^2/(T-1) at z = 0 for k = 0, "
    "and v = (nT-1)/(T-1) z^2 for k = 1, with Y = 31,536,000 s per year. For n = 1 this is v = z^2 (solid); n = 3 (dashed) and n = 5 (dotted) are drawn for T = 10 and T = 60. "
    "Blue: two prices, back at the start (the vertical line, here with v close to 0). Red: two prices, ending one gap away (all lie exactly on the curves). "
    "Green: three or more prices that end exactly at the start price (the thin upper part of the line). Grey: all other windows; the grey points hugging the solid curve are windows with one dominant jump plus a few small moves. "
    + " ".join(
        f"{d}: {S[d]['flat']} blue, {S[d]['curve']} red, {S[d]['up']} green of {sum(S[d].values())} windows." for d in DAYS
    )
    + " Right: zoom on |z| < 0.03 with v on a log axis."
)
W = 16.0
fig, cap_h = L.new_fig(W, 10.0, caption, LABEL)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0])
for i, d in enumerate(DAYS):
    f = load(d)
    k = cats(f)
    z, v = f["z_raw"].values, f["var"].values
    lo, hi = np.percentile(z, [1, 99])
    lim = max(abs(lo), abs(hi))
    ymax = np.percentile(v, 97)
    ax = fig.add_subplot(gs[i, 0])
    ax.scatter(z[k["other"]], v[k["other"]], s=2, c=COL["other"], alpha=0.35, linewidths=0, rasterized=True)
    ax.scatter(z[k["up"]], v[k["up"]], s=14, c=COL["up"], linewidths=0)
    ax.scatter(z[k["curve"]], v[k["curve"]], s=9, c=COL["curve"], linewidths=0)
    ax.scatter(z[k["flat"]], v[k["flat"]], s=9, c=COL["flat"], linewidths=0)
    zz = np.linspace(-lim, lim, 400)
    for n, ls in [(1, "-"), (3, "--"), (5, ":")]:
        for T in ([10] if n == 1 else [10, 60]):
            ax.plot(zz, (n * T - 1) / (T - 1) * zz**2, color="black", lw=1.1, ls=ls)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("z = x/sqrt(T)  (net log return of the window, scaled)")
    ax.set_ylabel("v = realised variance of the window (annualised)")
    ax.set_title(f"{d}: all windows")
    if i == 0:
        h = [Line2D([], [], marker="o", ls="", color=COL["flat"], label="two prices, back at start (n even)"),
             Line2D([], [], marker="o", ls="", color=COL["curve"], label="two prices, one gap from start (n odd)"),
             Line2D([], [], marker="o", ls="", color=COL["up"], label="3+ prices, exactly back at start"),
             Line2D([], [], marker="o", ls="", color=COL["other"], label="other windows"),
             Line2D([], [], color="black", ls="-", label="predicted n = 1:  v = z^2"),
             Line2D([], [], color="black", ls="--", label="predicted n = 3:  v = (3T-1)/(T-1) z^2"),
             Line2D([], [], color="black", ls=":", label="predicted n = 5:  v = (5T-1)/(T-1) z^2")]
        ax.legend(handles=h, loc="upper center", fontsize=9, framealpha=0.95)
    ax2 = fig.add_subplot(gs[i, 1])
    zoom = np.abs(z) < 0.03
    for nm in ["other", "up", "curve", "flat"]:
        m = k[nm] & zoom
        ax2.scatter(z[m], v[m], s=(3 if nm == "other" else 14), c=COL[nm], alpha=(0.3 if nm == "other" else 0.9), linewidths=0, rasterized=True)
    zz = np.linspace(-0.03, 0.03, 600)
    ax2.plot(zz, zz**2, color="black", lw=1.1)
    for n, ls in [(3, "--"), (5, ":")]:
        for T in [10, 60]:
            ax2.plot(zz, (n * T - 1) / (T - 1) * zz**2, color="black", lw=1.1, ls=ls)
    ax2.set_yscale("log")
    pos = v[zoom]
    ax2.set_ylim(max(pos.min() * 0.5, 1e-12), v[zoom].max() * 2)
    ax2.set_xlim(-0.03, 0.03)
    ax2.set_xlabel("z = x/sqrt(T)")
    ax2.set_ylabel("v (log scale)")
    ax2.set_title(f"{d}: zoom near z = 0")
L.finish(fig, cap_h, "A_vertical_line_and_parabolas", LABEL, caption)
