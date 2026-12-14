
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import figlib as L
import qcommon as c
import analysis as an
from analysis import load, R

LABEL = "Figure D."
DAYS = ["2023-10-12", "2023-11-21"]
COLS = [("spot", "none", "spot last trade, all windows"),
        ("spot", "drop_pure_alternation", "spot, pure two-price alternation removed"),
        ("spot", "ge3_distinct_prices", "spot, at least 3 distinct prices"),
        ("book", "none", "USDT-M futures bid-ask mid")]
fits = pd.read_csv(R / "results" / "filter_fits.csv")


def row(day, src, flt):
    series = {"spot": "spot last trade", "book": "futures bid-ask mid"}[src]
    r = fits[(fits["series"] == series) & (fits["group"] == day) & (fits["filter"] == flt)].iloc[0]
    return r


def prep(day, src, flt):
    f = load(day, src)
    f = f[an.FILTERS[flt](f)]
    f = c.demean(f, ["T"])
    return f


txt = []
for d in DAYS:
    for src, flt, nm in COLS:
        r = row(d, src, flt)
        txt.append((d, nm, r))
sp = lambda d, flt: row(d, "spot", flt)
caption = (
    "The dip near z = 0 before and after removing the windows behind the vertical line, for 2023-10-12 (top) and 2023-11-21 (bottom). Grey: windows; blue: mean of v in 20 quantile bins of z; orange: 60 bins; red: fixed q-variance curve v = sigma0^2 + (z - z0)^2/2 fitted to the 20 bins. "
    "Columns: all spot windows; windows with only two prices that alternate removed (single jumps kept); windows with at least 3 distinct prices; futures bid-ask mid. "
    f"On 2023-10-12 the free slope goes from {sp(DAYS[0], 'none').a:.2f} to {sp(DAYS[0], 'ge3_distinct_prices').a:.2f} and R^2 against the fixed curve from {sp(DAYS[0], 'none').R2:.3f} to {sp(DAYS[0], 'ge3_distinct_prices').R2:.3f} when 3 or more prices are required ({sp(DAYS[0], 'ge3_distinct_prices').kept_share:.0%} of windows kept); "
    f"on 2023-11-21 the slope goes from {sp(DAYS[1], 'none').a:.2f} to {sp(DAYS[1], 'ge3_distinct_prices').a:.2f} and R^2 from {sp(DAYS[1], 'none').R2:.3f} to {sp(DAYS[1], 'ge3_distinct_prices').R2:.3f} ({sp(DAYS[1], 'ge3_distinct_prices').kept_share:.0%} kept). "
    f"Requiring 3 prices also removes the quietest windows, so it selects on v itself: on 2023-10-12 the centre bin goes from {sp(DAYS[0], 'none').centre_bin_v:.4f} (curve {sp(DAYS[0], 'none').centre_bin_pred:.4f}) to {sp(DAYS[0], 'ge3_distinct_prices').centre_bin_v:.4f} (curve {sp(DAYS[0], 'ge3_distinct_prices').centre_bin_pred:.4f}), i.e. from below the curve to above it. Read it together with the mid price column. "
    f"On 2023-11-21 the dip stays in every column (centre bin {sp(DAYS[1], 'none').centre_bin_rel_dev:+.0%} relative to the curve with all windows, {sp(DAYS[1], 'ge3_distinct_prices').centre_bin_rel_dev:+.0%} with 3+ prices, {row(DAYS[1], 'book', 'none').centre_bin_rel_dev:+.0%} on the mid), so two-price windows do not explain it on that day."
)
W = 19.0
fig, cap_h = L.new_fig(W, 9.2, caption, LABEL)
for i, d in enumerate(DAYS):
    ymax = 0
    axs = []
    for j, (src, flt, nm) in enumerate(COLS):
        ax = fig.add_subplot(2, 4, i * 4 + j + 1)
        f = prep(d, src, flt)
        z, v = f["z"].values, f["var"].values
        b = c.qbins(z, v, "trim", 20)
        b60 = c.qbins(z, v, "trim", 60)
        fx = c.fit_fixed(b)
        fr = c.fit_free(b)
        lo, hi = b["rng"]
        m = (z >= lo) & (z <= hi)
        zz, vv = z[m], v[m]
        if len(zz) > 30000:
            ix = np.random.default_rng(1).choice(len(zz), 30000, replace=False)
            zz, vv = zz[ix], vv[ix]
        ax.scatter(zz, vv, s=1.5, c="k", alpha=0.2, linewidths=0, rasterized=True)
        ax.plot(b60["z"], b60["v"], color="#ff7f0e", lw=1.2)
        ax.plot(b["z"], b["v"], color="blue", lw=2)
        g = np.linspace(lo, hi, 300)
        ax.plot(g, c.qmodel(g, fx["s0"], fx["z0"]), color="red", lw=2)
        ax.set_xlim(lo, hi)
        ax.set_xlabel("z = x/sqrt(T) (demeaned)")
        ax.set_ylabel("v = realised variance (annualised)")
        ax.set_title(f"{d}: {nm}", fontsize=10)
        ax.text(0.5, 0.93, f"sigma0 = {fx['s0']:.3f}  R^2 = {fx['R2']:.3f}  slope = {fr['a']:.2f}", color="red", transform=ax.transAxes, ha="center", fontsize=9.5)
        ymax = max(ymax, max(np.percentile(vv, 97), b["v"].max() * 1.25))
        axs.append(ax)
    for ax in axs:
        ax.set_ylim(0, ymax)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=3, label="windows"), Line2D([], [], color="blue", lw=2, label="binned mean, 20 quantile bins"),
                    Line2D([], [], color="#ff7f0e", lw=1.2, label="binned mean, 60 quantile bins"), Line2D([], [], color="red", lw=2, label="q-variance curve (fit to the 20 bins)")], loc="upper center", ncol=4, frameon=False, fontsize=11)
L.finish(fig, cap_h, "D_before_after_filters", LABEL, caption, top=0.95)
