
import numpy as np
import pandas as pd
import figlib as L
from analysis import R

LABEL = "Figure E."
fits = pd.read_csv(R / "results" / "filter_fits.csv")
GROUPS = [("2023-10-12", "2023-10-12 (quiet)"), ("2023-11-21", "2023-11-21 (volatile)"), ("pooled_all_8_days", "all 8 days pooled")]
FLT = [("none", "none"), ("drop_pure_alternation", "no pure two-price\nalternation"), ("ge3_distinct_prices", ">= 3 distinct\nprices"),
       ("range_gt_3_cents", "price range\n> 3 cents"), ("drop_net_zero_windows", "no windows ending\nat start price"), ("drop_jump_dominated", "no one-jump\nwindows"),
       ("lowtrade_5min_blocks_le10pct_empty", "low-trade filter\n(earlier)"), ("lowtrade_and_ge3_distinct", "low-trade and\n>= 3 prices")]


def get(g, flt, series="spot last trade"):
    r = fits[(fits["series"] == series) & (fits["group"] == g) & (fits["filter"] == flt)]
    return r.iloc[0] if len(r) else None


def sel(g, a):
    return f"{get(g, 'none')[a]:.2f}", f"{get(g, 'ge3_distinct_prices')[a]:.2f}"


p = {g: (get(g, "none"), get(g, "ge3_distinct_prices")) for g, _ in GROUPS}
caption = (
    "Effect of each filter on the fixed-curve fit (spot BTCUSDT, 10 to 60 s windows; 20 quantile bins, z trimmed at 1% and 99%; 95% intervals from a block bootstrap over 30 minute blocks within day, 200 resamples). "
    "Top: free quadratic coefficient (q-variance predicts 0.5, dashed). Bottom: R^2 against the fixed curve with coefficient 1/2. Diamonds in the left and middle columns are the futures bid-ask mid with no filter. "
    f"Requiring at least 3 distinct prices takes the slope from {p['2023-10-12'][0].a:.2f} to {p['2023-10-12'][1].a:.2f} on 2023-10-12, from {p['2023-11-21'][0].a:.2f} to {p['2023-11-21'][1].a:.2f} on 2023-11-21 and from {p['pooled_all_8_days'][0].a:.2f} to {p['pooled_all_8_days'][1].a:.2f} when all 8 days are pooled, "
    f"and R^2 from {p['2023-10-12'][0].R2:.3f} to {p['2023-10-12'][1].R2:.3f}, {p['2023-11-21'][0].R2:.3f} to {p['2023-11-21'][1].R2:.3f} and {p['pooled_all_8_days'][0].R2:.3f} to {p['pooled_all_8_days'][1].R2:.3f}. "
    "On the quiet day the filtered slope is below 0.5; because these filters also remove the quietest windows, I would not read that as a better estimate."
)
W = 18.0
fig, cap_h = L.new_fig(W, 9.4, caption, LABEL)
for k, (g, ttl) in enumerate(GROUPS):
    for rr, (key, ylab) in enumerate([("a", "free quadratic coefficient"), ("R2", "R^2 against fixed curve (coefficient 1/2)")]):
        ax = fig.add_subplot(2, 3, rr * 3 + k + 1)
        xs, ys, lo, hi = [], [], [], []
        for i, (flt, nm) in enumerate(FLT):
            r = get(g, flt)
            if r is None or pd.isna(r[key]):
                continue
            xs.append(i)
            ys.append(r[key])
            lo.append(r[key] - r[key + "_ci_lo"])
            hi.append(r[key + "_ci_hi"] - r[key])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color="blue", capsize=4, label="spot last trade")
        if g in ("2023-10-12", "2023-11-21"):
            r = get(g, "none", "futures bid-ask mid")
            ax.errorbar([0.18], [r[key]], yerr=[[r[key] - r[key + "_ci_lo"]], [r[key + "_ci_hi"] - r[key]]], fmt="D", color="#ff7f0e", capsize=4, label="futures mid")
        if key == "a":
            ax.axhline(0.5, color="red", ls="--", lw=1.2, label="q-variance: 0.5")
        ax.set_xticks(range(len(FLT)))
        ax.set_xticklabels([n.replace("\n", " ") for _, n in FLT], fontsize=8.5, rotation=35, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        if k == 0 and rr == 0:
            ax.legend(loc="upper right", fontsize=9)
L.finish(fig, cap_h, "E_slope_R2_by_filter", LABEL, caption)
