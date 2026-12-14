
import numpy as np
import pandas as pd
import figlib as L
import qcommon as c
from analysis import load, R

DAYS = ["2023-10-12", "2023-11-21"]
LABEL = "Figure B."
ch = pd.read_csv(R / "results" / "line_characterisation.csv").set_index("day")
ag = pd.read_csv(R / "results" / "bounce_aggressor.csv").set_index("day")
fs = pd.read_csv(R / "results" / "futures_spread.csv").set_index("day")
cap_parts = []
for d in DAYS:
    r = ch.loc[d]
    a = ag.loc[d]
    cap_parts.append(
        f"{d}: {r.line_share:.1%} of windows end exactly at their start price, {r.line_two_price_share / r.line_share:.0%} of these with only two prices (median v {r.line_two_price_v_median:.1e}); "
        f"{r.two_price_share:.0%} of all windows have only two prices and {r.two_price_range_1tick_share:.1%} of those are one cent apart. "
        f"In two-price windows {a.lo_sell / a.lo_n:.3%} of trades at the lower price are sell-initiated and {a.hi_buy / a.hi_n:.3%} at the higher price are buy-initiated. "
        f"The 3+ price windows ending at the start number {int(r.line_ge3_count)}, with {int(r.excess_count_net0)} at net change 0 against {r.excess_count_net_pm2to5_mean:.1f} per cent level at 2 to 5 cents away."
    )
caption = (
    "What the windows at z = 0 are (spot BTCUSDT, 10 to 60 s windows, rows are 2023-10-12 and 2023-11-21). "
    "(a) Number of distinct 1 s last-trade prices in a window, for windows that end exactly at their start price (bars) and for all windows (line). "
    "(b) Share of windows that have only two prices, by UTC hour (bars), against average trades per window (line, right axis). "
    "(c) Net price change in cents for windows with 3 or more prices and above-median v; the spike at 0 is the upper part of the vertical line. "
    "(d) Share of trade-to-trade price changes that reverse the previous change, from the individual trades. "
    + " ".join(cap_parts)
)
W = 18.0
fig, cap_h = L.new_fig(W, 8.6, caption, LABEL)
gs = fig.add_gridspec(2, 4)
for i, d in enumerate(DAYS):
    f = load(d)
    net0 = f["net_cents"] == 0
    ax = fig.add_subplot(gs[i, 0])
    bins = np.arange(2, 12)
    nd = np.clip(f["n_distinct"].values, 2, 11)
    h0 = np.array([(nd[net0.values] == b).sum() for b in bins]) / max(net0.sum(), 1)
    ha = np.array([(nd == b).sum() for b in bins]) / len(f)
    ax.bar(bins - 0.2, h0, width=0.4, color="#1f77b4", label="windows ending at start price")
    ax.plot(bins, ha, color="black", marker="o", label="all windows")
    ax.set_yscale("log")
    ax.set_xticks(bins)
    ax.set_xticklabels([str(b) for b in bins[:-1]] + ["11+"])
    ax.set_xlabel("distinct prices in the window")
    ax.set_ylabel("share of windows")
    ax.set_title(f"(a) {d}")
    if i == 0:
        ax.legend(loc="upper right", fontsize=9)
    ax = fig.add_subplot(gs[i, 1])
    two = (f["n_distinct"] == 2)
    g = f.groupby("hour").agg(two=("n_distinct", lambda s: (s == 2).mean()), tr=("trades", "mean"))
    ax.bar(g.index, g["two"], color="#d62728", alpha=0.8, label="share of windows with two prices")
    ax.set_xlabel("UTC hour of the window start")
    ax.set_ylabel("share with only two prices")
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2 = ax.twinx()
    ax2.plot(g.index, g["tr"], color="black", marker="o", ms=3, label="mean trades per window")
    ax2.set_yscale("log")
    ax2.set_ylabel("mean trades per window")
    ax.set_title(f"(b) {d}")
    if i == 0:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=9)
    ax = fig.add_subplot(gs[i, 2])
    g3 = f[f["n_distinct"] >= 3]
    hi = g3[g3["var"] >= f["var"].median()]
    xs = np.arange(-10, 11)
    cnt = np.array([(hi["net_cents"] == x).sum() for x in xs])
    ax.bar(xs, cnt, color=["#2ca02c" if x == 0 else "#9a9a9a" for x in xs])
    ax.set_xlabel("net price change over the window (cents)")
    ax.set_ylabel("number of windows")
    ax.set_title(f"(c) {d}: 3+ prices, v above median")
    ax.text(0.97, 0.9, f"net 0: {int(cnt[10])}\nmean at 2 to 5 cents: {ch.loc[d].excess_count_net_pm2to5_mean:.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax = fig.add_subplot(gs[i, 3])
    a = ag.loc[d]
    rv_all = f["tr_revs"].sum() / f["tr_pairs"].sum()
    rv_two = f.loc[two, "tr_revs"].sum() / f.loc[two, "tr_pairs"].sum()
    l3 = net0 & ~two
    rv_l3 = f.loc[l3, "tr_revs"].sum() / f.loc[l3, "tr_pairs"].sum()
    names = ["all windows", "two-price\nwindows", "3+ price windows\nending at start"]
    vals = [rv_all, rv_two, rv_l3]
    ax.bar(range(3), vals, color=["#9a9a9a", "#d62728", "#2ca02c"])
    for j, vv in enumerate(vals):
        ax.text(j, vv + 0.02, f"{vv:.0%}", ha="center", fontsize=10)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("share of price changes that reverse")
    ax.set_title(f"(d) {d}")
L.finish(fig, cap_h, "B_line_characterisation", LABEL, caption)
