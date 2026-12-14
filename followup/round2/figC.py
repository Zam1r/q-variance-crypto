
import numpy as np
import pandas as pd
import figlib as L
import qcommon as c
from analysis import load, R

LABEL = "Figure C."
ORDER = [("flat", "two prices, back at start (z = 0 floor of the line)", "#1f77b4"),
         ("up", "3+ prices, exactly back at start (upper line)", "#2ca02c"),
         ("curve", "two prices, one gap from start (exact parabolas)", "#d62728"),
         ("jump", "3+ prices, one jump holds 90%+ of the squared moves (near v = z^2)", "#ff7f0e")]


def shares(f):
    two = (f["n_distinct"] == 2).values
    net0 = (f["net_cents"] == 0).values
    jump = (~two) & (~net0) & (f["jump_share"].values >= 0.9)
    return dict(flat=(two & net0).mean(), up=(~two & net0).mean(), curve=(two & ~net0).mean(), jump=jump.mean())


rows = []
for d in c.DAY_LIST:
    s = shares(load(d))
    s.update(label=f"{d}\n{c.KIND[d]}", group="spot")
    rows.append(s)
A = pd.DataFrame(rows)
rows = []
for d in ["2023-10-12", "2023-11-21"]:
    for src, nm in [("spot", "spot last\ntrade"), ("um", "futures last\ntrade"), ("book", "futures\nbid-ask mid")]:
        s = shares(load(d, src))
        s.update(label=f"{d}\n{nm}", group=src)
        rows.append(s)
B = pd.DataFrame(rows)
A.to_csv(R / "results" / "share_by_day.csv", index=False)
B.to_csv(R / "results" / "share_spot_vs_futures.csv", index=False)
a = A.set_index("label")
caption = (
    "Share of windows of each kind (spot BTCUSDT, windows of 10 to 60 s, windows with v > 0, coloured as in Figure A). "
    "(a) The eight days. Windows with only two prices (blue plus red) are "
    + ", ".join(f"{(a.loc[k, 'flat'] + a.loc[k, 'curve']):.1%}" for k in a.index)
    + " of windows, in date order (2019-03-11 first, 2025-06-26 last). The three days from 2023 and 2025 stand out; the 2019 to 2022 days have at most 1.9% and I have not investigated why. "
    "(b) The two flagged days on the spot last trade, the USDT-M futures last trade and the futures bid-ask mid. On the mid only "
    + f"{B.iloc[2]['flat']:.1%} (2023-10-12) and {B.iloc[5]['flat']:.1%} (2023-11-21) of windows are two-price windows that return to their start, against {B.iloc[0]['flat']:.1%} and {B.iloc[3]['flat']:.1%} on the spot last trade."
)
W = 16.0
fig, cap_h = L.new_fig(W, 6.2, caption, LABEL)
for k, (data, ttl, pos) in enumerate([(A, "(a) spot last trade, 8 days", 0), (B, "(b) spot, futures last trade and futures mid, 2 flagged days", 1)]):
    ax = fig.add_subplot(1, 2, k + 1)
    bottom = np.zeros(len(data))
    for key, lab, col in ORDER:
        ax.bar(range(len(data)), data[key].values, bottom=bottom, color=col, label=lab)
        bottom += data[key].values
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data["label"], fontsize=8, rotation=0 if k == 1 else 0)
    ax.set_ylabel("share of windows")
    ax.set_title(ttl)
    if k == 0:
        ax.legend(loc="upper left", fontsize=8.5)
        ax.set_ylim(0, 0.75)
    else:
        ax.set_ylim(0, 0.75)
L.finish(fig, cap_h, "C_share_of_windows", LABEL, caption)
