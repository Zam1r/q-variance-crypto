import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

N_BOOT = 200
FILTERS = {
    "none": lambda d: d["var"] > 0,
    "block5m_empty<=10% (primary)": lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.10),
    "block5m_empty<=5%": lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.05),
    "block5m_empty<=20%": lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.20),
    "window_empty<=10%": lambda d: (d["var"] > 0) & (d["win_empty"] <= 0.10),
    "window_no_empty_seconds": lambda d: (d["var"] > 0) & (d["win_empty"] == 0),
    "block5m_zero_returns<=50%": lambda d: (d["var"] > 0) & (d["blk_zero"] <= 0.50),
    "window_zero_returns<=50%": lambda d: (d["var"] > 0) & (d["win_zero"] <= 0.50),
}
NAMED = [d for d in c.DAY_LIST if c.REGIME[d] == "2022-26"]
BOOK = [d for d in c.DAY_LIST if d.startswith("2023")]


def load_all():
    return {d: c.second_windows(d) for d in c.DAY_LIST}


def groups():
    g = {"pooled_all": c.DAY_LIST,
         "pooled_2017-21": [d for d in c.DAY_LIST if c.REGIME[d] == "2017-21"],
         "pooled_2022-26": [d for d in c.DAY_LIST if c.REGIME[d] == "2022-26"]}
    g.update({d: [d] for d in c.DAY_LIST})
    return g


def subset(W, days, flt):
    parts = []
    for d in days:
        w = W[d]
        parts.append(w[FILTERS[flt](w)])
    df = pd.concat(parts, ignore_index=True)
    df = c.demean(df, ["day", "T"])
    df["blk30"] = df["start"] // 1800
    return df


def panel(ax, df, title):
    b = c.qbins(df["z"].values, df["var"].values, "trim")
    fx = c.fit_fixed(b)
    lo, hi = b["rng"]
    sub = df[(df["z"] >= lo) & (df["z"] <= hi)]
    if len(sub) > 30000:
        sub = sub.sample(30000, random_state=1)
    ax.scatter(sub["z"], sub["var"], s=1.5, color="k", alpha=0.25, linewidths=0)
    ax.plot(b["z"], b["v"], color="blue", lw=2, label="binned mean (20 quantiles)")
    zz = np.linspace(lo, hi, 300)
    ax.plot(zz, c.qmodel(zz, fx["s0"], fx["z0"]), color="red", lw=2, label="q-variance")
    ax.text(0.5, 0.93, f"sig0 = {fx['s0']:.3f}, zoff = {fx['z0']:.3f}, R^2 = {fx['R2']:.3f}", color="red",
            transform=ax.transAxes, ha="center", fontsize=9)
    ax.set_ylim(0, max(np.percentile(sub["var"], 97), b["v"].max() * 1.25))
    ax.set_xlim(lo, hi)
    ax.set_xlabel("z")
    ax.set_ylabel("v")
    ax.set_title(title, fontsize=9)
    return fx


def main():
    W = load_all()
    rows = []
    G = groups()
    for flt in FILTERS:
        for name, days in G.items():
            df = subset(W, days, flt)
            base_n = sum(int((W[d]["var"] > 0).sum()) for d in days)
            s = c.summarise(df["z"].values, df["var"].values, "trim") if len(df) > 20 else None
            if s is None:
                rows.append(dict(filter=flt, group=name, n_points=len(df), kept_share=len(df) / base_n))
                continue
            s.update(c.block_boot(df, "trim", ["day", "blk30"], N_BOOT, 2026))
            s.update(filter=flt, group=name, kept_share=len(df) / base_n,
                     empty_share_kept=float(np.mean(df["win_empty"])))
            rows.append(s)
            print(flt, name, f"kept={len(df)/base_n:.2f} a={s['a']:.2f} [{s['a_ci'][0]:.2f},{s['a_ci'][1]:.2f}] R2={s['R2']:.3f} s0={s['s0']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    for k in ["a_ci", "s0_ci", "R2_ci"]:
        res[k + "_lo"] = res[k].map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
        res[k + "_hi"] = res[k].map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    res = res.drop(columns=["a_ci", "s0_ci", "R2_ci"])
    res.to_csv("results/low_trade.csv", index=False)
    bk = []
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    for i, d in enumerate(BOOK):
        variants = [("spot last trade, all windows", W[d][W[d]["var"] > 0]),
                    ("spot last trade, 5-min blocks <=10% empty", W[d][(W[d]["var"] > 0) & (W[d]["blk_empty"] <= 0.10)])]
        fb = c.second_windows(d, source="book")
        variants.append(("USDT-M futures best bid/ask mid", fb[fb["var"] > 0]))
        for j, (lab, w) in enumerate(variants):
            w = c.demean(w, ["T"]).assign(day=d)
            w["blk30"] = w["start"] // 1800
            fx = panel(axs[i, j], w, f"{d}: {lab}")
            s = c.summarise(w["z"].values, w["var"].values, "trim")
            s.update(c.block_boot(w, "trim", ["blk30"], N_BOOT, 2026))
            bk.append(dict(day=d, series=lab, a=s["a"], a_lo=s["a_ci"][0], a_hi=s["a_ci"][1], R2=s["R2"], s0=s["s0"],
                           share_zero_returns=float(w["win_zero"].mean())))
    plt.tight_layout()
    plt.savefig("figures/low_trade_book_mid.png", dpi=105)
    plt.savefig("figures/low_trade_book_mid.pdf")
    plt.close()
    pd.DataFrame(bk).to_csv("results/low_trade_book_mid.csv", index=False)
    cen = []
    for d in c.DAY_LIST:
        w = c.demean(W[d][W[d]["var"] > 0], ["T"])
        lo, hi = np.percentile(w["z"], [1, 99])
        w = w[(w["z"] >= lo) & (w["z"] <= hi)]
        q = np.quantile(w["z"], [0.45, 0.55])
        mid = w[(w["z"] >= q[0]) & (w["z"] <= q[1])]
        nz = np.round((1 - mid["win_zero"]) * mid["T"])
        cen.append(dict(day=d, centre_windows=len(mid), share_any_empty=float((mid["win_empty"] > 0).mean()),
                        mean_zero_return_share=float(mid["win_zero"].mean()), share_le2_price_changes=float((nz <= 2).mean()),
                        share_le2_price_changes_all=float((np.round((1 - w["win_zero"]) * w["T"]) <= 2).mean())))
    pd.DataFrame(cen).to_csv("results/low_trade_centre_bins.csv", index=False)
    emp = []
    for d in c.DAY_LIST:
        w = W[d]
        w = w[w["var"] > 0]
        emp.append(dict(day=d, kind=c.KIND[d], windows=len(w), share_windows_any_empty=float((w["win_empty"] > 0).mean()),
                        kept_primary=float((w["blk_empty"] <= 0.10).mean()), kept_window10=float((w["win_empty"] <= 0.10).mean())))
    pd.DataFrame(emp).to_csv("results/low_trade_retention.csv", index=False)
    fig, axs = plt.subplots(2, 4, figsize=(20, 9))
    for j, d in enumerate(NAMED):
        panel(axs[0, j], subset(W, [d], "none"), f"{d}, all windows")
        df = subset(W, [d], "block5m_empty<=10% (primary)")
        kept = len(df) / int((W[d]["var"] > 0).sum())
        panel(axs[1, j], df, f"{d}, 5-min blocks with <=10% empty seconds ({kept:.0%} kept)")
    plt.tight_layout()
    plt.savefig("figures/low_trade_before_after.png", dpi=110)
    plt.savefig("figures/low_trade_before_after.pdf")
    plt.close()
    fig, axs = plt.subplots(3, 4, figsize=(20, 13))
    for j, d in enumerate(NAMED):
        panel(axs[0, j], subset(W, [d], "none"), f"{d}, all windows")
        df = subset(W, [d], "block5m_empty<=10% (primary)")
        panel(axs[1, j], df, f"{d}, 5-min blocks <=10% empty seconds ({len(df) / int((W[d]['var'] > 0).sum()):.0%} kept)")
        df = subset(W, [d], "window_zero_returns<=50%")
        panel(axs[2, j], df, f"{d}, windows with <=50% zero 1 s returns ({len(df) / int((W[d]['var'] > 0).sum()):.0%} kept)")
    plt.tight_layout()
    plt.savefig("figures/low_trade_three_filters.png", dpi=100)
    plt.savefig("figures/low_trade_three_filters.pdf")
    plt.close()


if __name__ == "__main__":
    main()
