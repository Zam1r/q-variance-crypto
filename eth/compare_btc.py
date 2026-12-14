import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "btc_ref/followup/results/"
Q = "results/"


def load(d):
    return {k: pd.read_csv(d + k + ".csv") for k in ["convergence", "pooling", "low_trade", "low_trade_book_mid", "low_trade_retention", "convergence_garch_paths"]}


def conv(t, lab, col):
    r = t["convergence"]
    return float(r.loc[r["series"] == lab, col].iloc[0])


def pool(t, prefix, zr):
    r = t["pooling"]
    m = r["analysis"].str.startswith(prefix) & (r["zr"].astype(str) == zr)
    x = r[m].iloc[0]
    return x


def lt(t, flt, grp):
    r = t["low_trade"]
    return r[(r["filter"] == flt) & (r["group"] == grp)].iloc[0]


def fmt_ci(x):
    if pd.isna(x.get("a_lo", np.nan)):
        return f"{x['a']:.2f}"
    return f"{x['a']:.2f} [{x['a_lo']:.2f}, {x['a_hi']:.2f}]"


def main():
    T = {"BTC": load(B), "ETH": load(Q)}
    rows = []
    for lab, col, name in [("daily, |z|<=0.6", "R2_first", "daily convergence R2, 1 year (|z|<=0.6)"),
                           ("daily, |z|<=0.6", "R2_all", "daily convergence R2, all years (|z|<=0.6)"),
                           ("daily, |z|<=1.0", "R2_all", "daily convergence R2, all years (|z|<=1.0)"),
                           ("daily, trailing-60d scaled, trimmed", "R2_all", "daily convergence R2, all years, trailing-60d scaled"),
                           ("daily, shuffled returns, |z|<=0.6", "R2_all", "shuffled control R2, all years"),
                           ("daily, GARCH(1,1)-t simulated path 0, |z|<=0.6", "R2_all", "GARCH path 0 R2, all years"),
                           ("seconds, filtered, raw pooling by day", "R2_all", "seconds convergence R2, all days, raw"),
                           ("seconds, filtered, trailing-30min scaled, by day", "R2_all", "seconds convergence R2, all days, trailing-scaled"),
                           ("seconds, filtered, trailing-30min scaled, by hour", "R2_all", "seconds convergence R2, all hours, trailing-scaled")]:
        rows.append(dict(quantity=name, BTC=f"{conv(T['BTC'], lab, col):.3f}", ETH=f"{conv(T['ETH'], lab, col):.3f}"))
    rows.append(dict(quantity="units in convergence test (years / days / hours)",
                     BTC=", ".join(str(int(x)) for x in T["BTC"]["convergence"]["units"].iloc[[0, 5, 7]]),
                     ETH=", ".join(str(int(x)) for x in T["ETH"]["convergence"]["units"].iloc[[0, 5, 7]])))
    for k in ["BTC", "ETH"]:
        g = T[k]["convergence_garch_paths"]
        d = conv(T[k], "daily, |z|<=0.6", "R2_all")
        T[k]["g"] = (float(g["R2_all"].median()), float((g["R2_all"] >= d).mean()), float(g["a_free"].median()))
    rows.append(dict(quantity="GARCH(1,1)-t, 50 paths: median R2 all years", BTC=f"{T['BTC']['g'][0]:.3f}", ETH=f"{T['ETH']['g'][0]:.3f}"))
    rows.append(dict(quantity="GARCH paths with R2 >= data", BTC=f"{T['BTC']['g'][1]:.0%}", ETH=f"{T['ETH']['g'][1]:.0%}"))
    rows.append(dict(quantity="GARCH paths: median free slope", BTC=f"{T['BTC']['g'][2]:.2f}", ETH=f"{T['ETH']['g'][2]:.2f}"))
    for pre, zr, name in [("daily raw pooled", "0.6", "daily free slope, pooled, |z|<=0.6"),
                          ("daily scaled by trailing 60d variance, |zs|", None, "daily free slope, trailing-60d scaled (same share)"),
                          ("toy: exact q-variance, sigma0^2 = trailing 60d var / 2 per window, pooled", "0.6", "toy prediction for daily pooling"),
                          ("seconds raw pooled, 8 days, filtered", "trim", "10-60 s free slope, raw pooled"),
                          ("seconds scaled by trailing 30-min variance, filtered", "trim", "10-60 s free slope, trailing-30min scaled"),
                          ("seconds scaled by own-day mean variance (look-ahead), filtered", "trim", "10-60 s free slope, own-day scaled"),
                          ("toy seconds: sigma0^2 = day mean var / 2 per day, pooled", "trim", "toy prediction for pooling days (seconds)")]:
        vals = {}
        for k in ["BTC", "ETH"]:
            r = T[k]["pooling"]
            m = r["analysis"].str.startswith(pre)
            if zr is not None:
                m &= r["zr"].astype(str) == zr
            vals[k] = fmt_ci(r[m].iloc[0])
        rows.append(dict(quantity=name, **vals))
    for flt, grp, name in [("none", "pooled_all", "10-60 s free slope, all 8 days, no filter"),
                           ("block5m_empty<=10% (primary)", "pooled_all", "10-60 s free slope, all 8 days, low-trade filter"),
                           ("none", "pooled_2022-26", "10-60 s free slope, 2022-26 days, no filter"),
                           ("block5m_empty<=10% (primary)", "pooled_2022-26", "10-60 s free slope, 2022-26 days, low-trade filter")]:
        vals = {}
        for k in ["BTC", "ETH"]:
            x = lt(T[k], flt, grp)
            vals[k] = f"{x['a']:.2f} [{x['a_ci_lo']:.2f}, {x['a_ci_hi']:.2f}], kept {x['kept_share']:.0%}"
        rows.append(dict(quantity=name, **vals))
    for k in ["BTC", "ETH"]:
        r = T[k]["low_trade_retention"]
        T[k]["ret"] = f"{r['kept_primary'].min():.1%} to {r['kept_primary'].max():.0%}"
    rows.append(dict(quantity="share of windows kept by low-trade filter, per day", BTC=T["BTC"]["ret"], ETH=T["ETH"]["ret"]))
    for k in ["BTC", "ETH"]:
        r = T[k]["low_trade_book_mid"]
        T[k]["bm"] = "; ".join(f"{d}: last {g.iloc[0]['a']:.2f}, mid {g.iloc[2]['a']:.2f} (R2 {g.iloc[0]['R2']:.2f} to {g.iloc[2]['R2']:.2f})" for d, g in r.groupby("day", sort=False))
    rows.append(dict(quantity="trade vs mid check, free slope and fixed-curve R2", BTC=T["BTC"]["bm"], ETH=T["ETH"]["bm"]))
    out = pd.DataFrame(rows)
    out.to_csv("results/eth_vs_btc.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 120)
    print(out.to_string())
    items = [("daily raw pooled", "0.6", "daily, raw (|z|<=0.6)"),
             ("daily scaled by trailing 60d variance, |zs|", None, "daily, trailing-scaled"),
             ("seconds raw pooled, 8 days, filtered", "trim", "10-60 s, raw pooled"),
             ("seconds scaled by trailing 30-min variance, filtered", "trim", "10-60 s, trailing-scaled"),
             ("seconds scaled by own-day mean variance (look-ahead), filtered", "trim", "10-60 s, own-day scaled")]
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(items))
    for k, off, col in [("BTC", -0.15, "tab:orange"), ("ETH", 0.15, "tab:purple")]:
        r = T[k]["pooling"]
        a, lo, hi = [], [], []
        for pre, zr, _ in items:
            m = r["analysis"].str.startswith(pre)
            if zr is not None:
                m &= r["zr"].astype(str) == zr
            x = r[m].iloc[0]
            a.append(x["a"])
            lo.append(x["a"] - x["a_lo"])
            hi.append(x["a_hi"] - x["a"])
        ax.errorbar(a, y + off, xerr=[lo, hi], fmt="o", color=col, capsize=4, label=k)
    ax.axvline(0.5, color="r", ls="--", label="q-variance value 1/2")
    ax.set_yticks(y)
    ax.set_yticklabels([x[2] for x in items])
    ax.invert_yaxis()
    ax.set_xlabel("free quadratic coefficient a in v = c + a (z - z0)$^2$ (95% block-bootstrap CI)")
    ax.set_title("Free-slope fits, BTC vs ETH (seconds: low-trade filter, z trimmed 1-99%)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("figures/slopes_eth_vs_btc.png", dpi=130)
    plt.savefig("figures/slopes_eth_vs_btc.pdf")
    plt.close()


if __name__ == "__main__":
    main()
