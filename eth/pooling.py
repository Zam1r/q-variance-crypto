import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

N_BOOT = 300
FILTER = lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.10)


def toy(sig2, zr_data, rng, reps=5):
    rows = []
    for _ in range(reps):
        v = sig2 / rng.gamma(1.5, 1.0, len(sig2))
        z = rng.standard_normal(len(sig2)) * np.sqrt(v)
        rows.append((z, v))
    z = np.concatenate([r[0] for r in rows])
    v = np.concatenate([r[1] for r in rows])
    return z, v


def toy_fit(z, v, zr):
    if zr == "trim":
        b = c.qbins(z, v, "trim", 20)
    else:
        b = c.qbins(z, v, zr, 20)
    return c.fit_free(b)["a"], c.fit_fixed(b)["R2"]


def row(label, df, zcol, vcol, zr, groups, seed=1):
    s = c.summarise(df[zcol].values, df[vcol].values, zr)
    bb = c.block_boot(df.rename(columns={zcol: "z_", vcol: "v_"}).assign(z=lambda x: x["z_"], var=lambda x: x["v_"]), zr, groups, N_BOOT, seed)
    return dict(analysis=label, n=len(df), a=s["a"], a_lo=bb["a_ci"][0], a_hi=bb["a_ci"][1], R2_fixed=s["R2"],
                R2_lo=bb["R2_ci"][0], R2_hi=bb["R2_ci"][1], s0=s["s0"], zr=str(zr))


def main():
    rng = np.random.default_rng(11)
    out = []
    p = c.load_daily()
    dw = c.daily_windows(p).dropna(subset=["trail_var"]).reset_index(drop=True)
    dw["blk"] = (dw["start"] - dw["start"].min()).dt.days // 180
    dw["zs"] = dw["z"] / np.sqrt(dw["trail_var"])
    dw["vs"] = dw["var"] / dw["trail_var"]
    dw["terc"] = pd.qcut(dw["trail_var"], 3, labels=["low", "mid", "high"])
    for zr in [0.6, "trim"]:
        out.append(row(f"daily raw pooled", dw, "z", "var", zr, ["blk"]))
    out.append(row("daily scaled by trailing 60d variance", dw, "zs", "vs", "trim", ["blk"]))
    zeq = 0.6 / np.sqrt(np.median(dw["trail_var"]))
    out.append(row(f"daily scaled by trailing 60d variance, |zs|<={zeq:.2f} (same share as |z|<=0.6)", dw, "zs", "vs", float(zeq), ["blk"]))
    for t in ["low", "mid", "high"]:
        g = dw[dw["terc"] == t]
        for zr in [0.6, "trim"]:
            out.append(row(f"daily raw, trailing-vol tercile {t}", g, "z", "var", zr, ["blk"]))
    sig2 = dw["trail_var"].values / 2
    z, v = toy(sig2, None, rng)
    a_pool, r_pool = toy_fit(z, v, "trim")
    z1, v1 = toy(np.full(len(sig2), sig2.mean()), None, rng)
    a_one, r_one = toy_fit(z1, v1, "trim")
    zs, vs = toy(sig2, None, rng)
    sc = np.tile(dw["trail_var"].values, 5)
    a_sc, r_sc = toy_fit(zs / np.sqrt(sc), vs / sc, "trim")
    a_pool6, r_pool6 = toy_fit(z, v, 0.6)
    a_one6, r_one6 = toy_fit(z1, v1, 0.6)
    out += [dict(analysis="toy: exact q-variance, one sigma0 (daily-sized sample x5)", a=a_one6, R2_fixed=r_one6, zr="0.6"),
            dict(analysis="toy: exact q-variance, sigma0^2 = trailing 60d var / 2 per window, pooled", a=a_pool6, R2_fixed=r_pool6, zr="0.6")]
    out += [dict(analysis="toy: exact q-variance, one sigma0 (daily-sized sample x5)", a=a_one, R2_fixed=r_one, zr="trim"),
            dict(analysis="toy: exact q-variance, sigma0^2 = trailing 60d var / 2 per window, pooled", a=a_pool, R2_fixed=r_pool, zr="trim"),
            dict(analysis="toy: same, each window scaled by its sigma0^2", a=a_sc, R2_fixed=r_sc, zr="trim")]
    W = {d: c.second_windows(d) for d in c.DAY_LIST}
    parts = []
    for d in c.DAY_LIST:
        w = W[d][FILTER(W[d])]
        parts.append(c.demean(w, ["T"]).assign(day=d))
    sec = pd.concat(parts, ignore_index=True).dropna(subset=["trail_var"])
    sec = sec[sec["trail_var"] > 0].reset_index(drop=True)
    sec["blk30"] = sec["start"] // 1800
    sec["zs"] = sec["z"] / np.sqrt(sec["trail_var"])
    sec["vs"] = sec["var"] / sec["trail_var"]
    sec["dayvar"] = sec.groupby("day")["var"].transform("mean")
    sec["zd"] = sec["z"] / np.sqrt(sec["dayvar"])
    sec["vd"] = sec["var"] / sec["dayvar"]
    out.append(row("seconds raw pooled, 8 days, filtered", sec, "z", "var", "trim", ["day", "blk30"]))
    out.append(row("seconds scaled by trailing 30-min variance, filtered", sec, "zs", "vs", "trim", ["day", "blk30"]))
    out.append(row("seconds scaled by own-day mean variance (look-ahead), filtered", sec, "zd", "vd", "trim", ["day", "blk30"]))
    for d in c.DAY_LIST:
        g = sec[sec["day"] == d]
        out.append(row(f"seconds {d} raw", g, "z", "var", "trim", ["blk30"]))
        out.append(row(f"seconds {d} scaled by trailing 30-min variance", g, "zs", "vs", "trim", ["blk30"]))
    sig2 = sec["trail_var"].values / 2
    z, v = toy(sig2, None, rng)
    a_pool, r_pool = toy_fit(z, v, "trim")
    dsig2 = sec["dayvar"].values / 2
    z2, v2 = toy(dsig2, None, rng)
    a_day, r_day = toy_fit(z2, v2, "trim")
    out += [dict(analysis="toy seconds: sigma0^2 = trailing 30-min var / 2 per window, pooled", a=a_pool, R2_fixed=r_pool, zr="trim"),
            dict(analysis="toy seconds: sigma0^2 = day mean var / 2 per day, pooled", a=a_day, R2_fixed=r_day, zr="trim")]
    disp = []
    for k in np.linspace(0, 1.5, 16):
        sg = np.exp(rng.normal(0, k, 1000000))
        zz, vv = toy(sg, None, rng, reps=1)
        a, R = toy_fit(zz, vv, "trim")
        a2, R2 = toy_fit(zz, vv, 1.34)
        disp.append(dict(sd_log_sigma2=k, a=a, R2_fixed=R, a_central=a2, R2_central=R2))
    disp = pd.DataFrame(disp)
    disp.to_csv("results/pooling_toy_dispersion.csv", index=False)
    res = pd.DataFrame(out)
    res.to_csv("results/pooling.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string())
    emp = dict(daily=float(np.std(np.log(dw["trail_var"]))), seconds_trailing=float(np.std(np.log(sec["trail_var"]))),
               seconds_day=float(np.std(np.log(sec["dayvar"]))))
    print(emp)
    pd.Series(emp).to_csv("results/pooling_log_var_dispersion.csv")
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    ax = axs[0]
    ax.plot(disp["sd_log_sigma2"], disp["a"], "o-", color="k", label="pooled, trimmed 1-99% z")
    ax.plot(disp["sd_log_sigma2"], disp["a_central"], "s-", color="grey", label="pooled, |z| <= 1.34 median sigma0 (like daily |z| <= 0.6)")
    ax.axhline(0.5, color="r", ls="--", label="0.5")
    for lab, x, col in [("ETH daily, trailing 60d", emp["daily"], "tab:blue"), ("ETH 10-60 s, trailing 30 min", emp["seconds_trailing"], "tab:orange"),
                        ("ETH 10-60 s, between days", emp["seconds_day"], "tab:green")]:
        ax.axvline(x, color=col, ls=":", label=lab)
    ax.set_xlabel("standard deviation of log sigma0^2 across regimes")
    ax.set_ylabel("free quadratic coefficient of pooled data")
    ax.set_ylim(0.4, None)
    ax.set_title("Toy model: pooling regimes that each obey q-variance exactly")
    ax.legend(fontsize=8)
    ax = axs[1]
    lab = ["daily raw pooled", "daily scaled by trailing 60d variance, same share", "seconds raw pooled, 8 days, filtered",
           "seconds scaled by trailing 30-min variance, filtered", "seconds scaled by own-day mean variance (look-ahead), filtered"]
    res2 = res.copy()
    res2.loc[res2["analysis"].str.startswith("daily scaled by trailing 60d variance, |zs|"), "analysis"] = "daily scaled by trailing 60d variance, same share"
    keep = (res2["zr"] == "trim") | ((res2["analysis"] == "daily raw pooled") & (res2["zr"] == "0.6")) | (res2["analysis"] == "daily scaled by trailing 60d variance, same share")
    keep &= ~((res2["analysis"] == "daily raw pooled") & (res2["zr"] == "trim"))
    sel = res2[res2["analysis"].isin(lab) & keep].set_index("analysis").loc[lab]
    y = np.arange(len(lab))
    ax.errorbar(sel["a"], y, xerr=[sel["a"] - sel["a_lo"], sel["a_hi"] - sel["a"]], fmt="o", color="k", capsize=4)
    ax.axvline(0.5, color="r", ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(["daily, raw (|z|<=0.6)", "daily, trailing-scaled (same share)", "10-60 s, raw", "10-60 s, trailing-scaled", "10-60 s, day-scaled (look-ahead)"])
    ax.set_xlabel("free quadratic coefficient, 95% block-bootstrap CI (seconds: trimmed 1-99% z)")
    ax.set_title("ETH: pooled vs volatility-scaled")
    plt.tight_layout()
    plt.savefig("figures/pooling.png", dpi=120)
    plt.savefig("figures/pooling.pdf")
    plt.close()


if __name__ == "__main__":
    main()
