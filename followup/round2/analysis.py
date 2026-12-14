
import numpy as np
import pandas as pd
import qcommon as c

R = c.ROOT / "email_figs" / "round2"
D = R / "data"
N_BOOT = 200
Y = c.SEC_PER_YEAR


def load(day, src="spot"):
    f = pd.read_parquet(D / f"{src}-{day}.parquet")
    f = f[f["var"] > 0].copy()
    if src == "spot":
        t = pd.read_parquet(D / f"trades-{day}.parquet")
        f = f.merge(t, on=["T", "start"], how="left")
    f["kk"] = (f["n_up"] - f["n_down"]).abs()
    return f


def categories(f):
    two = f["n_distinct"] == 2
    net0 = f["net_cents"] == 0
    return dict(
        windows=len(f),
        two_price=two.mean(),
        two_price_net0=(two & net0).mean(),
        two_price_odd=(two & ~net0).mean(),
        single_jump=(two & (f["n_moves"] == 1)).mean(),
        net0_all=net0.mean(),
        net0_3plus=(net0 & ~two).mean(),
        le2_moves=(f["n_moves"] <= 2).mean(),
        one_dominant_jump=((f["n_distinct"] >= 3) & (f["jump_share"] >= 0.9)).mean(),
        near_zero_abs_z_lt_0p01=(np.abs(f["z"]) < 0.01).mean(),
    )


FILTERS = {
    "none": lambda f: np.ones(len(f), bool),
    "ge3_distinct_prices": lambda f: (f["n_distinct"] >= 3).values,
    "drop_pure_alternation": lambda f: ~((f["n_distinct"] == 2) & (f["n_moves"] >= 2)).values,
    "drop_jump_dominated": lambda f: (f["jump_share"] < 0.9).values,
    "range_gt_3_cents": lambda f: (f["range_cents"] > 3).values,
    "drop_net_zero_windows": lambda f: (f["net_cents"] != 0).values,
    "lowtrade_5min_blocks_le10pct_empty": lambda f: (f["blk_empty"] <= 0.10).values,
    "lowtrade_and_ge3_distinct": lambda f: ((f["blk_empty"] <= 0.10) & (f["n_distinct"] >= 3)).values,
}


def centre_dip(z, v, fx):
    b = c.qbins(z, v, "trim", 20)
    i = int(np.argmin(np.abs(b["z"] - fx["z0"])))
    pred = c.qmodel(b["z"][i], fx["s0"], fx["z0"])
    return float(b["v"][i]), float(pred), float(b["v"][i] / pred - 1), float(b["z"][i])


def fit_row(df, label, group, flt, base_n):
    z, v = df["z"].values, df["var"].values
    s = c.summarise(z, v, "trim")
    if s is None:
        return dict(series=label, group=group, filter=flt, n_windows=len(df), kept_share=len(df) / base_n)
    b = c.qbins(z, v, "trim", 20)
    s["a_unweighted"] = c.fit_free(b, weighted=False)["a"]
    s.update(c.block_boot(df, "trim", ["day", "blk30"], N_BOOT, 2026))
    vc, pc, dip, zc = centre_dip(z, v, s)
    s.update(series=label, group=group, filter=flt, n_windows=len(df), kept_share=len(df) / base_n,
             centre_bin_v=vc, centre_bin_pred=pc, centre_bin_rel_dev=dip)
    return s


def build(label, days, flt, src="spot"):
    parts = []
    base = 0
    for d in days:
        f = LOADED[(src, d)]
        base += len(f)
        parts.append(f[FILTERS[flt](f)])
    df = pd.concat(parts, ignore_index=True)
    df = c.demean(df, ["day", "T"])
    df["blk30"] = df["start"] // 1800
    return df, base


LOADED = {}


def main():
    for d in c.DAY_LIST:
        LOADED[("spot", d)] = load(d)
    for d in ["2023-10-12", "2023-11-21"]:
        for s in ["book", "um"]:
            LOADED[(s, d)] = load(d, s)
    rows = []
    for d in c.DAY_LIST:
        r = categories(LOADED[("spot", d)])
        r.update(day=d, kind=c.KIND[d], series="spot last trade")
        rows.append(r)
    for d in ["2023-10-12", "2023-11-21"]:
        for s, nm in [("book", "futures bid-ask mid"), ("um", "futures last trade")]:
            r = categories(LOADED[(s, d)])
            r.update(day=d, kind=c.KIND[d], series=nm)
            rows.append(r)
    cat = pd.DataFrame(rows)
    cat.to_csv(R / "results" / "window_categories.csv", index=False)
    print(cat.round(4).to_string())
    groups = {d: [d] for d in c.DAY_LIST}
    groups["pooled_all_8_days"] = c.DAY_LIST
    groups["pooled_2017-21"] = [d for d in c.DAY_LIST if c.REGIME[d] == "2017-21"]
    groups["pooled_2022-26"] = [d for d in c.DAY_LIST if c.REGIME[d] == "2022-26"]
    out = []
    for flt in FILTERS:
        for g, days in groups.items():
            df, base = build("spot last trade", days, flt)
            out.append(fit_row(df, "spot last trade", g, flt, base))
            o = out[-1]
            print(flt, g, f"kept={o['kept_share']:.2f}", f"a={o.get('a', float('nan')):.2f}", f"R2={o.get('R2', float('nan')):.3f}", f"s0={o.get('s0', float('nan')):.3f}", flush=True)
    for d in ["2023-10-12", "2023-11-21"]:
        for s, nm in [("book", "futures bid-ask mid"), ("um", "futures last trade")]:
            for flt in ["none", "ge3_distinct_prices", "drop_pure_alternation"]:
                df, base = build(nm, [d], flt, s)
                out.append(fit_row(df, nm, d, flt, base))
                o = out[-1]
                print(nm, d, flt, f"kept={o['kept_share']:.2f}", f"a={o.get('a', float('nan')):.2f}", f"R2={o.get('R2', float('nan')):.3f}", f"s0={o.get('s0', float('nan')):.3f}", flush=True)
    res = pd.DataFrame(out)
    for k in ["a_ci", "s0_ci", "R2_ci"]:
        res[k + "_lo"] = res[k].map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
        res[k + "_hi"] = res[k].map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    res = res.drop(columns=["a_ci", "s0_ci", "R2_ci"])
    res.to_csv(R / "results" / "filter_fits.csv", index=False)


if __name__ == "__main__":
    main()
