
import numpy as np
import pandas as pd
import qcommon as c
from analysis import load, R, D

Y = c.SEC_PER_YEAR


def curve_match(f):
    T = f["T"].values.astype(float)
    ratio = f["var"].values / np.maximum(f["z_raw"].values ** 2, 1e-300)
    ok = np.abs(f["z_raw"].values) > 1e-9
    n = np.arange(1, 400, 2)[:, None]
    pred = (n * T[None, :] - 1) / (T[None, :] - 1)
    rel = np.abs(ratio[None, :] / pred - 1).min(0)
    return rel, ok


rows = []
for d in c.DAY_LIST:
    f = load(d)
    two = f["n_distinct"] == 2
    net0 = f["net_cents"] == 0
    line = net0
    line3 = net0 & ~two
    rel, ok = curve_match(f)
    on = ok & (rel < 1e-9)
    s_two_odd = two & ~net0
    g3 = f[(f["n_distinct"] >= 3)]
    vmed = f["var"].median()
    hi = g3[g3["var"] >= vmed]
    cnt0 = int((hi["net_cents"] == 0).sum())
    near = hi["net_cents"].abs().between(2, 5)
    cnt_nb = float(near.sum()) / 8.0
    cnt_pm1 = float((hi["net_cents"].abs() == 1).sum()) / 2.0
    r = dict(day=d, kind=c.KIND[d], windows=len(f),
             two_price_share=two.mean(), two_price_range_1tick_share=float((f.loc[two, "range_cents"] == 1).mean()),
             two_price_k_values=str(sorted(set((f.loc[two, "n_up"] - f.loc[two, "n_down"]).abs()))),
             two_price_odd_n_on_curve_share=float(on[s_two_odd.values].mean()) if s_two_odd.any() else np.nan,
             two_price_odd_n_max_rel_err=float(rel[s_two_odd.values].max()) if s_two_odd.any() else np.nan,
             ge3_price_windows_on_curve_1e9=int((on & ~two.values).sum()),
             ge3_price_windows_on_curve_1pct=int(((rel < 0.01) & ok & ~two.values).sum()),
             windows_within_1pct_of_v_eq_z2=int(((np.abs(f["var"] / np.maximum(f["z_raw"] ** 2, 1e-300) - 1) < 0.01) & (np.abs(f["z_raw"]) > 0.05)).sum()),
             windows_within_1pct_of_v_eq_z2_two_price=int(((np.abs(f["var"] / np.maximum(f["z_raw"] ** 2, 1e-300) - 1) < 0.01) & (np.abs(f["z_raw"]) > 0.05) & two).sum()),
             line_share=line.mean(), line_two_price_share=(net0 & two).mean(), line_ge3_share=line3.mean(),
             line_ge3_count=int(line3.sum()),
             line_two_price_v_median=float(f.loc[net0 & two, "var"].median()) if (net0 & two).any() else np.nan,
             line_ge3_v_median=float(f.loc[line3, "var"].median()) if line3.any() else np.nan,
             line_ge3_v_max=float(f.loc[line3, "var"].max()) if line3.any() else np.nan,
             all_v_median=float(vmed),
             line_ge3_distinct_median=float(f.loc[line3, "n_distinct"].median()) if line3.any() else np.nan,
             line_ge3_range_cents_median=float(f.loc[line3, "range_cents"].median()) if line3.any() else np.nan,
             rev_share_1s_all=float(f["rev_share"].mean()), rev_share_1s_line=float(f.loc[line, "rev_share"].mean()),
             rev_share_1s_line_ge3=float(f.loc[line3, "rev_share"].mean()) if line3.any() else np.nan,
             rev_share_trades_all=float(f["tr_revs"].sum() / max(f["tr_pairs"].sum(), 1)),
             rev_share_trades_two_price=float(f.loc[two, "tr_revs"].sum() / max(f.loc[two, "tr_pairs"].sum(), 1)),
             rev_share_trades_line_ge3=float(f.loc[line3, "tr_revs"].sum() / max(f.loc[line3, "tr_pairs"].sum(), 1)) if line3.any() else np.nan,
             trades_median_all=float(f["trades"].median()), trades_median_two_price=float(f.loc[two, "trades"].median()) if two.any() else np.nan,
             trades_median_line_ge3=float(f.loc[line3, "trades"].median()) if line3.any() else np.nan,
             trades_per_s_all=float(f["trades"].sum() / (f["T"].sum())),
             moves_median_all=float(f["n_moves"].median()), moves_median_two_price=float(f.loc[two, "n_moves"].median()) if two.any() else np.nan,
             excess_count_net0=cnt0, excess_count_net_pm1_mean=cnt_pm1, excess_count_net_pm2to5_mean=cnt_nb,
             excess_ratio_vs_pm2to5=cnt0 / cnt_nb if cnt_nb > 0 else np.nan, n_ge3_high_v=len(hi))
    hrs = f.groupby("hour").apply(lambda g: pd.Series(dict(two=(g["n_distinct"] == 2).mean(), tr=g["trades"].mean())))
    r["hour_two_price_share_min"] = float(hrs["two"].min())
    r["hour_two_price_share_max"] = float(hrs["two"].max())
    r["hour_of_max_two_price_share_utc"] = int(hrs["two"].idxmax())
    r["corr_hour_two_price_vs_trades"] = float(hrs["two"].corr(np.log(hrs["tr"])))
    hl = f[line3].groupby("hour").size().reindex(range(24), fill_value=0)
    ha = f.groupby("hour").size().reindex(range(24), fill_value=0)
    r["line_ge3_hour_chi2_p"] = float(__import__("scipy.stats", fromlist=["chisquare"]).chisquare(hl.values, f_exp=ha.values / ha.sum() * hl.sum())[1]) if hl.sum() > 30 else np.nan
    q = f["trades"].quantile(0.25)
    r["two_price_share_low_trade_quartile"] = float(two[f["trades"] <= q].mean())
    r["two_price_share_high_trade_quartile"] = float(two[f["trades"] >= f["trades"].quantile(0.75)].mean())
    rows.append(r)
res = pd.DataFrame(rows)
fb = {}
for d in ["2023-10-12", "2023-11-21"]:
    f = load(d)
    b = load(d, "book")[["T", "start", "fut_spread", "n_distinct", "net_cents"]].rename(columns={"n_distinct": "mid_distinct", "net_cents": "mid_net", "fut_spread": "fs"})
    m = f.drop(columns=["fut_spread"]).merge(b, on=["T", "start"], how="left")
    two = m["n_distinct"] == 2
    net0 = m["net_cents"] == 0
    sp = pd.read_parquet(c.ROOT / "seconds" / "data" / "series" / f"book-{d}.parquet")["spread_mean"]
    fb[d] = dict(day=d, fut_spread_median_all_seconds=float(sp.median()), fut_spread_mean_all_seconds=float(sp.mean()),
                 fut_spread_share_eq_1tick=float((sp.dropna().round(2) == 0.1).mean()),
                 fut_spread_mean_two_price_windows=float(m.loc[two, "fs"].mean()), fut_spread_mean_other_windows=float(m.loc[~two, "fs"].mean()),
                 fut_spread_mean_line_ge3=float(m.loc[net0 & ~two, "fs"].mean()),
                 mid_moves_when_spot_net0_two_price=float((m.loc[net0 & two, "mid_net"] != 0).mean()),
                 spot_two_price_net0_share_mid_also_flat=float((m.loc[net0 & two, "mid_net"] == 0).mean()),
                 mid_distinct_median_when_spot_two_price=float(m.loc[two, "mid_distinct"].median()))
res.to_csv(R / "results" / "line_characterisation.csv", index=False)
pd.DataFrame(fb.values()).to_csv(R / "results" / "futures_spread.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(res.set_index("day").T.to_string())
print(pd.DataFrame(fb.values()).T.to_string())
print(pd.read_csv(R / "results" / "bounce_aggressor.csv").assign(lo_sell_share=lambda x: x.lo_sell / x.lo_n, hi_buy_share=lambda x: x.hi_buy / x.hi_n)[["day", "n_windows", "lo_n", "lo_sell_share", "hi_n", "hi_buy_share", "sell_share"]].to_string())
