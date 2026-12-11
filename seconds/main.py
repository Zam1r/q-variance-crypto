import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

SEC_PER_YEAR = 31_536_000
TS = [10, 20, 30, 40, 50, 60]
N_BINS = 20
MIN_COUNT = 10
BLOCK_S = 1800
N_BOOT = 300
SEED = 2026
OUT = "figures"

DAYS = pd.read_csv("chosen_days.csv")
REGIME = dict(zip(DAYS["date"], DAYS["regime"]))
DAY_LIST = DAYS["date"].tolist()


def load_series(day, kind):
    if kind == "spot_last":
        return pd.read_parquet(f"data/series/spot-{day}.parquet")["last"].ffill().values
    if kind == "spot_vwap":
        return pd.read_parquet(f"data/series/spot-{day}.parquet")["vwap"].ffill().values
    if kind == "spot_bid_side":
        return pd.read_parquet(f"data/series/spot-{day}.parquet")["bid_side"].ffill().values
    if kind == "spot_ask_side":
        return pd.read_parquet(f"data/series/spot-{day}.parquet")["ask_side"].ffill().values
    if kind == "spot_mid_proxy":
        s = pd.read_parquet(f"data/series/spot-{day}.parquet")
        return ((s["bid_side"].ffill() + s["ask_side"].ffill()) / 2).values
    if kind == "um_last":
        return pd.read_parquet(f"data/series/um-{day}.parquet")["last"].ffill().values
    if kind == "um_book_mid":
        return pd.read_parquet(f"data/series/book-{day}.parquet")["mid"].ffill().values
    raise ValueError(kind)


def build_windows(day, kind, step=1):
    P = load_series(day, kind)
    first = int(np.argmax(~np.isnan(P)))
    P = P[first:]
    P = P[::step]
    r = np.diff(np.log(P))
    per_year = SEC_PER_YEAR / step
    rows = []
    for T in TS:
        m = T // step
        n = len(r) // m
        b = r[: n * m].reshape(n, m)
        x = b.sum(axis=1)
        var = b.var(axis=1, ddof=1) * per_year
        z = x / np.sqrt(T / SEC_PER_YEAR)
        nnz = (b != 0).sum(axis=1)
        start = first + (np.arange(n) * m + 0) * step
        rows.append(pd.DataFrame({"day": day, "T": T, "start": start, "z_raw": z, "var": var, "nnz": nnz}))
    return pd.concat(rows, ignore_index=True)


def prepare(days, kind, step=1, drop_zero=True, min_nnz=0, norm=False):
    parts = [build_windows(d, kind, step) for d in days]
    df = pd.concat(parts, ignore_index=True)
    df = df[np.isfinite(df["z_raw"]) & np.isfinite(df["var"])]
    if drop_zero:
        df = df[df["var"] > 0]
    if min_nnz:
        df = df[df["nnz"] >= min_nnz]
    df = df.reset_index(drop=True)
    df["z"] = df["z_raw"] - df.groupby(["day", "T"])["z_raw"].transform("mean")
    df["block"] = df["start"] // BLOCK_S
    if norm:
        v = df.groupby("day")["var"].transform("mean")
        df["var"] = df["var"] / v
        df["z"] = df["z"] / np.sqrt(v)
    return df


def bin_stats(z, var, zmax):
    if zmax == "trim":
        lo, hi = np.percentile(z, [1, 99])
        keep = (z >= lo) & (z <= hi)
        rng = (float(lo), float(hi))
    else:
        keep = np.abs(z) <= zmax
        rng = (-zmax, zmax)
    z, var = z[keep], var[keep]
    k = int(min(N_BINS, len(z) // MIN_COUNT))
    if k < 5:
        return None
    edges = np.quantile(z, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, k - 1)
    cnt = np.bincount(idx, minlength=k).astype(float)
    ok = cnt >= MIN_COUNT
    if ok.sum() < 5:
        return None
    zs = np.bincount(idx, weights=z, minlength=k)
    vs = np.bincount(idx, weights=var, minlength=k)
    v2 = np.bincount(idx, weights=var**2, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        zm, vm = zs / cnt, vs / cnt
        sd = np.sqrt(np.maximum((v2 / cnt - vm**2) * cnt / (cnt - 1), 0))
    se = sd / np.sqrt(cnt)
    return dict(z=zm[ok], v=vm[ok], se=se[ok], n=cnt[ok], n_fit=int(len(z)), rng=rng)


def m_free(z, v0, a, z0):
    return v0 + a * (z - z0) ** 2


def m_fixed(z, v0, z0):
    return v0 + 0.5 * (z - z0) ** 2


def fits(b):
    w = np.maximum(b["se"], 1e-12)
    out = {}
    try:
        p, cov = curve_fit(m_free, b["z"], b["v"], p0=[b["v"].min(), 0.5, 0.0], sigma=w, maxfev=10000)
        chi = np.sum(((b["v"] - m_free(b["z"], *p)) / w) ** 2)
        out.update(a=p[1], a_err=float(np.sqrt(cov[1, 1])), sigma0_free=float(np.sqrt(max(p[0], 0))), z0_free=p[2],
                   chi2dof_free=chi / (len(b["z"]) - 3))
    except (RuntimeError, ValueError):
        out.update(a=np.nan, a_err=np.nan, sigma0_free=np.nan, z0_free=np.nan, chi2dof_free=np.nan)
    try:
        q, _ = curve_fit(m_fixed, b["z"], b["v"], p0=[b["v"].min(), 0.0], sigma=w, maxfev=10000)
        pred = m_fixed(b["z"], *q)
        chi = np.sum(((b["v"] - pred) / w) ** 2)
        out.update(sigma0_fixed=float(np.sqrt(max(q[0], 0))), z0_fixed=q[1], chi2dof_fixed=chi / (len(b["z"]) - 2),
                   r2_fixed=1 - np.sum((b["v"] - pred) ** 2) / np.sum((b["v"] - b["v"].mean()) ** 2))
    except (RuntimeError, ValueError):
        out.update(sigma0_fixed=np.nan, z0_fixed=np.nan, chi2dof_fixed=np.nan, r2_fixed=np.nan)
    return out


def analyse(df, zmax, n_boot=0, seed=SEED):
    b = bin_stats(df["z"].values, df["var"].values, zmax)
    if b is None:
        return None
    res = dict(n_windows=int(len(df)), n_fit=b["n_fit"], z_lo=b["rng"][0], z_hi=b["rng"][1], n_bins=len(b["z"]),
               sd_z=float(df["z"].std()), mean_var=float(df["var"].mean()), **fits(b))
    if n_boot:
        rng = np.random.default_rng(seed)
        groups = {}
        for d, g in df.groupby("day"):
            groups[d] = [idx for _, idx in g.groupby("block").indices.items()]
            groups[d] = [g.index.values[ix] for ix in groups[d]]
        z, v = df["z"].values, df["var"].values
        a_s, s0_s, f0_s = [], [], []
        for _ in range(n_boot):
            ids = []
            for d, blocks in groups.items():
                pick = rng.integers(0, len(blocks), size=len(blocks))
                ids.extend(blocks[i] for i in pick)
            ix = np.concatenate(ids)
            bb = bin_stats(z[ix], v[ix], zmax)
            if bb is None:
                continue
            f = fits(bb)
            if np.isfinite(f["a"]):
                a_s.append(f["a"])
                s0_s.append(f["sigma0_fixed"])
                f0_s.append(f["chi2dof_fixed"])
        a_s = np.array(a_s)
        res.update(a_lo=float(np.percentile(a_s, 2.5)), a_hi=float(np.percentile(a_s, 97.5)), n_boot_ok=int(len(a_s)),
                   sigma0_fixed_lo=float(np.nanpercentile(s0_s, 2.5)), sigma0_fixed_hi=float(np.nanpercentile(s0_s, 97.5)))
    return res


def empty_shares():
    rows = []
    for d in DAY_LIST:
        s = pd.read_parquet(f"data/series/spot-{d}.parquet")
        P = s["last"].ffill().values
        first = int(np.argmax(~np.isnan(P)))
        sub = s.iloc[first:]
        r = np.diff(np.log(P[first:]))
        rows.append(dict(day=d, regime=REGIME[d], n_trades=int(s["n"].sum()), seconds=int(len(sub)),
                         empty_seconds=int((sub["n"] == 0).sum()), empty_share=float((sub["n"] == 0).mean()),
                         zero_return_share=float((r == 0).mean()), median_trades_per_sec=float(sub["n"].median()),
                         ann_vol_1s=float(r.std(ddof=1) * np.sqrt(SEC_PER_YEAR))))
    return pd.DataFrame(rows)


def run_table(label, kind, step, zmax, drop_zero=True, min_nnz=0, boot=False, per_day=True, per_T=False, norm=False):
    rows = []
    groups = {"pooled_all": DAY_LIST, "pooled_2017-21": [d for d in DAY_LIST if REGIME[d] == "2017-21"],
              "pooled_2022-26": [d for d in DAY_LIST if REGIME[d] == "2022-26"]}
    if per_day:
        for d in DAY_LIST:
            groups[d] = [d]
    for name, days in groups.items():
        df = prepare(days, kind, step, drop_zero, min_nnz, norm)
        r = analyse(df, zmax, N_BOOT if boot else 0)
        if r is None:
            continue
        r.update(config=label, group=name, kind=kind, step=step, zmax=str(zmax), drop_zero=drop_zero, min_nnz=min_nnz, T="all")
        rows.append(r)
        if per_T and name.startswith("pooled"):
            for T in TS:
                sub = df[df["T"] == T]
                rr = analyse(sub, zmax, 0)
                if rr:
                    rr.update(config=label, group=name, kind=kind, step=step, zmax=str(zmax), drop_zero=drop_zero, min_nnz=min_nnz, T=T)
                    rows.append(rr)
    return rows


def fmt(r):
    s = f"a={r['a']:.2f}"
    if "a_lo" in r and np.isfinite(r.get("a_lo", np.nan)):
        s += f" [{r['a_lo']:.2f},{r['a_hi']:.2f}]"
    return s + f" chi2/dof(0.5)={r['chi2dof_fixed']:.1f} R2={r['r2_fixed']:.2f} s0={r['sigma0_fixed']:.3f}"


def scatter_panel(ax, df, zmax, title, show_free=True):
    b = bin_stats(df["z"].values, df["var"].values, zmax)
    f = fits(b)
    lo, hi = b["rng"]
    sub = df[(df["z"] >= lo) & (df["z"] <= hi)]
    if len(sub) > 40000:
        sub = sub.sample(40000, random_state=1)
    cols = dict(zip(TS, plt.cm.viridis(np.linspace(0, 1, len(TS)))))
    for T in TS:
        s = sub[sub["T"] == T]
        ax.scatter(s["z"], s["var"], s=5, alpha=0.25, color=cols[T], label=f"{T} s", linewidths=0)
    ax.scatter(b["z"], b["v"], s=45, color="red", edgecolor="k", zorder=5, label="binned means (quantile)")
    zz = np.linspace(lo, hi, 300)
    ax.plot(zz, m_fixed(zz, f["sigma0_fixed"] ** 2, f["z0_fixed"]), "r-", lw=2.5,
            label=f"sigma0^2+(z-z0)^2/2, sigma0={f['sigma0_fixed']:.3f}")
    if show_free:
        ax.plot(zz, m_free(zz, f["sigma0_free"] ** 2, f["a"], f["z0_free"]), "b--", lw=2, label=f"free slope a={f['a']:.2f}")
    top = np.percentile(sub["var"], 97)
    ax.set_ylim(0, max(top, b["v"].max() * 1.2))
    ax.set_xlim(lo, hi)
    ax.set_xlabel("z = x/sqrt(T)")
    ax.set_ylabel("annualised realised variance")
    ax.set_title(title, fontsize=10)
    leg = ax.legend(fontsize=7, loc="upper center", ncol=2, markerscale=2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return f


def window_diagnostics():
    rows = []
    for d in DAY_LIST:
        w = build_windows(d, "spot_last", 1)
        for T, g in w.groupby("T"):
            rows.append(dict(day=d, T=T, n_windows=len(g), share_zero_var=float((g["var"] <= 0).mean()),
                             share_one_nonzero_return=float((g["nnz"] == 1).mean()),
                             share_le2_nonzero_returns=float((g["nnz"] <= 2).mean()),
                             mean_nonzero_returns=float(g["nnz"].mean())))
    return pd.DataFrame(rows)


def main():
    window_diagnostics().to_csv("window_diagnostics.csv", index=False)
    es = empty_shares()
    es.to_csv("empty_seconds.csv", index=False)
    print(es.to_string())
    allrows = []
    for zmax in [0.6, "trim"]:
        allrows += run_table(f"primary spot last 1s, zmax={zmax}", "spot_last", 1, zmax, boot=True, per_T=True)
    for zmax in [1.0, "trim"]:
        allrows += run_table(f"normalised by day mean variance, zmax={zmax}", "spot_last", 1, zmax, boot=True, per_day=False, norm=True)
    allrows += run_table("keep zero-variance windows, zmax=trim", "spot_last", 1, "trim", drop_zero=False)
    allrows += run_table("keep zero-variance windows, zmax=0.6", "spot_last", 1, 0.6, drop_zero=False)
    allrows += run_table("exclude windows with <3 nonzero returns, zmax=trim", "spot_last", 1, "trim", min_nnz=3)
    for kind, step in [("spot_last", 2), ("spot_last", 5), ("spot_vwap", 1), ("spot_bid_side", 1),
                       ("spot_ask_side", 1), ("spot_mid_proxy", 1)]:
        for zmax in [0.6, "trim"]:
            allrows += run_table(f"robust {kind} step={step}s, zmax={zmax}", kind, step, zmax)
    res = pd.DataFrame(allrows)
    res.to_csv("results_spot.csv", index=False)
    fut = []
    for d in ["2023-10-12", "2023-11-21"]:
        for kind in ["um_last", "um_book_mid"]:
            for zmax in [0.6, "trim"]:
                df = prepare([d], kind, 1)
                r = analyse(df, zmax, N_BOOT)
                r.update(config=f"futures {kind} zmax={zmax}", group=d, kind=kind, step=1, zmax=str(zmax), T="all")
                fut.append(r)
        for zmax in [0.6, "trim"]:
            df = prepare([d], "spot_last", 1)
            r = analyse(df, zmax, N_BOOT)
            r.update(config=f"spot_last same day zmax={zmax}", group=d, kind="spot_last", step=1, zmax=str(zmax), T="all")
            fut.append(r)
    pd.DataFrame(fut).to_csv("results_futures.csv", index=False)
    return res, pd.DataFrame(fut)


def figures(res):
    for zmax, tag in [(0.6, "z0.6"), ("trim", "trim")]:
        fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
        for ax, reg in zip(axs, ["2017-21", "2022-26"]):
            days = [d for d in DAY_LIST if REGIME[d] == reg]
            df = prepare(days, "spot_last", 1)
            r = res[(res.config == f"primary spot last 1s, zmax={zmax}") & (res.group == f"pooled_{reg}") & (res["T"] == "all")].iloc[0]
            scatter_panel(ax, df, zmax, f"BTCUSDT spot, T=10-60 s, regime {reg}, {len(days)} days pooled\n"
                          f"free slope a={r['a']:.2f} [{r['a_lo']:.2f}, {r['a_hi']:.2f}], chi2/dof(0.5)={r['chi2dof_fixed']:.1f}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/fig_seconds_pooled_{tag}.png", dpi=130)
        plt.close()
        fig, axs = plt.subplots(2, 4, figsize=(20, 9))
        for ax, d in zip(axs.ravel(), DAY_LIST):
            df = prepare([d], "spot_last", 1)
            r = res[(res.config == f"primary spot last 1s, zmax={zmax}") & (res.group == d) & (res["T"] == "all")].iloc[0]
            scatter_panel(ax, df, zmax, f"{d} ({REGIME[d]}, {DAYS.set_index('date').loc[d, 'kind']})\n"
                          f"a={r['a']:.2f} [{r['a_lo']:.2f}, {r['a_hi']:.2f}], chi2/dof(0.5)={r['chi2dof_fixed']:.1f}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/fig_seconds_per_day_{tag}.png", dpi=110)
        plt.close()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
    for ax, reg in zip(axs, ["2017-21", "2022-26"]):
        days = [d for d in DAY_LIST if REGIME[d] == reg]
        df = prepare(days, "spot_last", 1, norm=True)
        r = res[(res.config == "normalised by day mean variance, zmax=trim") & (res.group == f"pooled_{reg}")].iloc[0]
        scatter_panel(ax, df, "trim", f"BTCUSDT spot 10-60 s, regime {reg}: each day scaled by its mean variance\n"
                      f"free slope a={r['a']:.2f} [{r['a_lo']:.2f}, {r['a_hi']:.2f}], chi2/dof(0.5)={r['chi2dof_fixed']:.1f}")
        ax.set_xlabel("z / sqrt(day mean variance)")
        ax.set_ylabel("variance / day mean variance")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_seconds_pooled_normalised.png", dpi=130)
    plt.close()
    fig, ax = plt.subplots(figsize=(11, 6))
    robust = res[(res["T"] == "all") & (res.group.isin(DAY_LIST)) & (res.zmax == "trim") & (res.drop_zero == True) & (res.min_nnz == 0)].copy()
    robust["label"] = robust["kind"] + " step" + robust["step"].astype(str)
    labels = list(dict.fromkeys(robust["label"]))
    for i, lab in enumerate(labels):
        s = robust[robust.label == lab]
        ax.scatter(np.full(len(s), i) + np.linspace(-0.15, 0.15, len(s)), s["a"], c=[0 if REGIME[g] == "2017-21" else 1 for g in s.group], cmap="coolwarm", s=40, edgecolor="k")
    ax.axhline(0.5, color="k", ls="--", label="theory 0.5")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("free slope a (per day)")
    ax.set_title("Per-day free slope under different price constructions (blue 2017-21, red 2022-26; trimmed 1-99% range)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_bounce_robustness.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    res, fut = main()
    figures(res)
    pd.set_option("display.width", 250)
    for _, r in res[(res["T"] == "all") & (res.config.str.startswith("primary"))].iterrows():
        print(r["config"], r["group"], fmt(r))
