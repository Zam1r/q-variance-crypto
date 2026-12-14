import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

M = 20
SEED = 4
FILTER = lambda d: (d["var"] > 0) & (d["blk_empty"] <= 0.10)


def curve(df, unit_col, zr, rng, scaled=False):
    units = np.array(sorted(df[unit_col].unique()))
    out = np.full((M, len(units)), np.nan)
    s0 = np.full((M, len(units)), np.nan)
    groups = {u: g for u, g in df.groupby(unit_col)}
    for m in range(M):
        order = rng.permutation(units)
        acc = []
        for k, u in enumerate(order):
            acc.append(groups[u])
            d = pd.concat(acc)
            z = d["zs"].values if scaled else d["z"].values
            v = d["vs"].values if scaled else d["var"].values
            b = c.qbins(z, v, zr, 20)
            if b is None:
                continue
            fx = c.fit_fixed(b)
            out[m, k], s0[m, k] = fx["R2"], fx["s0"]
    return out, s0


def plot_curve(ax, R, title, xlabel):
    k = np.arange(1, R.shape[1] + 1)
    for row in R:
        ax.plot(k, row, color="lightgrey", lw=1)
    ax.plot(k, np.nanmean(R, 0), color="tab:blue", lw=2.5, label=f"Average running R$^2$ ({M} runs)")
    ax.set_ylim(min(0.6, np.nanpercentile(R, 5) - 0.02), 1.0)
    ax.set_xlim(1, R.shape[1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("R$^2$ Score")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")


def shuffled_daily(p, rng):
    r = np.log(p).diff().dropna().values
    r = rng.permutation(r)
    q = pd.Series(np.exp(np.concatenate([[0], np.cumsum(r)])) * p.iloc[0], index=p.index)
    return q


def panel(ax, df, title):
    b = c.qbins(df["z"].values, df["var"].values, 0.6, 20)
    fx = c.fit_fixed(b)
    sub = df[np.abs(df["z"]) <= 0.6]
    ax.scatter(sub["z"], sub["var"], s=4, c=sub["T"], cmap="Greys_r", vmin=0, vmax=200, alpha=0.8, linewidths=0)
    ax.plot(b["z"], b["v"], color="blue", lw=2)
    zz = np.linspace(-0.6, 0.6, 300)
    ax.plot(zz, c.qmodel(zz, fx["s0"], fx["z0"]), color="red", lw=2)
    ax.text(0.5, 0.93, f"sig0 = {fx['s0']:.3f} zoff = {fx['z0']:.3f} R^2 = {fx['R2']:.3f}", color="red", transform=ax.transAxes, ha="center")
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("z")
    ax.set_ylabel("v")
    ax.set_title(title, fontsize=10)


def main():
    rng = np.random.default_rng(SEED)
    p = c.load_daily()
    dw = c.daily_windows(p)
    dw["unit"] = dw["start"].dt.year.clip(lower=2018)
    dw["zs"] = dw["z"] / np.sqrt(dw["trail_var"])
    dw["vs"] = dw["var"] / dw["trail_var"]
    rows = []
    Rd, Sd = curve(dw, "unit", 0.6, rng)
    Rd10, _ = curve(dw, "unit", 1.0, rng)
    dws = dw.dropna(subset=["zs"])
    Rds, _ = curve(dws, "unit", "trim", rng, scaled=True)
    ps = shuffled_daily(p, rng)
    sw = c.daily_windows(ps)
    sw["unit"] = sw["start"].dt.year.clip(lower=2018)
    Rsh, _ = curve(sw, "unit", 0.6, rng)
    r = np.log(p).diff().dropna().values
    gp = c.fit_garch(r, "t")
    print("garch", gp, flush=True)
    grows = []
    Rg = None
    for k in range(50):
        sim = c.simulate_garch(gp, len(r), np.random.default_rng(100 + k), "t")
        pg = pd.Series(np.exp(np.concatenate([[0], np.cumsum(sim)])) * p.iloc[0], index=p.index)
        gw = c.daily_windows(pg)
        gw["unit"] = gw["start"].dt.year.clip(lower=2018)
        b = c.qbins(gw["z"].values, gw["var"].values, 0.6, 20)
        grows.append(dict(path=k, R2_all=c.fit_fixed(b)["R2"], a_free=c.fit_free(b)["a"]))
        if k == 0:
            Rg, _ = curve(gw, "unit", 0.6, rng)
    gdf = pd.DataFrame(grows)
    gdf.to_csv("results/convergence_garch_paths.csv", index=False)
    print("garch R2_all mean", gdf.R2_all.mean(), "pct", np.percentile(gdf.R2_all, [5, 50, 95]), "a_free", np.percentile(gdf.a_free, [5, 50, 95]), flush=True)
    for lab, R in [("daily, |z|<=0.6", Rd), ("daily, |z|<=1.0", Rd10), ("daily, trailing-60d scaled, trimmed", Rds), ("daily, shuffled returns, |z|<=0.6", Rsh), ("daily, GARCH(1,1)-t simulated path 0, |z|<=0.6", Rg)]:
        mean = np.nanmean(R, 0)
        rows.append(dict(series=lab, units=R.shape[1], R2_first=mean[0], R2_2=mean[1], R2_3=mean[2], R2_all=mean[-1],
                         R2_min_single=float(np.nanmin(R[:, 0])), R2_max_single=float(np.nanmax(R[:, 0]))))
    singles = []
    for u, g in dw.groupby("unit"):
        b = c.qbins(g["z"].values, g["var"].values, 0.6, 20)
        fx = c.fit_fixed(b)
        singles.append(dict(year=u, n=len(g), s0=fx["s0"], R2=fx["R2"], a_free=c.fit_free(b)["a"]))
    pd.DataFrame(singles).to_csv("results/convergence_daily_by_year.csv", index=False)
    W = {d: c.second_windows(d) for d in c.DAY_LIST}
    parts = []
    for d in c.DAY_LIST:
        w = W[d][FILTER(W[d])]
        w = c.demean(w, ["T"]).assign(day=d)
        parts.append(w)
    sec = pd.concat(parts, ignore_index=True)
    sec["zs"] = sec["z"] / np.sqrt(sec["trail_var"])
    sec["vs"] = sec["var"] / sec["trail_var"]
    sec["hour"] = sec["day"] + "-" + (sec["start"] // 3600).astype(str)
    Rs, _ = curve(sec, "day", "trim", rng)
    secs = sec.dropna(subset=["zs"])
    Rss, _ = curve(secs, "day", "trim", rng, scaled=True)
    Rh, _ = curve(secs, "hour", "trim", rng, scaled=True)
    for lab, R in [("seconds, filtered, raw pooling by day", Rs), ("seconds, filtered, trailing-30min scaled, by day", Rss),
                   ("seconds, filtered, trailing-30min scaled, by hour", Rh)]:
        mean = np.nanmean(R, 0)
        rows.append(dict(series=lab, units=R.shape[1], R2_first=mean[0], R2_2=mean[1], R2_3=mean[2], R2_all=mean[-1],
                         R2_min_single=float(np.nanmin(R[:, 0])), R2_max_single=float(np.nanmax(R[:, 0]))))
    res = pd.DataFrame(rows)
    res.to_csv("results/convergence.csv", index=False)
    print(res.to_string())
    np.save("results/convergence_daily_R2.npy", Rd)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    plot_curve(ax, Rd, f"ETH daily: convergence as calendar years are added (M={M} random orders)\nT = 5 to 130 days, 20 quantile bins, |z| <= 0.6", "Number of years mixed")
    plt.tight_layout()
    plt.savefig("figures/convergence_daily.png", dpi=130)
    plt.savefig("figures/convergence_daily.pdf")
    plt.close()
    fig, axs = plt.subplots(1, 4, figsize=(24, 5.2))
    plot_curve(axs[0], Rd, "ETH daily, years added", "Number of years mixed")
    plot_curve(axs[1], Rsh, "Same, shuffled daily returns (control)", "Number of years mixed")
    axs[1].set_ylim(np.nanpercentile(Rsh, 2) - 0.05, 1.0)
    plot_curve(axs[2], Rg, "Same, one GARCH(1,1)-t path fitted to ETH (control)", "Number of years mixed")
    axs[2].set_ylim(min(0.0, np.nanpercentile(Rg, 2) - 0.05), 1.0)
    plot_curve(axs[3], Rds, "ETH daily, each window scaled by trailing 60-day variance", "Number of years mixed")
    plt.tight_layout()
    plt.savefig("figures/convergence_daily_controls.png", dpi=110)
    plt.savefig("figures/convergence_daily_controls.pdf")
    plt.close()
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.2))
    plot_curve(axs[0], Rs, "ETH 10-60 s, filtered, days added (raw pooling)", "Number of days mixed")
    axs[0].set_ylim(min(0.0, np.nanmin(Rs)), 1.0)
    plot_curve(axs[1], Rss, "ETH 10-60 s, filtered, scaled by trailing 30-min variance", "Number of days mixed")
    plot_curve(axs[2], Rh, "Same, one-hour blocks added", "Number of one-hour blocks mixed")
    plt.tight_layout()
    plt.savefig("figures/convergence_seconds.png", dpi=110)
    plt.savefig("figures/convergence_seconds.pdf")
    plt.close()
    years = sorted(dw["unit"].unique())
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    for ax, k in zip(axs.ravel(), [1, 2, 3, len(years)]):
        sel = years[:k]
        panel(ax, dw[dw["unit"].isin(sel)], f"{sel[0]}" + (f" to {sel[-1]}" if k > 1 else "") + f" ({k} year{'s' if k > 1 else ''})")
    plt.tight_layout()
    plt.savefig("figures/convergence_daily_panels.png", dpi=110)
    plt.savefig("figures/convergence_daily_panels.pdf")
    plt.close()


if __name__ == "__main__":
    main()
