import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

OUT = "figures"
RNG = np.random.default_rng(7)
HORIZONS = {
    "T=5..130 step 5 (challenge)": 5 * (np.arange(26) + 1),
    "T=5,10,20,40,80,160": np.array([5, 10, 20, 40, 80, 160]),
    "T=5..250 step 5 (1-50 weeks)": 5 * (np.arange(50) + 1),
}
Z0_BENCH = 0.021


def load(path, start=None, end=None):
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    p = d["adj_close"] if "adj_close" in d else d["close"]
    p = p.dropna().sort_index()
    if start:
        p = p[p.index >= start]
    if end:
        p = p[p.index <= end]
    return p


def windows(p, horizons, per_year, ddof):
    r = np.log(p).diff().dropna()
    v = r.values
    idx = r.index
    rows = []
    for T in horizons:
        i = 0
        while i + T <= len(v):
            w = v[i:i + T]
            s = np.std(w, ddof=ddof) * np.sqrt(per_year)
            z = w.sum() / np.sqrt(T / per_year)
            if np.isfinite(s) and s > 0 and np.isfinite(z):
                rows.append((int(T), idx[i + T - 1], z, s))
            i += T
    df = pd.DataFrame(rows, columns=["T", "date", "z_raw", "sigma"])
    df["z"] = df.groupby("T")["z_raw"].transform(lambda g: g - g.mean())
    df["var"] = df["sigma"] ** 2
    return df


def model(z, s0, z0):
    return s0**2 + (z - z0) ** 2 / 2


def model_free(z, c, a, z0):
    return c + a * (z - z0) ** 2


def bins_uniform(df, zmax, nb=60):
    e = np.linspace(-zmax, zmax, nb + 1)
    k = np.digitize(df["z"].values, e) - 1
    ok = (k >= 0) & (k < nb)
    g = pd.DataFrame({"k": k[ok], "v": df["var"].values[ok], "s": df["sigma"].values[ok]}).groupby("k")
    m = g["v"].mean()
    c = 0.5 * (e[:-1] + e[1:])
    return c[m.index.values], m.values, g["s"].mean().values, g["v"].count().values


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_all(df, zmax=0.6):
    c, m, _, n = bins_uniform(df, zmax)
    p, _ = curve_fit(model, c, m, p0=[0.3, 0.02], bounds=([0.01, -0.1], [1.5, 0.1]))
    out = {"n_windows": int(len(df)), "n_bins": int(len(c))}
    out["sigma0_free_z0"] = float(p[0])
    out["z0"] = float(p[1])
    out["R2_fixed_half"] = float(r2(m, model(c, *p)))
    q, _ = curve_fit(lambda z, s0: model(z, s0, Z0_BENCH), c, m, p0=[0.3])
    out["sigma0_z0=0.021"] = float(q[0])
    out["R2_z0=0.021"] = float(r2(m, model(c, q[0], Z0_BENCH)))
    pf, _ = curve_fit(model_free, c, m, p0=[0.1, 0.5, 0.02], bounds=([0, 0, -0.2], [3, 10, 0.2]))
    out["free_slope_a"] = float(pf[1])
    out["free_sigma0"] = float(np.sqrt(pf[0]))
    out["free_z0"] = float(pf[2])
    out["R2_free"] = float(r2(m, model_free(c, *pf)))
    return out


def boot(df, nrep=500, block_days=180, zmax=0.6):
    lab = ((df["date"] - df["date"].min()).dt.days // block_days).values
    ul = np.unique(lab)
    groups = {u: np.where(lab == u)[0] for u in ul}
    res = []
    for _ in range(nrep):
        pick = RNG.choice(ul, size=len(ul), replace=True)
        idx = np.concatenate([groups[u] for u in pick])
        d = df.iloc[idx]
        try:
            f = fit_all(d, zmax)
            res.append((f["sigma0_free_z0"], f["z0"], f["free_slope_a"]))
        except Exception:
            pass
    a = np.array(res)
    return {k: [float(np.percentile(a[:, i], 2.5)), float(np.percentile(a[:, i], 97.5))] for i, k in enumerate(["sigma0", "z0", "free_slope_a"])}


def vs_digitised(df, per_year):
    bc = pd.read_csv("digitised_black.csv").values
    rc = pd.read_csv("digitised_red.csv").values
    e = np.linspace(-1, 1, 51)
    k = np.digitize(df["z"].values, e) - 1
    ok = (k >= 0) & (k < 50)
    g = pd.DataFrame({"k": k[ok], "s": df["sigma"].values[ok], "v": df["var"].values[ok]}).groupby("k")
    c = 0.5 * (e[:-1] + e[1:])[g["s"].mean().index.values]
    ms = g["s"].mean().values
    mv = np.sqrt(g["v"].mean().values)
    ref = np.interp(c, bc[:, 0], bc[:, 1])
    sel = np.abs(c) <= 0.6
    return {
        "rms_binned_mean_sigma_vs_digitised_black_|z|<=0.6": float(np.sqrt(np.mean((ms[sel] - ref[sel]) ** 2))),
        "rms_binned_mean_sigma_vs_digitised_black_|z|<=1": float(np.sqrt(np.mean((ms - ref) ** 2))),
        "rms_sqrt_mean_var_vs_digitised_black_|z|<=0.6": float(np.sqrt(np.mean((mv[sel] - ref[sel]) ** 2))),
    }, (c, ms, mv)


def heat(ax, df, title, s0, z0, a_free=None):
    zb = np.linspace(-1, 1, 51)
    vb = np.linspace(0, 1, 51)
    H, _, _ = np.histogram2d(df["z"], df["sigma"], bins=[zb, vb])
    ax.imshow(H.T, origin="lower", extent=[-1, 1, 0, 1], aspect="auto", cmap="viridis")
    c, m, ms, _ = bins_uniform(df, 1.0, 50)
    ax.plot(c, np.sqrt(m), "k-", lw=2.5, label="binned vol (sqrt of mean variance)")
    zz = np.linspace(-1, 1, 400)
    ax.plot(zz, np.sqrt(model(zz, s0, z0)), color="red", lw=3, label=f"q-variance, sigma0={s0:.3f}, z0={z0:.3f}")
    ax.set_xlabel("z")
    ax.set_ylabel("volatility")
    ax.set_title(title)
    ax.legend(loc="upper center", fontsize=8)


def main():
    results = {}
    periods = {
        "2015-07-01..2025-07-01 (ten years before Wilmott July 2025)": ("2015-07-01", "2025-07-01"),
        "full Yahoo sample 2014-09..2026-12": (None, None),
    }
    figs = []
    for pname, (s, e) in periods.items():
        p = load("data/btc_usd_yahoo_daily.csv", s, e)
        for hname, hz in HORIZONS.items():
            for py_name, py in [("252", 252.0), ("365", 365.0)]:
                for ddof in [0, 1]:
                    df = windows(p, hz, py, ddof)
                    key = f"{pname} | {hname} | PER_YEAR={py_name} | ddof={ddof}"
                    f = fit_all(df, 0.6)
                    f["n_days"] = int(len(p))
                    if ddof == 0 and (hname.startswith("T=5..130")):
                        f["boot_95CI"] = boot(df)
                    results[key] = f
                    figs.append((key, df, f))
    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    rows = []
    for k, v in results.items():
        a, b, c, d = k.split(" | ")
        rows.append({"period": a, "horizons": b, "per_year": c, "ddof": d, **{kk: vv for kk, vv in v.items() if kk != "boot_95CI"}})
    pd.DataFrame(rows).to_csv("results.csv", index=False)
    return results, figs


if __name__ == "__main__":
    results, figs = main()
    pd.set_option("display.width", 250)
    for k, v in results.items():
        print(k)
        print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
