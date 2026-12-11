import os
import time
import argparse

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize
from scipy.signal import lfilter
from scipy.special import gammaln

DATA_FILE = "btc_1m.parquet"
BASE_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/"
START, END = "2017-09", "2026-11"

STEP = 5
DDOF = 1
ZMAX = 0.6
N_BINS = 20
MIN_COUNT = 10
MIN_BINS = 5
BIN_MODE = "quantile"
N_BOOT = 200
BLOCK_DAYS = 14
MIN_M = 3
SEED = 12345
OUT_DIR = "figures"
THEORY_SLOPE = 0.5

HORIZONS_MIN = {"1 hour": 60, "4 hours": 240, "1 day": 1440, "5 days": 7200}
SCAN_MIN, SCAN_MAX, SCAN_POINTS = 15, 30 * 1440, 18


def per_year(step):
    return 365 * 24 * 60 // step


def pretty_minutes(minutes):
    if minutes < 60:
        return f"{minutes:.0f}m"
    if minutes < 1440:
        h = minutes / 60
        return f"{h:.0f}h" if abs(h - round(h)) < 0.05 else f"{h:.1f}h"
    d = minutes / 1440
    return f"{d:.0f}d" if abs(d - round(d)) < 0.05 else f"{d:.1f}d"


def load_month(year, month):
    name = f"BTCUSDT-1m-{year}-{month:02d}.zip"
    if not os.path.exists(name):
        response = requests.get(BASE_URL + name, timeout=120)
        response.raise_for_status()
        with open(name, "wb") as f:
            f.write(response.content)
    df = pd.read_csv(name, header=None, usecols=[0, 4], names=["time", "close"])
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    unit = "us" if df["time"].iloc[0] > 1e14 else "ms"
    df["time"] = pd.to_datetime(df["time"], unit=unit)
    return df


def build_dataset():
    frames = []
    for p in pd.period_range(START, END, freq="M"):
        print("  loading", p)
        frames.append(load_month(p.year, p.month))
    btc = pd.concat(frames, ignore_index=True).sort_values("time")
    btc = btc.drop_duplicates("time")
    btc.to_parquet(DATA_FILE)
    return btc


def get_returns(step):
    btc = pd.read_parquet(DATA_FILE) if os.path.exists(DATA_FILE) else build_dataset()
    t = btc["time"]
    if not pd.api.types.is_datetime64_any_dtype(t):
        t = pd.to_numeric(t)
        t = np.where(t > 1e14, t // 1000, t)
        btc["time"] = pd.to_datetime(t, unit="ms")
    btc = btc.sort_values("time").drop_duplicates("time")
    close = btc.set_index("time")["close"]
    close = close.resample(f"{step}min").last()
    r = np.log(close).diff().iloc[1:]
    return r


def make_windows(r, m, step):
    py = per_year(step)
    n = len(r) // m
    blocks = r[: n * m].reshape(n, m)
    x = blocks.sum(axis=1)
    ok = ~np.isnan(x)
    blocks, x = blocks[ok], x[ok]
    var = blocks.var(axis=1, ddof=DDOF) * py
    z = x / np.sqrt(m / py)
    z = z - z.mean()
    return z, var


def bin_stats(z, var, zmax=ZMAX, n_bins=N_BINS, min_count=MIN_COUNT, mode=BIN_MODE):
    keep = np.abs(z) <= zmax
    z, var = z[keep], var[keep]
    k = int(min(n_bins, len(z) // min_count))
    if k < MIN_BINS:
        return None
    if mode == "quantile":
        edges = np.quantile(z, np.linspace(0, 1, k + 1))
    else:
        edges = np.linspace(-zmax, zmax, k + 1)
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, k - 1)
    cnt = np.bincount(idx, minlength=k).astype(float)
    ok = cnt >= min_count
    if ok.sum() < MIN_BINS:
        return None
    zsum = np.bincount(idx, weights=z, minlength=k)
    vsum = np.bincount(idx, weights=var, minlength=k)
    v2sum = np.bincount(idx, weights=var ** 2, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        zm, vm = zsum / cnt, vsum / cnt
        sd = np.sqrt(np.maximum((v2sum / cnt - vm ** 2) * cnt / (cnt - 1), 0))
    se = sd / np.sqrt(cnt)
    return dict(z=zm[ok], v=vm[ok], se=se[ok], n=cnt[ok], n_windows=int(len(z)))


def model_free(z, v0, a, z0):
    return v0 + a * (z - z0) ** 2


def model_fixed(z, v0, z0):
    return v0 + THEORY_SLOPE * (z - z0) ** 2


def fit_free(b):
    w = np.maximum(b["se"], 1e-12)
    try:
        p, cov = curve_fit(model_free, b["z"], b["v"], p0=[b["v"].min(), 0.5, 0.0], sigma=w, maxfev=5000)
    except (RuntimeError, ValueError):
        return dict(v0=np.nan, a=np.nan, z0=np.nan, a_err=np.nan, chi2dof=np.nan)
    chi2 = np.sum(((b["v"] - model_free(b["z"], *p)) / w) ** 2)
    err = np.sqrt(np.diag(cov))
    return dict(v0=p[0], a=p[1], z0=p[2], a_err=err[1], chi2dof=chi2 / (len(b["z"]) - 3))


def fit_fixed(b):
    w = np.maximum(b["se"], 1e-12)
    try:
        p, cov = curve_fit(model_fixed, b["z"], b["v"], p0=[b["v"].min(), 0.0], sigma=w, maxfev=5000)
    except (RuntimeError, ValueError):
        return dict(v0=np.nan, z0=np.nan, chi2dof=np.nan, r2=np.nan)
    pred = model_fixed(b["z"], *p)
    chi2 = np.sum(((b["v"] - pred) / w) ** 2)
    r2 = 1 - np.sum((b["v"] - pred) ** 2) / np.sum((b["v"] - b["v"].mean()) ** 2)
    return dict(v0=p[0], z0=p[1], chi2dof=chi2 / (len(b["z"]) - 2), r2=r2)


def block_indices(n, block, rng):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def bootstrap_slope(z, var, m, step, n_boot, rng, **bin_kw):
    block = max(1, int(round(BLOCK_DAYS * 1440 / (m * step))))
    block = min(block, len(z))
    out = []
    for _ in range(n_boot):
        idx = block_indices(len(z), block, rng)
        b = bin_stats(z[idx], var[idx], **bin_kw)
        if b is None:
            continue
        a = fit_free(b)["a"]
        if np.isfinite(a):
            out.append(a)
    return np.array(out)


def analyse(r, m, step, n_boot=N_BOOT, seed=SEED, keep_arrays=False, **bin_kw):
    z, var = make_windows(r, m, step)
    b = bin_stats(z, var, **bin_kw)
    if b is None:
        return None
    free, fixed = fit_free(b), fit_fixed(b)
    res = dict(m=m, minutes=m * step, n_windows=len(z), n_fit=b["n_windows"], n_bins=len(b["z"]),
               a=free["a"], a_err=free["a_err"], sigma0_free=np.sqrt(max(free["v0"], 0)),
               z0_free=free["z0"], chi2dof_free=free["chi2dof"],
               sigma0_fixed=np.sqrt(max(fixed["v0"], 0)), z0_fixed=fixed["z0"],
               chi2dof_fixed=fixed["chi2dof"], r2_fixed=fixed["r2"],
               boot_mean=np.nan, boot_lo=np.nan, boot_hi=np.nan)
    if n_boot > 0:
        rng = np.random.default_rng(seed + m)
        s = bootstrap_slope(z, var, m, step, n_boot, rng, **bin_kw)
        if len(s) > 10:
            res.update(boot_mean=s.mean(), boot_lo=np.percentile(s, 2.5), boot_hi=np.percentile(s, 97.5))
    if keep_arrays:
        res.update(z=z, var=var, bins=b, free=free, fixed=fixed)
    return res


def garch_variance(e, alpha, beta):
    omega = 1.0 - alpha - beta
    drive = omega + alpha * np.concatenate(([1.0], e[:-1] ** 2))
    return lfilter([1.0], [1.0, -beta], drive, zi=[beta])[0]


def garch_negloglik(params, e, dist):
    alpha, beta = params[0], params[1]
    if alpha < 1e-6 or beta < 0 or alpha + beta > 0.9999:
        return 1e12
    h = garch_variance(e, alpha, beta)
    if dist == "normal":
        return 0.5 * np.mean(np.log(h) + e ** 2 / h)
    nu = params[2]
    if nu <= 2.05 or nu > 200:
        return 1e12
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return -np.mean(c - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e ** 2 / (h * (nu - 2))))


def fit_garch(r, dist="t"):
    mu, sd = r.mean(), r.std()
    e = (r - mu) / sd
    x0 = [0.1, 0.85] + ([5.0] if dist == "t" else [])
    best = None
    for start in (x0, [0.05, 0.93] + x0[2:]):
        res = minimize(garch_negloglik, start, args=(e, dist), method="Nelder-Mead",
                       options=dict(xatol=1e-4, fatol=1e-8, maxiter=400))
        if best is None or res.fun < best.fun:
            best = res
    alpha, beta = best.x[0], best.x[1]
    nu = best.x[2] if dist == "t" else np.inf
    return dict(mu=mu, sd=sd, alpha=alpha, beta=beta, nu=nu)


def simulate_garch(p, n, rng, dist="t"):
    alpha, beta, nu = p["alpha"], p["beta"], p["nu"]
    omega = 1.0 - alpha - beta
    if dist == "t":
        eps = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    else:
        eps = rng.standard_normal(n)
    out = np.empty(n)
    h = 1.0
    for i in range(n):
        e = np.sqrt(h) * eps[i]
        out[i] = e
        h = omega + alpha * e * e + beta * h
    return p["mu"] + p["sd"] * out


def make_nulls(r, dist, seed=SEED):
    rng = np.random.default_rng(seed)
    nulls = {}
    nulls["Shuffled"] = rng.permutation(r)
    nulls["GBM"] = rng.normal(r.mean(), r.std(), len(r))
    p = fit_garch(r, dist)
    print(f"  GARCH(1,1)-{dist} fit: alpha={p['alpha']:.3f}  beta={p['beta']:.3f}  "
          f"alpha+beta={p['alpha'] + p['beta']:.4f}  nu={p['nu']:.2f}")
    nulls["GARCH"] = simulate_garch(p, len(r), rng, dist)
    return nulls


COLORS = {"Real BTC": "black", "Shuffled": "tab:orange", "GBM": "tab:green", "GARCH": "tab:blue"}


def style():
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "figure.dpi": 100})


def fig_panels(main, zmax):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (label, res) in zip(axes.ravel(), main.items()):
        b, z, var = res["bins"], res["z"], res["var"]
        fx, fr = res["fixed"], res["free"]
        sig_b = np.sqrt(b["v"])
        sig_err = b["se"] / (2 * sig_b)
        xl = zmax + 0.15
        yl = 1.45 * (sig_b + sig_err).max()
        sel = np.abs(z) < xl
        hb = ax.hexbin(z[sel], np.sqrt(var[sel]), gridsize=36, extent=(-xl, xl, 0, yl),
                       bins="log", cmap="Greys", mincnt=1, alpha=0.55, linewidths=0)
        zz = np.linspace(-zmax, zmax, 200)
        ax.plot(zz, np.sqrt(model_fixed(zz, fx["v0"], fx["z0"])), color="tab:red", lw=2,
                label=f"theory, slope fixed 0.5\n  $\\sigma_0$={np.sqrt(max(fx['v0'], 0)):.2f}, "
                      f"$\\chi^2$/dof={fx['chi2dof']:.1f}")
        ax.plot(zz, np.sqrt(np.maximum(model_free(zz, fr["v0"], fr["a"], fr["z0"]), 0)),
                color="tab:blue", lw=2, ls="--",
                label=f"free fit, slope a={fr['a']:.2f} $\\pm$ {fr['a_err']:.2f}\n"
                      f"  $\\chi^2$/dof={fr['chi2dof']:.1f}")
        ax.errorbar(b["z"], sig_b, yerr=sig_err, fmt="o", color="black", ms=4, capsize=2,
                    label=f"bin averages ({len(b['z'])} bins)", zorder=5)
        ax.axvline(-zmax, color="grey", lw=0.8, ls=":")
        ax.axvline(zmax, color="grey", lw=0.8, ls=":")
        ax.set_xlim(-xl, xl)
        ax.set_ylim(0, yl)
        ax.set_title(f"{label} windows  ({res['n_windows']:,} windows, {res['n_fit']:,} in fit range)")
        ax.set_xlabel("z = log return / $\\sqrt{T}$")
        ax.set_ylabel("$\\sigma$ (annualised volatility)")
        ax.legend(loc="upper center", fontsize=8.5)
    fig.suptitle("BTC q-variance: volatility inside a window vs size of the move "
                 "(grey = individual windows, dotted = fit range)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_qvariance_panels.png"), dpi=150)
    plt.close(fig)


def fig_linearised(main):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (label, res) in zip(axes.ravel(), main.items()):
        b, fx, fr = res["bins"], res["fixed"], res["free"]
        u = (b["z"] - fr["z0"]) ** 2
        ax.errorbar(u, b["v"], yerr=b["se"], fmt="o", color="black", ms=4, capsize=2, label="bin averages")
        uu = np.linspace(0, u.max() * 1.05, 50)
        ax.plot(uu, fx["v0"] + THEORY_SLOPE * uu, color="tab:red", lw=2,
                label=f"theory: slope 0.5, $\\sigma_0^2$={fx['v0']:.3f}")
        ax.plot(uu, fr["v0"] + fr["a"] * uu, color="tab:blue", lw=2, ls="--",
                label=f"free fit: slope {fr['a']:.2f} $\\pm$ {fr['a_err']:.2f}")
        ax.set_title(f"{label} windows")
        ax.set_xlabel("$(z - z_0)^2$")
        ax.set_ylabel("$\\sigma^2$ (annualised variance)")
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("Linearised q-variance: theory predicts a straight line with slope 0.5", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_linearised.png"), dpi=150)
    plt.close(fig)


def fig_slope_vs_horizon(scan):
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(scan)
    for i, name in enumerate(names):
        d = scan[name].sort_values("minutes")
        d = d[np.isfinite(d["a"])]
        x = d["minutes"] * (1 + 0.025 * (i - 1.5))
        has_ci = d["boot_lo"].notna()
        lw = 2.4 if name == "Real BTC" else 1.4
        ax.plot(x, d["a"], "-o", color=COLORS[name], lw=lw, ms=5 if name == "Real BTC" else 4,
                label=name, zorder=5 if name == "Real BTC" else 3)
        ax.errorbar(x[has_ci], d["a"][has_ci],
                    yerr=[d["a"][has_ci] - d["boot_lo"][has_ci], d["boot_hi"][has_ci] - d["a"][has_ci]],
                    fmt="none", ecolor=COLORS[name], elinewidth=1.2, capsize=2, alpha=0.8)
    ax.axhline(THEORY_SLOPE, color="tab:red", ls="--", lw=1.5, label="Orrell's prediction (0.5)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log")
    ticks = [15, 60, 240, 1440, 7200, 43200]
    ax.set_xticks(ticks)
    ax.set_xticklabels([pretty_minutes(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("window length T")
    ax.set_ylabel("fitted slope $a$ in $\\sigma^2 = \\sigma_0^2 + a (z - z_0)^2$")
    ax.set_title("q-variance slope vs window length (|z| $\\leq$ 0.6; bars = 95% block-bootstrap CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_slope_vs_horizon.png"), dpi=150)
    plt.close(fig)


def fig_nulls(null_res, label):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, res in null_res.items():
        b = res["bins"]
        s = np.sqrt(b["v"])
        ax.errorbar(b["z"], s, yerr=b["se"] / (2 * s), fmt="-o", color=COLORS[name], ms=4, capsize=2,
                    lw=2 if name == "Real BTC" else 1.2,
                    label=f"{name}: slope a = {res['free']['a']:.2f}", zorder=5 if name == "Real BTC" else 3)
    ax.set_xlabel("z = log return / $\\sqrt{T}$")
    ax.set_ylabel("$\\sigma$ (annualised volatility)")
    ax.set_title(f"{label} windows: real BTC vs null models (bin averages)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_nulls.png"), dpi=150)
    plt.close(fig)


def fmt_ci(res):
    if np.isfinite(res["boot_lo"]):
        return f"{res['a']:5.3f} [{res['boot_lo']:5.3f}, {res['boot_hi']:5.3f}]"
    return f"{res['a']:5.3f}"


def main():
    global ZMAX, N_BOOT, BIN_MODE, DDOF, STEP, BLOCK_DAYS
    ap = argparse.ArgumentParser(description="q-variance test on BTC (version 2)")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap reps, coarser scan, skip robustness")
    ap.add_argument("--boot", type=int, default=None, help=f"bootstrap repetitions (default {N_BOOT})")
    ap.add_argument("--zmax", type=float, default=ZMAX, help=f"fit range |z| <= zmax (default {ZMAX})")
    ap.add_argument("--bins", choices=["quantile", "uniform"], default=BIN_MODE, help="bin type")
    ap.add_argument("--ddof", type=int, choices=[0, 1], default=DDOF, help="variance ddof inside windows")
    ap.add_argument("--block-days", type=float, default=BLOCK_DAYS, help="bootstrap block length (0 = iid)")
    ap.add_argument("--garch-dist", choices=["t", "normal"], default="t", help="GARCH innovations")
    ap.add_argument("--skip-nulls", action="store_true", help="skip the null models")
    ap.add_argument("--skip-robustness", action="store_true", help="skip the robustness tables")
    ap.add_argument("--show", action="store_true", help="also open the figures on screen")
    args = ap.parse_args()

    ZMAX, BIN_MODE, DDOF, BLOCK_DAYS = args.zmax, args.bins, args.ddof, args.block_days
    N_BOOT = args.boot if args.boot is not None else (60 if args.quick else N_BOOT)
    scan_points = 10 if args.quick else SCAN_POINTS
    skip_rob = args.skip_robustness or args.quick
    bin_kw = dict(zmax=ZMAX, mode=BIN_MODE)
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    style()

    print(f"[1/6] Loading data (STEP = {STEP} min)")
    r_series = get_returns(STEP)
    r = r_series.values
    r_clean = r[np.isfinite(r)]
    print(f"  {len(r):,} returns ({np.isnan(r).sum():,} missing because of outages), "
          f"{r_series.index[0]} -> {r_series.index[-1]}")

    datasets = {"Real BTC": r}
    if not args.skip_nulls:
        print("[2/6] Building null models")
        datasets.update(make_nulls(r_clean, args.garch_dist))
    else:
        print("[2/6] Null models skipped")

    main_m = {k: v // STEP for k, v in HORIZONS_MIN.items()}
    scan_m = np.unique(np.round(np.geomspace(SCAN_MIN // STEP, SCAN_MAX // STEP, scan_points)).astype(int))
    near_main = [m for m in scan_m if any(abs(np.log(m / h)) < 0.15 for h in main_m.values())]
    all_m = sorted((set(scan_m) - set(near_main)) | set(main_m.values()))
    all_m = [int(m) for m in all_m if m >= MIN_M]
    print(f"[3/6] Horizon scan: {len(all_m)} window lengths x {len(datasets)} datasets, "
          f"{N_BOOT} bootstrap reps each")
    rows, keep = [], {}
    for name, series in datasets.items():
        for m in all_m:
            want_arrays = m in main_m.values()
            res = analyse(series, m, STEP, n_boot=N_BOOT, keep_arrays=want_arrays, **bin_kw)
            if res is None:
                continue
            if want_arrays:
                keep[(name, m)] = res
            row = {k: v for k, v in res.items() if k not in ("z", "var", "bins", "free", "fixed")}
            row.update(dataset=name, step=STEP, period="full")
            rows.append(row)
        print(f"  {name:9s} done  ({time.time() - t0:.0f} s elapsed)")
    scan_df = pd.DataFrame(rows)
    scan = {name: scan_df[scan_df.dataset == name] for name in datasets}

    print("\n[4/6] MAIN RESULTS  (|z| <= %.2f, %s bins, %s)" % (ZMAX, BIN_MODE, "ddof=%d" % DDOF))
    hdr = (f"{'horizon':8s}{'windows':>9s}{'bins':>6s}   {'free slope a  [95% CI]':26s}{'sig0':>6s}{'chi2/dof':>9s}"
           f"   | fixed 0.5: {'sig0':>5s}{'z0':>7s}{'chi2/dof':>9s}{'R2':>9s}")
    for name in datasets:
        print(f"\n  --- {name} ---")
        print("  " + hdr)
        for label, m in main_m.items():
            res = keep.get((name, m))
            if res is None:
                print(f"  {label:8s} too few windows")
                continue
            print(f"  {label:8s}{res['n_fit']:9d}{res['n_bins']:6d}   {fmt_ci(res):26s}{res['sigma0_free']:6.2f}"
                  f"{res['chi2dof_free']:9.1f}   |            {res['sigma0_fixed']:5.2f}{res['z0_fixed']:7.3f}"
                  f"{res['chi2dof_fixed']:9.1f}{res['r2_fixed']:9.3f}")

    print("\n  Horizon scan: free slope a (95% CI) -- real data vs nulls")
    cols = list(datasets)
    print("  " + f"{'T':>6s}" + "".join(f"{c:>28s}" for c in cols))
    for m in all_m:
        line = f"  {pretty_minutes(m * STEP):>6s}"
        for c in cols:
            d = scan[c][scan[c].m == m]
            line += f"{fmt_ci(d.iloc[0]):>28s}" if len(d) else f"{'-':>28s}"
        print(line)

    robust_rows = []
    if not skip_rob:
        print("\n[5/6] ROBUSTNESS (real data, free slope a, no bootstrap)")
        periods = {"full": (None, None), "2017-09..2021-12": ("2017-09-01", "2021-12-31 23:59"),
                   "2022-01..2026-11": ("2022-01-01", "2026-11-30 23:59")}
        print(f"  {'step':>5s} {'period':18s}" + "".join(f"{k:>10s}" for k in HORIZONS_MIN))
        for step in (1, 5, 30):
            rs = r_series if step == STEP else get_returns(step)
            for pname, (a, b) in periods.items():
                sub = rs if a is None else rs.loc[a:b]
                vals = sub.values
                line = f"  {step:>3d}m  {pname:18s}"
                for label, minutes in HORIZONS_MIN.items():
                    m = minutes // step
                    res = analyse(vals, m, step, n_boot=0, **bin_kw) if m >= MIN_M else None
                    if res is None:
                        line += f"{'n/a':>10s}"
                        continue
                    line += f"{res['a']:10.3f}"
                    robust_rows.append(dict(dataset="Real BTC", step=step, period=pname,
                                            **{k: v for k, v in res.items()}))
                print(line)
        print("\n  Sensitivity to the fit range |z| <= zmax (free slope a, 5-min data, full period)")
        print(f"  {'zmax':>5s}" + "".join(f"{k:>10s}" for k in HORIZONS_MIN))
        for zm in (0.4, 0.6, 1.0, 1.5):
            line = f"  {zm:5.1f}"
            for label, minutes in HORIZONS_MIN.items():
                res = analyse(r, minutes // STEP, STEP, n_boot=0, zmax=zm, mode=BIN_MODE)
                line += f"{res['a']:10.3f}" if res else f"{'n/a':>10s}"
            print(line)
    else:
        print("\n[5/6] Robustness skipped")

    print("\n[6/6] Figures and results.csv")
    real_main = {label: keep[("Real BTC", m)] for label, m in main_m.items() if ("Real BTC", m) in keep}
    fig_panels(real_main, ZMAX)
    fig_linearised(real_main)
    fig_slope_vs_horizon(scan)
    if not args.skip_nulls:
        m_day = main_m["1 day"]
        fig_nulls({n: keep[(n, m_day)] for n in datasets if (n, m_day) in keep}, "1-day")
    out = pd.concat([scan_df, pd.DataFrame(robust_rows)], ignore_index=True)
    out = out.drop(columns=[c for c in ("z", "var", "bins", "free", "fixed") if c in out.columns])
    out.to_csv("results.csv", index=False)
    print(f"  saved figures to {OUT_DIR}/ and {len(out)} rows to results.csv")
    print(f"\nTotal runtime: {time.time() - t0:.0f} s")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
