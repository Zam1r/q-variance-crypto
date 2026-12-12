import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit, minimize
from scipy.signal import lfilter
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
SEC_PER_YEAR = 31_536_000
TS_SEC = [10, 20, 30, 40, 50, 60]
DAILY_T = 5 * (np.arange(26) + 1)
DAYS = pd.read_csv(ROOT / "seconds" / "chosen_days.csv")
DAY_LIST = DAYS["date"].tolist()
REGIME = dict(zip(DAYS["date"], DAYS["regime"]))
KIND = dict(zip(DAYS["date"], DAYS["kind"]))


def qmodel(z, s0, z0):
    return s0**2 + (z - z0) ** 2 / 2


def fmodel(z, c, a, z0):
    return c + a * (z - z0) ** 2


def zrange_mask(z, zr):
    if zr == "trim":
        lo, hi = np.percentile(z, [1, 99])
    else:
        lo, hi = -zr, zr
    return (z >= lo) & (z <= hi), (float(lo), float(hi))


def qbins(z, v, zr="trim", nb=20, min_count=10):
    m, rng = zrange_mask(z, zr)
    z, v = z[m], v[m]
    k = int(min(nb, len(z) // min_count))
    if k < 5:
        return None
    edges = np.quantile(z, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, k - 1)
    cnt = np.bincount(idx, minlength=k).astype(float)
    ok = cnt >= 2
    zs = np.bincount(idx, weights=z, minlength=k)
    vs = np.bincount(idx, weights=v, minlength=k)
    v2 = np.bincount(idx, weights=v**2, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        zm, vm = zs / cnt, vs / cnt
        sd = np.sqrt(np.maximum((v2 / cnt - vm**2) * cnt / (cnt - 1), 0))
    return dict(z=zm[ok], v=vm[ok], se=(sd / np.sqrt(cnt))[ok], n=cnt[ok], n_in=int(len(z)), rng=rng)


def r2(y, f):
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))


def fit_fixed(b):
    s_guess = float(np.sqrt(max(b["v"].min(), 1e-12)))
    span = float(np.ptp(b["z"]))
    try:
        p, _ = curve_fit(qmodel, b["z"], b["v"], p0=[s_guess, 0.0], bounds=([0, -span], [10 * s_guess + 1, span]), maxfev=20000)
    except (RuntimeError, ValueError):
        return dict(s0=np.nan, z0=np.nan, R2=np.nan)
    return dict(s0=float(p[0]), z0=float(p[1]), R2=r2(b["v"], qmodel(b["z"], *p)))


def fit_free(b, weighted=True):
    w = np.maximum(b["se"], 1e-15) if weighted else None
    try:
        p, cov = curve_fit(fmodel, b["z"], b["v"], p0=[b["v"].min(), 0.5, 0.0], sigma=w, maxfev=20000)
    except (RuntimeError, ValueError):
        return dict(a=np.nan, R2_free=np.nan)
    return dict(a=float(p[1]), R2_free=r2(b["v"], fmodel(b["z"], *p)))


def summarise(z, v, zr="trim", nb=20):
    b = qbins(np.asarray(z), np.asarray(v), zr, nb)
    if b is None:
        return None
    out = dict(n_points=int(len(z)), n_in_range=b["n_in"], z_lo=b["rng"][0], z_hi=b["rng"][1])
    out.update(fit_fixed(b))
    out.update(fit_free(b))
    return out


def block_boot(df, zr, groups, n_boot, seed, nb=20):
    rng = np.random.default_rng(seed)
    z, v = df["z"].values, df["var"].values
    blocks = [np.array(ix) for ix in df.groupby(groups).indices.values()]
    strata = df.groupby(groups).first().reset_index()
    a, s0, R = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        ix = np.concatenate([blocks[i] for i in pick])
        b = qbins(z[ix], v[ix], zr, nb)
        if b is None:
            continue
        ff = fit_free(b)
        fx = fit_fixed(b)
        a.append(ff["a"])
        s0.append(fx["s0"])
        R.append(fx["R2"])
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    return dict(a_ci=q(a), s0_ci=q(s0), R2_ci=q(R), n_boot=len(a))


def load_daily():
    d = pd.read_csv(ROOT / "daily_repro" / "data" / "btc_usd_yahoo_daily.csv", parse_dates=["date"]).set_index("date")
    return d["adj_close"].dropna().sort_index()


def daily_windows(p, horizons=DAILY_T, per_year=252, ddof=0, trail=60):
    r = np.log(p).diff().dropna()
    v = r.values
    idx = r.index
    r2c = np.concatenate([[0.0], np.cumsum(v**2)])
    rows = []
    for T in horizons:
        i = 0
        while i + T <= len(v):
            w = v[i:i + T]
            s2 = np.var(w, ddof=ddof) * per_year
            z = w.sum() / np.sqrt(T / per_year)
            tv = (r2c[i] - r2c[i - trail]) / trail * per_year if i >= trail else np.nan
            if s2 > 0:
                rows.append((int(T), idx[i], idx[i + T - 1], z, s2, tv))
            i += T
    df = pd.DataFrame(rows, columns=["T", "start", "end", "z_raw", "var", "trail_var"])
    df["z"] = df["z_raw"] - df.groupby("T")["z_raw"].transform("mean")
    return df


def second_windows(day, Ts=TS_SEC, block_s=300, trail_s=1800, source="spot"):
    if source == "book":
        s = pd.read_parquet(ROOT / "seconds" / "data" / "series" / f"book-{day}.parquet")
        P = s["mid"].ffill().values
        n = s["n_updates"].fillna(0).values
    else:
        s = pd.read_parquet(ROOT / "seconds" / "data" / "series" / f"{source}-{day}.parquet")
        P = s["last"].ffill().values
        n = s["n"].values
    first = int(np.argmax(~np.isnan(P)))
    P, n = P[first:], n[first:]
    r = np.diff(np.log(P))
    empty = (n[1:] == 0).astype(float)
    zero = (r == 0).astype(float)
    trades = n[1:].astype(float)
    sec_abs = first + 1 + np.arange(len(r))
    blk = sec_abs // block_s
    blk_empty = pd.Series(empty).groupby(blk).transform("mean").values
    blk_zero = pd.Series(zero).groupby(blk).transform("mean").values
    r2c = np.concatenate([[0.0], np.cumsum(r**2)])
    rows = []
    for T in Ts:
        m = int(T)
        k = len(r) // m
        b = r[: k * m].reshape(k, m)
        st = np.arange(k) * m
        x = b.sum(1)
        var = b.var(1, ddof=1) * SEC_PER_YEAR
        z = x / np.sqrt(T / SEC_PER_YEAR)
        es = empty[: k * m].reshape(k, m).mean(1)
        nt = trades[: k * m].reshape(k, m).sum(1)
        be = blk_empty[st]
        bz = blk_zero[st]
        wz = zero[: k * m].reshape(k, m).mean(1)
        tv = np.where(st >= trail_s, (r2c[st] - r2c[np.maximum(st - trail_s, 0)]) / trail_s * SEC_PER_YEAR, np.nan)
        rows.append(pd.DataFrame(dict(day=day, T=T, start=sec_abs[st], z_raw=z, var=var, win_empty=es, win_trades=nt, blk_empty=be, win_zero=wz, blk_zero=bz, trail_var=tv)))
    df = pd.concat(rows, ignore_index=True)
    df = df[np.isfinite(df["z_raw"]) & np.isfinite(df["var"])]
    return df.reset_index(drop=True)


def demean(df, keys):
    df = df.copy()
    df["z"] = df["z_raw"] - df.groupby(keys)["z_raw"].transform("mean")
    return df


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
