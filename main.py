import os
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

DATA_FILE = "btc_1m.parquet"
BASE_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/"
START, END = "2017-09", "2026-11"
STEP = 5                                   # minutes per return
PER_YEAR = 365 * 24 * 60 // STEP           # returns per year (BTC trades 24/7)


# ---------- 1. Data ----------
def load_month(year, month):
    name = f"BTCUSDT-1m-{year}-{month:02d}.zip"
    if not os.path.exists(name):
        response = requests.get(BASE_URL + name)
        response.raise_for_status()
        with open(name, "wb") as f:
            f.write(response.content)
    df = pd.read_csv(name, header=None, usecols=[0, 4], names=["time", "close"])
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    unit = "us" if df["time"].iloc[0] > 1e14 else "ms"   # Binance switched to microseconds in 2025
    df["time"] = pd.to_datetime(df["time"], unit=unit)
    return df


def build_dataset():
    frames = []
    for p in pd.period_range(START, END, freq="M"):
        print("loading", p)
        frames.append(load_month(p.year, p.month))
    btc = pd.concat(frames, ignore_index=True).sort_values("time")
    btc = btc.drop_duplicates("time")
    btc.to_parquet(DATA_FILE)
    return btc


def get_returns():
    btc = pd.read_parquet(DATA_FILE) if os.path.exists(DATA_FILE) else build_dataset()
    t = btc["time"]
    if not pd.api.types.is_datetime64_any_dtype(t):
        t = pd.to_numeric(t)
        t = np.where(t > 1e14, t // 1000, t)   # 2025+ rows are microseconds, convert to ms
        btc["time"] = pd.to_datetime(t, unit="ms")
    btc = btc.sort_values("time").drop_duplicates("time")
    close = btc.set_index("time")["close"]
    close = close.resample(f"{STEP}min").last().dropna()
    return np.log(close).diff().dropna().values


# ---------- 2. Q-variance ----------
def qvariance(r, m, edges=np.linspace(-1, 1, 21), min_count=10):
    n = len(r) // m
    blocks = r[:n * m].reshape(n, m)
    x = blocks.sum(axis=1)
    var = blocks.var(axis=1) * PER_YEAR
    T = m / PER_YEAR
    z = x / np.sqrt(T)
    z = z - z.mean()
    windows = pd.DataFrame({"z": z, "var": var})

    windows["bin"] = pd.cut(windows["z"], edges)
    bins = windows.groupby("bin", observed=True).agg(
        z=("z", "mean"), var=("var", "mean"),
        sd=("var", "std"), N=("var", "size"))
    bins = bins[bins["N"] >= min_count].copy()
    bins["se"] = bins["sd"] / np.sqrt(bins["N"])
    return windows, bins


def fit(bins):
    slope, intercept = np.polyfit(bins["z"] ** 2, bins["var"], 1)
    r2 = np.corrcoef(bins["z"] ** 2, bins["var"])[0, 1] ** 2
    return slope, intercept, r2


def plot(windows, bins, intercept, title):
    zz = np.linspace(-1, 1, 200)
    plt.figure()
    plt.scatter(windows["z"], windows["var"], s=2, alpha=0.2, label="windows")
    plt.errorbar(bins["z"], bins["var"], yerr=bins["se"], fmt="o", label="bin averages")
    plt.plot(zz, intercept + zz ** 2 / 2, label="q-variance prediction")
    plt.ylim(0, 3 * bins["var"].max())
    plt.xlabel("z"); plt.ylabel("annualised variance"); plt.title(title)
    plt.legend()
    plt.savefig(f"qvar_{title.replace(' ', '_')}.png", dpi=150)


# ---------- 3. Run ----------
if __name__ == "__main__":
    r = get_returns()
    horizons = {"1 hour": 12, "4 hours": 48, "1 day": 288, "5 days": 288 * 5}

    for label, m in horizons.items():
        windows, bins = qvariance(r, m)
        if len(bins) < 3:
            print(f"{label:>8}: too few windows to fit, skipping")
            continue
        slope, intercept, r2 = fit(bins)
        print(f"{label:>8}: windows={len(windows):6d}  slope={slope:.3f} (theory 0.5)  "
              f"sigma0={np.sqrt(max(intercept, 0)):.3f}  R2={r2:.3f}")
        plot(windows, bins, intercept, label)

    plt.show()
