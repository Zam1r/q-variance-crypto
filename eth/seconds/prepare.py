import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
SER = Path("data/series")
SER.mkdir(parents=True, exist_ok=True)


def to_dt(ts):
    unit = "us" if ts.iloc[0] > 1e14 else "ms"
    return pd.to_datetime(ts, unit=unit), unit


def read_spot(day):
    df = pd.read_csv(RAW / f"spot-aggTrades-{day}.zip", header=None,
                     names=["id", "price", "qty", "first", "last", "ts", "maker", "best"],
                     usecols=["price", "qty", "ts", "maker"],
                     dtype={"price": float, "qty": float, "ts": np.int64})
    df["maker"] = df["maker"].astype(str).str.lower().eq("true")
    return df


def read_um(day):
    df = pd.read_csv(RAW / f"um-aggTrades-{day}.zip", usecols=["price", "quantity", "transact_time", "is_buyer_maker"])
    df = df.rename(columns={"quantity": "qty", "transact_time": "ts", "is_buyer_maker": "maker"})
    df["maker"] = df["maker"].astype(str).str.lower().eq("true")
    return df


def second_series(df, day):
    t, unit = to_dt(df["ts"])
    start = pd.Timestamp(day)
    sec = ((t - start).dt.total_seconds().astype(np.int64)).values
    keep = (sec >= 0) & (sec < 86400)
    df = df[keep].copy()
    df["sec"] = sec[keep]
    idx = pd.RangeIndex(86400)
    g = df.groupby("sec")
    out = pd.DataFrame(index=idx)
    out["last"] = g["price"].last()
    out["n"] = g["price"].size()
    out["vwap"] = (df["price"] * df["qty"]).groupby(df["sec"]).sum() / df["qty"].groupby(df["sec"]).sum()
    sells = df[df["maker"]].groupby("sec")["price"].last()
    buys = df[~df["maker"]].groupby("sec")["price"].last()
    out["bid_side"] = sells
    out["ask_side"] = buys
    out["n"] = out["n"].fillna(0).astype(int)
    meta = dict(unit=unit, n_rows=int(len(df)), n_dropped_outside_day=int((~keep).sum()),
                first_sec=int(df["sec"].min()), last_sec=int(df["sec"].max()),
                max_gap_s=int(np.diff(np.unique(df["sec"].values)).max()))
    return out, meta


def read_book(day):
    df = pd.read_csv(RAW / f"um-bookTicker-{day}.zip", usecols=["best_bid_price", "best_ask_price", "event_time"],
                     dtype={"best_bid_price": float, "best_ask_price": float, "event_time": np.int64})
    t, unit = to_dt(df["event_time"])
    start = pd.Timestamp(day)
    sec = ((t - start).dt.total_seconds().astype(np.int64)).values
    keep = (sec >= 0) & (sec < 86400)
    df = df[keep]
    mid = (df["best_bid_price"].values + df["best_ask_price"].values) / 2
    spread = df["best_ask_price"].values - df["best_bid_price"].values
    s = pd.DataFrame({"sec": sec[keep], "mid": mid, "spread": spread})
    g = s.groupby("sec")
    out = pd.DataFrame(index=pd.RangeIndex(86400))
    out["mid"] = g["mid"].last()
    out["spread_mean"] = g["spread"].mean()
    out["n_updates"] = g["mid"].size()
    return out, dict(unit=unit, n_rows=int(len(df)), median_spread=float(np.median(spread)),
                     max_gap_s=int(np.diff(np.unique(s["sec"].values)).max()))


if __name__ == "__main__":
    days = pd.read_csv("chosen_days.csv")["date"].tolist()
    meta = {}
    for d in days:
        out, m = second_series(read_spot(d), d)
        out.to_parquet(SER / f"spot-{d}.parquet")
        meta[f"spot-{d}"] = m
        print("spot", d, m, flush=True)
    for d in pd.read_csv("chosen_days.csv").query("year == 2023")["date"]:
        out, m = second_series(read_um(d), d)
        out.to_parquet(SER / f"um-{d}.parquet")
        meta[f"um-{d}"] = m
        print("um", d, m, flush=True)
        out, m = read_book(d)
        out.to_parquet(SER / f"book-{d}.parquet")
        meta[f"book-{d}"] = m
        print("book", d, m, flush=True)
    pd.Series(meta).to_json("data/series_meta.json", indent=1)
