
import numpy as np
import pandas as pd
import qcommon as c

RAW = c.ROOT / "seconds" / "data" / "raw"
OUT = c.ROOT / "email_figs" / "round2" / "data"


def read_spot(day):
    df = pd.read_csv(RAW / f"spot-aggTrades-{day}.zip", header=None,
                     names=["id", "price", "qty", "first", "last", "ts", "maker", "best"],
                     usecols=["price", "qty", "ts", "maker"],
                     dtype={"price": float, "qty": float, "ts": np.int64})
    df["maker"] = df["maker"].astype(str).str.lower().eq("true")
    unit = "us" if df["ts"].iloc[0] > 1e14 else "ms"
    t = pd.to_datetime(df["ts"], unit=unit)
    df["sec"] = ((t - pd.Timestamp(day)).dt.total_seconds()).astype(np.int64)
    df = df[(df["sec"] >= 0) & (df["sec"] < 86400)].sort_values("ts", kind="stable").reset_index(drop=True)
    return df


def per_window(df, feats, first_sec):
    price = np.round(df["price"].values * 100).astype(np.int64)
    sell = df["maker"].values
    sec = df["sec"].values
    dp = np.diff(price, prepend=price[0])
    sg = np.sign(dp)
    out = []
    pooled = dict(lo_sell=0, lo_n=0, hi_buy=0, hi_n=0, base_lo_sell=0, base_lo_n=0, n_windows=0, flips=0, pairs=0)
    for T in sorted(feats["T"].unique()):
        f = feats[feats["T"] == T]
        k = int(f["start"].max() - f["start"].min()) // T + 1
        t0 = first_sec + 1
        wid = (sec - t0) // T
        ok = (wid >= 0) & (wid < k)
        w = wid[ok]
        p = price[ok]
        s = sell[ok]
        ntr = np.bincount(w, minlength=k)
        ch = (dp[ok] != 0)
        nch = np.bincount(w[ch], minlength=k)
        idx = np.nonzero(ch)[0]
        wc, sc = w[idx], sg[ok][idx]
        same = (wc[1:] == wc[:-1])
        rev = same & (sc[1:] != sc[:-1])
        npair = np.bincount(wc[1:][same], minlength=k)
        nrev = np.bincount(wc[1:][rev], minlength=k)
        order = np.lexsort((p, w))
        wo, po = w[order], p[order]
        first_in = np.ones(len(wo), bool)
        first_in[1:] = (wo[1:] != wo[:-1]) | (po[1:] != po[:-1])
        nd = np.bincount(wo[first_in], minlength=k)
        pmin = np.full(k, np.iinfo(np.int64).max)
        pmax = np.full(k, -1)
        np.minimum.at(pmin, w, p)
        np.maximum.at(pmax, w, p)
        two = nd == 2
        at_lo = two[w] & (p == pmin[w])
        at_hi = two[w] & (p == pmax[w])
        pooled["lo_n"] += int(at_lo.sum())
        pooled["lo_sell"] += int((s & at_lo).sum())
        pooled["hi_n"] += int(at_hi.sum())
        pooled["hi_buy"] += int((~s & at_hi).sum())
        pooled["n_windows"] += int(two.sum())
        win = pd.DataFrame(dict(T=T, start=t0 + np.arange(k) * T, tr_n=ntr, tr_changes=nch, tr_pairs=npair, tr_revs=nrev, tr_distinct=nd))
        out.append(win)
    return pd.concat(out, ignore_index=True), pooled


if __name__ == "__main__":
    pooled_rows = []
    for d in c.DAY_LIST:
        df = read_spot(d)
        feats = pd.read_parquet(OUT / f"spot-{d}.parquet")
        series = pd.read_parquet(c.ROOT / "seconds" / "data" / "series" / f"spot-{d}.parquet")
        first = int(np.argmax(series["last"].notna().values))
        tw, pooled = per_window(df, feats, first)
        tw.to_parquet(OUT / f"trades-{d}.parquet")
        m = feats.merge(tw, on=["T", "start"], how="left")
        sell_share = float(df["maker"].mean())
        pooled.update(day=d, n_trades=len(df), sell_share=sell_share, median_trade_gap_ms=float(np.median(np.diff(df["ts"].values))) if df["ts"].iloc[0] < 1e14 else float(np.median(np.diff(df["ts"].values)) / 1000))
        pooled_rows.append(pooled)
        print(d, len(df), pooled, flush=True)
    pd.DataFrame(pooled_rows).to_csv(c.ROOT / "email_figs" / "round2" / "results" / "bounce_aggressor.csv", index=False)
