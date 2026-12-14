
import numpy as np
import pandas as pd
import qcommon as c

SER = c.ROOT / "seconds" / "data" / "series"
Y = c.SEC_PER_YEAR
TS = c.TS_SEC


def load_prices(day, source):
    if source == "book":
        s = pd.read_parquet(SER / f"book-{day}.parquet")
        P = s["mid"].ffill().values
        n = s["n_updates"].fillna(0).values
        sp = s["spread_mean"].values
    else:
        s = pd.read_parquet(SER / f"{source}-{day}.parquet")
        P = s["last"].ffill().values
        n = s["n"].values
        sp = np.full(len(P), np.nan)
    first = int(np.argmax(~np.isnan(P)))
    return P[first:], n[first:], sp[first:], first


def window_features(day, source="spot", Ts=TS):
    P, n, sp, first = load_prices(day, source)
    cents = np.round(P * 100).astype(np.int64)
    lp = np.log(P)
    r = np.diff(lp)
    dc = np.diff(cents)
    sg = np.sign(dc).astype(np.int8)
    trades = n[1:].astype(float)
    spread = sp[1:]
    sec_abs = first + 1 + np.arange(len(r))
    rows = []
    for T in Ts:
        k = len(r) // T
        b = r[: k * T].reshape(k, T)
        s = sg[: k * T].reshape(k, T)
        pc = np.stack([cents[i * T: i * T + T + 1] for i in range(k)])
        st = np.arange(k) * T
        x = b.sum(1)
        var = b.var(1, ddof=1) * Y
        z_raw = x / np.sqrt(T / Y)
        nm = (s != 0).sum(1)
        nup = (s > 0).sum(1)
        ndn = (s < 0).sum(1)
        ps = np.sort(pc, axis=1)
        nd = 1 + (np.diff(ps, axis=1) != 0).sum(1)
        pmin, pmax = ps[:, 0], ps[:, -1]
        net = pc[:, -1] - pc[:, 0]
        s2 = (b ** 2).sum(1)
        jump = (b ** 2).max(1) / np.where(s2 > 0, s2, np.nan)
        rev = np.zeros(k)
        for i in range(k):
            nz = s[i][s[i] != 0]
            rev[i] = (nz[1:] != nz[:-1]).mean() if len(nz) > 1 else np.nan
        mag = np.abs(dc[: k * T].reshape(k, T)).astype(float)
        mag[mag == 0] = np.nan
        with np.errstate(all="ignore"):
            med_move = np.nanmedian(mag, axis=1)
            max_move = np.nanmax(mag, axis=1)
        spr = np.nanmean(np.where(np.isfinite(spread[: k * T].reshape(k, T)), spread[: k * T].reshape(k, T), np.nan), axis=1)
        rows.append(pd.DataFrame(dict(
            day=day, source=source, T=T, start=sec_abs[st], z_raw=z_raw, var=var, s2=s2, jump_share=jump,
            n_moves=nm, n_up=nup, n_down=ndn, net_cents=net, n_distinct=nd, range_cents=pmax - pmin,
            rev_share=rev, med_move_cents=med_move, max_move_cents=max_move,
            trades=trades[: k * T].reshape(k, T).sum(1), fut_spread=spr, p0=pc[:, 0] / 100.0)))
    df = pd.concat(rows, ignore_index=True)
    df = df[np.isfinite(df["z_raw"]) & np.isfinite(df["var"])].reset_index(drop=True)
    df["hour"] = (df["start"] // 3600).astype(int)
    df["z"] = df["z_raw"] - df.groupby("T")["z_raw"].transform("mean")
    df["mu"] = df["z_raw"] - df["z"]
    return df


if __name__ == "__main__":
    import sys
    out = c.ROOT / "email_figs" / "round2" / "data"
    out.mkdir(exist_ok=True)
    for d in c.DAY_LIST:
        f = window_features(d, "spot")
        ref = c.second_windows(d)
        m = f.merge(ref[["T", "start", "z_raw", "var", "win_empty", "win_trades", "blk_empty", "win_zero"]], on=["T", "start"], suffixes=("", "_ref"))
        assert len(m) == len(f) == len(ref), (d, len(m), len(f), len(ref))
        print(d, len(f), "max|var-ref|/ref", float(np.max(np.abs(m["var"] - m["var_ref"]) / np.maximum(m["var_ref"], 1e-30))),
              "max|z-ref|", float(np.max(np.abs(m["z_raw"] - m["z_raw_ref"]))), flush=True)
        m.to_parquet(out / f"spot-{d}.parquet")
    for d in ["2023-10-12", "2023-11-21"]:
        for src in ["book", "um"]:
            f = window_features(d, src)
            ref = c.second_windows(d, source=src)
            m = f.merge(ref[["T", "start", "z_raw", "var", "win_empty", "win_trades", "blk_empty", "win_zero"]], on=["T", "start"], suffixes=("", "_ref"))
            assert len(m) == len(f) == len(ref), (d, src, len(m), len(f), len(ref))
            print(d, src, len(f), float(np.max(np.abs(m["var"] - m["var_ref"]) / np.maximum(m["var_ref"], 1e-30))), flush=True)
            m.to_parquet(out / f"{src}-{d}.parquet")
