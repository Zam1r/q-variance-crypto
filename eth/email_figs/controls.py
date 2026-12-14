import sys
sys.path.insert(0, "/workspace/qvariance/eth")
import numpy as np
import pandas as pd
import common as c
import convergence as cv
import compare_period as cp


def load_btc_full():
    d = pd.read_csv("/workspace/qvariance/data/btc_usd_yahoo_daily.csv", parse_dates=["date"]).set_index("date")
    p = d["adj_close"].dropna().sort_index()
    return p[p.index <= "2026-12-09"]


def unit(w, lower):
    w = w.copy()
    w["unit"] = w["start"].dt.year.clip(lower=lower)
    w["zs"] = w["z"] / np.sqrt(w["trail_var"])
    w["vs"] = w["var"] / w["trail_var"]
    return w


def full_r2(w, zr=0.6, scaled=False):
    z = w["zs"].values if scaled else w["z"].values
    v = w["vs"].values if scaled else w["var"].values
    b = c.qbins(z, v, zr, 20)
    return c.fit_fixed(b)["R2"]


def run(name, p, lower, seed0):
    dw = unit(c.daily_windows(p), lower)
    out = dict(data=cv.curve(dw, "unit", 0.6, np.random.default_rng(cv.SEED))[0])
    dws = dw.dropna(subset=["zs"])
    out["data_scaled"] = cv.curve(dws, "unit", "trim", np.random.default_rng(cv.SEED), scaled=True)[0]
    r = np.log(p).diff().dropna().values
    gp = c.fit_garch(r, "t")
    print(name, "garch", gp, flush=True)
    sh, ga, shf, gaf, shz, gaz = [], [], [], [], [], []
    for k in range(50):
        sw = unit(c.daily_windows(cv.shuffled_daily(p, np.random.default_rng(seed0 + k))), lower)
        sh.append(cv.curve(sw, "unit", 0.6, np.random.default_rng(cv.SEED))[0])
        shf.append(full_r2(sw))
        sim = c.simulate_garch(gp, len(r), np.random.default_rng(100 + k), "t")
        pg = pd.Series(np.exp(np.concatenate([[0], np.cumsum(sim)])) * p.iloc[0], index=p.index)
        gw = unit(c.daily_windows(pg), lower)
        ga.append(cv.curve(gw, "unit", 0.6, np.random.default_rng(cv.SEED))[0])
        gaf.append(full_r2(gw))
        sws = sw.dropna(subset=["zs"])
        shz.append(full_r2(sws, "trim", True))
        gws = gw.dropna(subset=["zs"])
        gaz.append(full_r2(gws, "trim", True))
        print(name, k, round(shf[-1], 3), round(gaf[-1], 3), flush=True)
    np.savez(f"src/controls_{name}.npz", data=out["data"], data_scaled=out["data_scaled"], sh=np.array(sh), ga=np.array(ga),
             sh_full=np.array(shf), ga_full=np.array(gaf), sh_scaled=np.array(shz), ga_scaled=np.array(gaz),
             data_full=full_r2(dw), data_scaled_full=full_r2(dws, "trim", True))


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "eth":
        run("eth", c.load_daily(), 2018, 500)
    else:
        run("btc_same", cp.load_btc(), 2018, 500)
