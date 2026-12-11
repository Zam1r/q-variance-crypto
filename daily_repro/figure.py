import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from main import HORIZONS, load, windows, fit_all, heat, vs_digitised, bins_uniform, model

p = load("data/btc_usd_yahoo_daily.csv", "2015-07-01", "2025-07-01")
rc = pd.read_csv("digitised_red.csv")
bc = pd.read_csv("digitised_black.csv")
summary = {}
for hname, hz in HORIZONS.items():
    for py in [252.0, 365.0]:
        df = windows(p, hz, py, 0)
        d, _ = vs_digitised(df, py)
        f = fit_all(df, 0.6)
        summary[f"{hname} | {int(py)}"] = {**d, "sigma0": f["sigma0_free_z0"], "z0": f["z0"]}
        print(hname, int(py), {k: round(v, 4) for k, v in d.items()}, round(f["sigma0_free_z0"], 3), round(f["z0"], 3))
json.dump(summary, open("vs_digitised.json", "w"), indent=1)

df = windows(p, HORIZONS["T=5..130 step 5 (challenge)"], 252.0, 0)
f = fit_all(df, 0.6)
d, (c, ms, mv) = vs_digitised(df, 252.0)
fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
heat(ax[0], df, "BTC-USD daily, 2015-07..2025-07, T=5..130 days\n(this reproduction, 252-day annualisation)", f["sigma0_free_z0"], f["z0"])
ax[0].set_ylim(0, 1)
ax[1].plot(bc["z"], bc["vol"], "k-", lw=2.5, label="Orrell: binned black line (digitised)")
ax[1].plot(rc["z"], rc["vol"], "r-", lw=3, label="Orrell: red curve (sigma0=0.430, z0=0.020)")
ax[1].plot(c, mv, color="tab:blue", lw=2.5, label="this reproduction: binned vol (sqrt mean var)")
zz = np.linspace(-1, 1, 400)
ax[1].plot(zz, np.sqrt(model(zz, f["sigma0_free_z0"], f["z0"])), "--", color="tab:orange", lw=2.5, label=f"this reproduction fit (sigma0={f['sigma0_free_z0']:.3f}, z0={f['z0']:.3f})")
ax[1].set_xlim(-1, 1)
ax[1].set_ylim(0, 1)
ax[1].set_xlabel("z")
ax[1].set_ylabel("volatility")
ax[1].set_title("Overlay on curves digitised from Orrell's BTC figure\n(Wilmott, July 2025, p.38)")
ax[1].legend(fontsize=8, loc="upper center")
cc, m, _, n = bins_uniform(df, 0.6)
ax[2].plot(cc, m, "ko", ms=4, label="binned mean variance (60 bins, |z|<=0.6)")
zf = np.linspace(-0.6, 0.6, 300)
ax[2].plot(zf, f["sigma0_free_z0"] ** 2 + (zf - f["z0"]) ** 2 / 2, "r-", lw=2.5, label=f"fixed 0.5: sigma0={f['sigma0_free_z0']:.3f}, R2={f['R2_fixed_half']:.2f}")
ax[2].plot(zf, f["free_sigma0"] ** 2 + f["free_slope_a"] * (zf - f["free_z0"]) ** 2, "b--", lw=2, label=f"free slope a={f['free_slope_a']:.2f}")
ax[2].set_xlabel("z")
ax[2].set_ylabel("variance")
ax[2].set_title("Challenge-style fit (variance, |z|<=0.6)")
ax[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/btc_daily_repro.png", dpi=130)
