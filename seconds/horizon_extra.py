import numpy as np
import pandas as pd
import main as M

rows = []
for step, Ts in [(1, [10, 20, 30, 40, 50, 60]), (1, [120, 300, 600]), (60, [300, 600, 900, 1800]), (60, [3600]), (300, [1800, 3600])]:
    M.TS = Ts
    for name, days in [("all", M.DAY_LIST), ("2017-21", [d for d in M.DAY_LIST if M.REGIME[d] == "2017-21"]), ("2022-26", [d for d in M.DAY_LIST if M.REGIME[d] == "2022-26"])]:
        for T in Ts:
            M.TS = [T]
            df = M.prepare(days, "spot_last", step, True, 0, True)
            r = M.analyse(df, "trim", 0)
            if r:
                rows.append(dict(step_s=step, T_s=T, group=name, n_windows=r["n_windows"], n_bins=r["n_bins"], a=r["a"], a_err=r["a_err"], chi2dof_fixed=r["chi2dof_fixed"]))
pd.DataFrame(rows).to_csv("horizon_extra.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string())
