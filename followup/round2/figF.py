
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import figlib as L
from analysis import R

LABEL = "Figure F."
Z = np.load("/workspace/qvariance/email_figs/figwork/work/followup/results/fig2_R.npz")
PANELS = [("Rd", "(a) BTC daily data\n(non-overlapping windows, $|z| \\leq 0.6$)"),
          ("Rsh", "(b) Control: daily returns shuffled\n(same method, $|z| \\leq 0.6$)"),
          ("Rg", "(c) Control: one simulated GARCH(1,1)-$t$ path\n(model fitted to BTC daily returns, $|z| \\leq 0.6$)"),
          ("Rds", "(d) BTC daily, each window scaled\nby its trailing 60-day variance ($z$ trimmed 1\u201399%)")]
rows = []
for k, t in PANELS:
    A = Z[k]
    m = np.nanmean(A, 0)
    rows.append(dict(panel=k, runs=A.shape[0], years=A.shape[1], run_points_total=int(np.isfinite(A).sum()), run_points_below_minus1=int((A < -1).sum()),
                     runs_with_any_below_minus1=int((A < -1).any(1).sum()), run_min=float(np.nanmin(A)), run_max=float(np.nanmax(A)),
                     avg_points_below_minus1=int((m < -1).sum()), avg_min=float(m.min()), avg_max=float(m.max()),
                     avg_years_below_minus1=",".join(str(i + 1) for i in np.where(m < -1)[0]), avg_first=float(m[0]), avg_last=float(m[-1])))
S = pd.DataFrame(rows).set_index("panel")
S.to_csv(R / "results" / "fig2_clipping.csv")
b, g = S.loc["Rsh"], S.loc["Rg"]
a, d = S.loc["Rd"], S.loc["Rds"]
caption = (
    "Same data as Figure 2 in the email, with every panel on the same vertical scale from -1 to 1. R^2 of the binned means of daily BTC data against the fixed q-variance curve as more years are included; "
    "it is measured against the curve with no fitted coefficient, so it can be negative. Each panel shows 20 random orders of the years (grey) and their average (blue). "
    f"Points below -1: panel (a) none (lowest single run {a.run_min:.2f}); panel (d) none (lowest {d.run_min:.2f}); "
    f"panel (b) {int(b.run_points_below_minus1)} of {int(b.run_points_total)} run points, in {int(b.runs_with_any_below_minus1)} of 20 runs, lowest {b.run_min:.2f}, and the average is below -1 from year {b.avg_years_below_minus1.split(',')[0]} to year 12 (reaching {b.avg_min:.2f}); "
    f"panel (c) {int(g.run_points_below_minus1)} of {int(g.run_points_total)} run points, in {int(g.runs_with_any_below_minus1)} of 20 runs, lowest {g.run_min:.2f}, and the average stays above -1 (lowest {g.avg_min:.2f}). "
    "Blue triangles on the lower edge mark years where the average is below -1."
)
W = 15.5
fig, cap_h = L.new_fig(W, 10.4, caption, LABEL)
axs = fig.subplots(2, 2).ravel()
for ax, (k, t) in zip(axs, PANELS):
    A = Z[k]
    x = np.arange(1, A.shape[1] + 1)
    for row in A:
        ax.plot(x, row, color="lightgrey", lw=1)
    m = np.nanmean(A, 0)
    ax.plot(x, m, color="tab:blue", lw=2.5)
    ax.axhline(0, color="k", lw=0.6, ls=":")
    below = m < -1
    if below.any():
        ax.plot(x[below], np.full(below.sum(), -0.97), "v", color="tab:blue", ms=8, clip_on=False)
    ax.set_ylim(-1, 1)
    ax.set_yticks(np.arange(-1, 1.01, 0.25))
    ax.set_xlim(1, A.shape[1])
    ax.set_xticks(range(1, A.shape[1] + 1))
    ax.set_xlabel("Number of years included")
    ax.set_ylabel("$R^2$ of binned means vs fixed q-variance curve")
    ax.set_title(t, fontsize=13)
fig.legend(handles=[Line2D([], [], color="lightgrey", lw=1.5, label="single run (20 runs, each a random order of the years)"), Line2D([], [], color="tab:blue", lw=2.5, label="average over the 20 runs"),
                    Line2D([], [], marker="v", ls="", color="tab:blue", ms=8, label="average below -1")], loc="upper center", ncol=3, frameon=False, fontsize=12)
L.finish(fig, cap_h, "F_convergence_common_scale", LABEL, caption, top=0.94)
print(S.T.to_string())
