# Round 2: the z = 0 vertical line and the parabolas (reply to D. Orrell, 14 Dec 2026)

Definitions (as in the repo): window of T one-second returns r_i = log P_i - log P_(i-1) on the 1 s last-trade grid, T = 10..60 in steps of 10, non-overlapping.
x = sum r_i, z_raw = x / sqrt(T/Y), v = Y * var(r, ddof=1), Y = 31,536,000. Plotted z = z_raw minus its mean per T.
So v = Y (S2 - x^2/T)/(T-1) with S2 = sum r_i^2.

Derivation. If the window's prices take only two values, every non-zero return is +d or -d with d = log(Pb/Pa) and they alternate in sign. With n non-zero returns the net count is k = 0 (n even) or +-1 (n odd):
- k = 0: z = 0 and v = Y n d^2/(T-1). This is the vertical line (v grows in steps of Y d^2/(T-1)).
- k = +-1: z^2 = Y d^2/T and v = (nT-1)/(T-1) z^2. One parabola through the origin per (n, T); n = 1 (a single jump) gives v = z^2 exactly.
- Any window with n non-zero returns obeys v >= (T-n)/(n(T-1)) z^2 (Cauchy-Schwarz), with equality for equal same-sign steps.
- Check on all 8 days: every two-price window has k in {0, 1}, and every two-price odd-n window lies on its predicted curve (max relative error below 1e-15).
  Only 0 to 2 windows per day with 3+ prices fall within 1e-9 of a curve.

Files
- figures/A..F (PNG and PDF), Round2_Figures.pdf (all six pages)
- results/*.csv (filter_fits, window_categories, line_characterisation, bounce_aggressor, futures_spread, share_by_day, share_spot_vs_futures, fig2_clipping)
- scripts: features.py, trades.py, analysis.py, characterise.py, figA..figF.py, build.py (qcommon.py is a copy of followup/common.py)
- data/ holds per-window feature tables (spot, futures last trade, futures mid)
