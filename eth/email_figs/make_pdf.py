import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

SRC = {n: f"src/fig{n}.png" for n in [1, 2, 3, 4]}
CAP = {
    1: r"ETH variance $v$ against $z = x/\sqrt{T}$ for windows of 10 to 60 seconds on 2023-10-28 (top row) and 2023-08-22 (bottom row), using all windows of the spot last-trade price (left), only windows in 5-minute blocks with at most 10% of seconds without trades (middle), and the USDT-M futures bid-ask mid price (right). On both days the binned means (blue) of the trade price dip near $z = 0$. The low-trade filter keeps only 0.4% and 5.7% of windows on these two days, so its middle panels say little. With the mid price the dip near $z = 0$ is largely removed on 2023-10-28, where the $R^2$ of the fixed q-variance curve (red) goes from 0.950 to 0.987, but only partly on 2023-08-22 (0.606 to 0.835), where a spike in the binned means just right of $z = 0$ remains.",
    2: r"$R^2$ of the binned means of daily ETH data against the fixed q-variance curve as more calendar years are included (2018 to 2026, with November and December 2017 counted in 2018). As in the BTC figure, $R^2$ is measured against the fixed curve with no fitted coefficient, so it can be negative. (a) The average rises from about 0.06 with one year to 0.27 with all 9 years, much less than the 0.89 found for BTC over 12 years. (b) The ETH curve lies above the median of 50 series of shuffled returns, and 4% of them reach the ETH value with all years; it lies close to the upper part of the range of 50 simulated GARCH(1,1)-$t$ paths, and 38% of those paths reach or exceed the ETH value, so the daily ETH data is not clearly separated from GARCH. (c) Over the same dates, BTC rises to 0.74 with all 9 years, and 22% of BTC GARCH paths reach that value. (d) With each window scaled by its trailing 60-day variance, the ETH average ends at $-0.31$. Some single runs extend below the axes in (a) and (d).",
    3: r"ETH at the seconds scale: windows of 10 to 60 seconds on 8 UTC days, keeping only windows in 5-minute blocks with at most 10% of seconds without trades. (a) As days are added, the average $R^2$ against the fixed q-variance curve rises from 0.61 with one day to 0.97 with all 8 days; (b) after scaling each window by its trailing 30-minute variance it rises from 0.46 to 0.87. (c) Pooled over the 8 days, the binned means follow the fixed curve closely ($R^2$ = 0.967), but the free-fit quadratic coefficient is 0.61, above $1/2$. (d) Scaling each window by its own day's mean variance brings the coefficient to 0.44 ($R^2$ = 0.959). (e) Free-fit coefficients for each day and for the pooled data, with 95% block-bootstrap intervals; 2023-10-28 keeps only 74 windows after the filter, so no interval is shown for it.",
    4: r"(a) Free-fit quadratic coefficients for BTC and ETH with 95% block-bootstrap intervals. For ETH the daily coefficient is 0.38 unscaled and 0.29 after scaling by trailing volatility (BTC: 0.58 and 0.53). At 10 to 60 seconds, the unscaled pooled ETH data give 0.61 (BTC 0.79), falling to 0.44 when each window is scaled by its own day's mean variance (BTC 0.57) and to 0.38 when scaled by trailing 30-minute variance (BTC 0.43). As for BTC, pooling days steepens the seconds-scale coefficient and removing each day's level lowers it, but the ETH coefficients after scaling lie below $1/2$. (b) Toy model in which regimes that each obey q-variance exactly are pooled: the fitted coefficient rises above $1/2$ as $\sigma_0^2$ varies more across regimes. Dotted lines mark the spread of mean variance between the 8 days for each asset, where the curve gives about 0.82 for BTC and 0.69 for ETH. Running the toy model directly on each asset's 8 actual day variances gives 0.71 for BTC and 0.72 for ETH.",
}
PW, PH = 11.69, 8.27
DPI = 220


def wrapped(n):
    return textwrap.wrap(CAP[n], width=108, break_long_words=False)


def page(n):
    im = Image.open(SRC[n]).convert("RGB")
    bb = Image.eval(im.convert("L"), lambda p: 255 - p).getbbox()
    pad = 12
    bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))
    im = im.crop(bb)
    w, h = im.size
    lines = wrapped(n)
    cap_h = 0.35 + 0.25 * len(lines)
    fig = plt.figure(figsize=(PW, PH), dpi=DPI)
    avail_w = PW - 0.5
    avail_h = PH - cap_h - 0.25
    scale = min(avail_w / w, avail_h / h)
    dw, dh = w * scale, h * scale
    left = (PW - dw) / 2
    bottom = cap_h + (avail_h - dh) / 2 + 0.1
    ax = fig.add_axes([left / PW, bottom / PH, dw / PW, dh / PH])
    ax.imshow(im, interpolation="lanczos")
    ax.axis("off")
    top = cap_h - 0.12
    fig.text(0.035, top / PH, f"Figure {n}.", fontweight="bold", ha="left", va="top", fontsize=12.5)
    for i, ln in enumerate(lines):
        fig.text(0.118, (top - i * 0.25) / PH, ln, ha="left", va="top", fontsize=12.5)
    return fig


def main():
    out = ""
    with PdfPages(out + "ETH Figures.pdf") as pdf:
        for n in [1, 2, 3, 4]:
            fig = page(n)
            pdf.savefig(fig)
            fig.savefig(out + f"Fig {n}.pdf")
            fig.savefig(out + f"Fig {n}.png", dpi=110)
            plt.close(fig)
            print(n, len(wrapped(n)))


if __name__ == "__main__":
    main()
