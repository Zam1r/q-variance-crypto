
import textwrap
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

OUT = Path("/workspace/qvariance/email_figs/round2")
plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})
PAGES = []
LINE_H = 0.24


def cwidth(W, label):
    return int((W - 0.4 - 0.1 * len(label) - 0.3) / 0.083)


def wrap_caption(caption, W, label):
    return textwrap.wrap(caption, width=cwidth(W, label), break_long_words=False)


def new_fig(W, h_plot, caption, label):
    n = len(wrap_caption(caption, W, label))
    cap_h = 0.3 + LINE_H * n
    fig = plt.figure(figsize=(W, h_plot + cap_h))
    return fig, cap_h


def finish(fig, cap_h, name, label, caption, top=0.97):
    W, H = fig.get_size_inches()
    lines = wrap_caption(caption, W, label)
    fig.tight_layout(rect=(0, cap_h / H, 1, top))
    fig.text(0.2 / W, (cap_h - 0.12) / H, label, fontweight="bold", ha="left", va="top", fontsize=11.5)
    ind = (0.2 + 0.1 * len(label) + 0.1) / W
    for i, ln in enumerate(lines):
        fig.text(ind, (cap_h - 0.12 - i * LINE_H) / H, ln, ha="left", va="top", fontsize=11)
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=150)
    fig.savefig(OUT / "figures" / f"{name}.pdf")
    PAGES.append(fig)


def combined(path):
    with PdfPages(path) as pdf:
        for f in PAGES:
            pdf.savefig(f)
