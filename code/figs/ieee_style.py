"""Minimal IEEE-style matplotlib helpers used by the figure scripts.

Single-column width is 3.5 in and double-column width is 7.16 in, the usual
IEEE print measures at 8 pt body type.  ``save_fig`` writes a vector PDF and a
600 dpi PNG next to it.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73",
             "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]

WIDTH = {"single": 3.5, "double": 7.16, "1.5": 5.33}


def apply_ieee_style(lang="en", columns=1, base_font=8.0):
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_font,
        "axes.labelsize": base_font,
        "axes.titlesize": base_font,
        "xtick.labelsize": base_font - 1,
        "ytick.labelsize": base_font - 1,
        "legend.fontsize": base_font - 1,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def fig_ax(kind="single", height=2.5, nrows=1, ncols=1, **kw):
    width = WIDTH.get(kind, WIDTH["single"])
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    return fig, axes


def panel_label(ax, text, **kw):
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=matplotlib.rcParams["font.size"], fontweight="bold", **kw)


def save_fig(fig, path, dpi=600):
    root, _ = os.path.splitext(path)
    fig.savefig(root + ".pdf")
    fig.savefig(root + ".png", dpi=dpi)
    plt.close(fig)
    return root + ".pdf"
