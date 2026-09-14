"""figs/style.py — Paleta e rcParams compartilhados por todas as figuras."""
import matplotlib as mpl

NAVY = "#003366"
GOLD = "#C9A227"
GRAY = "#4A4A4A"
GOLD_LIGHT = "#F4E5B0"

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": GRAY,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

SAVE_KW = dict(bbox_inches="tight", pad_inches=0.05)
