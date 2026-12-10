"""Shared matplotlib style for the report figures (print, vector PDF)."""
import matplotlib.pyplot as plt

C_H = "#257de0"   # healthy  (categorical slot 1, blue)
C_E = "#f47230"   # epileptic (categorical slot 2, orange)
C_3 = "#00b894"   # third series (aqua)
INK = "#191919"
INK2 = "#666666"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def savefig(fig, stem):
    fig.tight_layout()
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
