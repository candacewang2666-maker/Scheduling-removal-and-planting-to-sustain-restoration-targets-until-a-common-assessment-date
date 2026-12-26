"""Shared physical dimensions, typography and export settings for the paper."""
from pathlib import Path
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INK = "#202B32"
SLATE = "#526777"
BLUE = "#246993"
TEAL = "#00796F"
ORANGE = "#BA501E"
GRID = "#DEE5E8"
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.8, "axes.labelpad": 4,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SLATE,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .62,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": .4, "legend.frameon": False,
    "legend.handletextpad": .5, "legend.borderaxespad": 0,
    "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "dejavusans",
})


def panel(ax, letter, title, *, offset=-.16, height=1.075):
    ax.text(offset, height, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="baseline")
    ax.text(0, height, title, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="baseline")


def export(fig, stem, *, preview=False):
    fig.canvas.draw()
    # Set FIGURE_QA_DIR and add the audit tools to PYTHONPATH for production checks.
    if os.environ.get("FIGURE_QA_DIR"):
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa = Path(os.environ["FIGURE_QA_DIR"])
        require_matplotlib_panel_alignment(
            fig, json_out=qa / f"{stem}.alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5,
            require_panel_labels=len(fig.axes) > 1, strict=True)
        fig.savefig(qa / f"{stem}.svg", facecolor="white")
        fig.savefig(qa / f"{stem}.png", dpi=600, facecolor="white")
    out = ROOT / "images"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", facecolor="white")
    if preview:
        fig.savefig(out / f"{stem}.png", dpi=400, facecolor="white")
    plt.close(fig)
