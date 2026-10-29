"""House style for every data panel; matches the TikZ preamble in figures/tikz_preamble.tex.

Fonts: Helvetica (TeX Gyre Heros / URW phv) + sansmath, rendered through LaTeX so that
matplotlib and TikZ panels use identical glyphs. Sizes are for final print size.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# JCTC final widths (inches)
SINGLE = 3.25
DOUBLE = 7.0
TOC = (3.25, 1.75)

# Okabe-Ito, colorblind-safe
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", vermillion="#D55E00", purple="#CC79A7",
          grey="#7F7F7F")

# one color + marker per method, used identically in every figure
METHOD = {
    "ours":       dict(color=OI["vermillion"], marker="o", label="rank-one (this work)"),
    "trace_row":  dict(color=OI["blue"],       marker="s", label="trace-row replacement"),
    "null_svd":   dict(color=OI["green"],      marker="^", label="null space (SVD)"),
    "eig":        dict(color=OI["purple"],     marker="v", label="eigenvector"),
    "propagate":  dict(color=OI["orange"],     marker="D", label="time propagation"),
    "eigs_si":    dict(color=OI["sky"],        marker="<", label="shift-invert eigensolver"),
    "arpack_sm":  dict(color=OI["green"],      marker="^", label="Krylov null space (ARPACK)"),
    "reference":  dict(color=OI["black"],      marker="",  label="50-digit reference"),
}

PREAMBLE = (r"\usepackage[T1]{fontenc}\usepackage[scaled=0.95]{helvet}"
            r"\renewcommand{\familydefault}{\sfdefault}"
            r"\usepackage{amsmath}\usepackage{sansmath}\sansmath"
            r"\usepackage{bm}\usepackage{xcolor}")

RC = {
    "text.usetex": True,
    "text.latex.preamble": PREAMBLE,
    "font.family": "sans-serif",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "axes.spines.top": True, "axes.spines.right": True,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
    "pdf.fonttype": 42,
    "figure.dpi": 150,
}


def setup():
    """Render through pdflatex (pgf backend): same fonts as TikZ, no cm-super dependency."""
    mpl.use("pgf")
    mpl.rcParams.update(RC)
    mpl.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                         "pgf.preamble": PREAMBLE})


def panel_label(ax, s, x=-0.02, y=1.0, **kw):
    """Bold panel label (a), (b), ... in the upper-left corner, outside the axes box."""
    ax.text(x, y, rf"\textbf{{({s})}}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, **kw)
