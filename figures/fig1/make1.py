"""Fig. 1: theoretical operation count of four NESS methods.

(a) dense, versus number of sources M     (b) sparse, versus M
(c) dense, versus Liouville dimension D   (d) sparse, versus D

Model (flops; D = (N+1)^2, s = n_in^2 = dimension of the source space):
  rank-one (ours) : factor once, then min(M, s) solves; every further source is a
                    linear combination of the s stored solutions (2 s D flops each).
  trace-row       : one LU factorization + solve per source (matrix depends on rho0).
  null space      : dense eigen/SVD per source, or q_null sparse Krylov matvecs per source.
  Runge-Kutta     : q_RK right-hand-side evaluations (matvecs) per source.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
import rankone.style as st  # noqa: E402

st.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

P = json.loads((HERE / "params.json").read_text())
q_RK = 1 + P["RK"]["evals_per_step"] * P["RK"]["N_steps"] + P["RK"]["evals_per_reject"] * P["RK"]["N_rejected"]
n_in = P["n_in"]


def n_in_eff(D):
    N = np.sqrt(D) - 1
    return np.minimum(n_in, N)


def costs(M, D, kind):
    """Return dict method -> flops for arrays M, D (broadcast)."""
    M = np.asarray(M, float)
    D = np.asarray(D, float)
    s = n_in_eff(D) ** 2
    n_solve = np.minimum(M, s)
    n_extra = np.maximum(M - s, 0)
    K = P["K_obs"]
    n_adj = np.minimum(M, K + 1)
    if kind == "dense":
        c_LU, c_null = P["dense"]["c_LU"], P["dense"]["c_null"]
        solve = 2 * D ** 2
        return {
            # beyond s sources: recombine s stored solutions, or solve, whichever is cheaper
            "ours": c_LU * D ** 3 + n_solve * solve + n_extra * np.minimum(2 * s * D, solve),
            "ours_obs": c_LU * D ** 3 + n_adj * solve + M * 2 * s * (K + 1),
            "trace_row": M * (c_LU * D ** 3 + solve),
            "null_svd": M * c_null * D ** 3,
            "propagate": M * q_RK * 2 * D ** 2,
        }
    sp = P["sparse"]
    z = sp["nnz_per_row"] * D
    F = D ** sp["alpha_factorization"]
    S = 2 * sp["fill_ratio"] * z
    return {
        "ours": F + n_solve * S + n_extra * np.minimum(2 * s * D, S),
        "ours_obs": F + n_adj * S + M * 2 * s * (K + 1),
        "trace_row": M * (F + S),
        "null_svd": M * sp["q_null"] * 2 * z,
        "propagate": M * q_RK * 2 * z,
    }


LABEL = {"ours": "rank-one (this work)",
         "ours_obs": rf"rank-one, $K = {P['K_obs']}$ observables only", "trace_row": "trace-row replacement",
         "null_svd": "null space", "propagate": "Runge--Kutta propagation"}
ORDER = ["ours", "trace_row", "null_svd", "propagate"]

M = np.logspace(np.log10(P["M_range"][0]), np.log10(P["M_range"][1]), 400)
D = np.logspace(np.log10(P["D_range"][0]), np.log10(P["D_range"][1]), 400)
Df, Mf = P["D_fixed"], P["M_fixed"]

panels = [
    ("a", "dense", "M", rf"dense, $D = {Df}$"),
    ("b", "sparse", "M", rf"sparse, $D = {Df}$"),
    ("c", "dense", "D", rf"dense, $N_\psi = {Mf}$"),
    ("d", "sparse", "D", rf"sparse, $N_\psi = {Mf}$"),
]

fig, axes = plt.subplots(2, 2, figsize=(st.DOUBLE, 4.3))
data = {}
for ax, (lab, kind, var, title) in zip(axes.ravel(), panels):
    x = M if var == "M" else D
    c = costs(M, Df, kind) if var == "M" else costs(Mf, D, kind)
    for m in ORDER:
        sty = st.METHOD["ours" if m == "ours_obs" else m]
        mine = m.startswith("ours")
        ax.loglog(x, c[m], color=sty["color"], lw=1.3 if mine else 1.0,
                  ls="--" if m == "ours_obs" else "-", label=LABEL[m], zorder=3 if mine else 2)
        data[f"{lab}_{m}"] = c[m]
    data[f"{lab}_x"] = x
    if var == "M":
        s = n_in ** 2
        ax.axvline(s, color=st.OI["grey"], lw=0.6, ls=":", zorder=1)
        ax.text(s * 1.15, 0.80, rf"$N_\psi = n_{{\mathrm{{in}}}}^2 = {s}$", transform=ax.get_xaxis_transform(),
                color=st.OI["grey"], fontsize=6, va="top")
        ax.set_xlabel(r"number of sources $N_\psi$")
    else:
        ax.set_xlabel(r"Liouville-space dimension $D = (N+1)^2$")
    ax.set_ylabel("operation count (flops)")
    ax.text(0.04, 0.95, title, transform=ax.transAxes, ha="left", va="top")
    ax.xaxis.set_minor_locator(LogLocator(subs="auto", numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(subs="auto", numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(x[0], x[-1])
    st.panel_label(ax, lab)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.035), columnspacing=1.6)
fig.tight_layout(h_pad=1.0, w_pad=1.6)
fig.savefig(HERE / "fig1.pdf")
np.savez(HERE / "fig1_data.npz", **data)

# numbers quoted in the caption / text
for kind in ("dense", "sparse"):
    c = costs(np.array([1.0, n_in ** 2, 1e4]), Df, kind)
    print(kind, "speedup vs trace-row at M=1, n_in^2, 1e4: full",
          np.round(c["trace_row"] / c["ours"], 2), " obs", np.round(c["trace_row"] / c["ours_obs"], 1))
