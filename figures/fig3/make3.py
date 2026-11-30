"""Fig. 3: numerical validation (measured).

(a) error versus stiffness, direct solvers         (a') same, iterative / Krylov solvers
(b) wall time for one source versus D               (c) total wall time versus number of sources N_psi
Solid: relative error of the excited block; dashed: absolute full-state trace-norm error.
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

A = np.load(HERE / "fig3a_data.npz")
B = np.load(HERE / "fig3b_data.npz") if (HERE / "fig3b_data.npz").exists() else None
C = np.load(HERE / "fig3c_data.npz") if (HERE / "fig3c_data.npz").exists() else None
Pc = json.loads((HERE / "params3bc.json").read_text())

S = A["stiffness"]
FLOOR = 1e-17          # plotting floor for errors below double-precision resolution


def style(m):
    key = {"ours_gmres": "ours", "trace_row_gmres": "trace_row", "ours_solve": "ours",
           "ours_obs": "ours", "trace_row_sitepop": "trace_row", "trace_row_coh": "trace_row"}.get(m, m)
    return st.METHOD[key]


# LH2 under sunlight (Zerah Harush & Dubi 2023, Table 1): gamma_inj = 14 s^-1.
# ||A_ee|| is bounded below by the dephasing rate 10 ps^-1 = 1e13 s^-1 (-> 1.4e-12) and above by
# the energy spread of the single-exciton bands, ~1.3e4 cm^-1 ~ 5e15 s^-1 (-> ~3e-15).
# PROVISIONAL until ||A_ee|| is computed from the LH2 Hamiltonian (SI of that paper).
BAND = (3e-15, 1.4e-12)
VARIANT = {"trace_row_sitepop": dict(marker="s", mfc="white", ls=":"),
           "trace_row_coh": dict(marker="x", mfc=None, ls="-.")}


def err_panel(ax, methods, labels, lab, title):
    for m, lbl in zip(methods, labels):
        sty = style(m)
        var = VARIANT.get(m, {})
        rel = np.maximum(A[f"err_{m}"], FLOOR)
        med = np.nanmedian(rel, axis=0)
        if not var:
            q1, q3 = np.nanpercentile(rel, [25, 75], axis=0)
            ax.fill_between(S, q1, q3, color=sty["color"], alpha=0.18, lw=0)
            ab = np.maximum(A[f"abs_{m}"], FLOOR)
            ax.loglog(S, np.nanmedian(ab, axis=0), color=sty["color"], ls="--", lw=0.7, zorder=1)
        kw = dict(mfc=var["mfc"]) if var.get("mfc") else {}
        ax.loglog(S, med, color=sty["color"], marker=var.get("marker", sty["marker"]), ms=2.6,
                  lw=1.0 if not var else 0.8, ls=var.get("ls", "-"), label=lbl,
                  zorder=3 if m.startswith("ours") else 2, **kw)
    eps = np.finfo(float).eps
    ax.axvline(eps, color=st.OI["grey"], lw=0.6, ls=":", zorder=0)
    ax.text(eps * 1.6, 0.5, r"machine precision $\epsilon$", transform=ax.get_xaxis_transform(),
            rotation=90, ha="right", va="center", fontsize=5.5, color=st.OI["grey"])
    ax.set_xlim(S.max() * 1.5, S.min() / 1.5)          # stiffer to the right
    ax.set_ylim(FLOOR / 2, 30)
    ax.set_xlabel(r"injection rate / dynamics, $\gamma/\|A_{ee}\|$")
    ax.set_ylabel(r"error")
    ax.xaxis.set_major_locator(LogLocator(numticks=10))
    ax.xaxis.set_minor_locator(LogLocator(subs="auto", numticks=40))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(numticks=10))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, fontsize=7, pad=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.4,
              columnspacing=1.0)
    st.panel_label(ax, lab)


fig, axes = plt.subplots(2, 2, figsize=(st.DOUBLE, 6.2), gridspec_kw=dict(height_ratios=[1, 1]))

err_panel(axes[0, 0],
          ["ours", "trace_row", "null_svd", "eigs_si", "propagate", "eig"],
          ["rank-one (this work)", "trace-row, LU",
           "null space, SVD", "shift-invert eigensolver",
           r"propagation, $e^{\mathcal{L}t}$", "eigenvector, dense eig"],
          "a", "direct solvers")
err_panel(axes[0, 1],
          ["ours_gmres", "trace_row_gmres", "arpack_sm"],
          [r"rank-one, GMRES on $A_{ee}$", r"trace-row, GMRES on $\mathcal{L}$",
           "Krylov null space (ARPACK)"],
          r"a$'$", "iterative / Krylov solvers")


def fit_slope(x, y, n=4):
    ok = np.isfinite(y)
    x, y = x[ok][-n:], y[ok][-n:]
    if len(x) < 2:
        return np.nan
    return np.polyfit(np.log(x), np.log(y), 1)[0]


# (b) one source vs D
ax = axes[1, 0]
slopes = []
if B is None:
    fig.savefig(HERE / "fig3_preview_a.pdf"); raise SystemExit("only (a) rendered")
D = (B["N"] + 1) ** 2
for m, lbl, ls in [("ours", "rank-one, factor + solve", "-"),
                   ("ours_solve", "rank-one, each further source", ":"),
                   ("trace_row", "trace-row, sparse LU", "-"),
                   ("eigs_si", "shift-invert eigensolver", "-"),
                   ("null_svd", "null space, SVD", "-"),
                   ("propagate", "propagation, RK45", "-")]:
    sty = style(m)
    y = B[m]
    k = fit_slope(D, y)
    ax.loglog(D, y, color=sty["color"], marker=sty["marker"], ms=2.6, lw=1.0, ls=ls, label=lbl)
    slopes.append((lbl, k, sty["color"]))
ax.set_xlabel(r"Liouville-space dimension $D = (N+1)^2$")
ax.set_ylabel("wall time, one source (s)")
txt = r"fitted $\propto D^{k}$, largest 4 sizes:" + "".join(
    rf"\\ \textcolor[HTML]{{{c[1:]}}}{{$k = {k:.1f}$}}" for _, k, c in slopes)
ax.text(0.97, 0.04, r"\begin{tabular}{@{}r@{}}" + txt + r"\end{tabular}", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=6)
ax.yaxis.set_minor_formatter(NullFormatter())
st.panel_label(ax, "b")

# (c) many sources (N_psi) at D = 400
ax = axes[1, 1]
M = C["M"]
s = Pc["n_in"] ** 2
for m, lbl, ls in [("ours", "rank-one, full NESS", "-"),
                   ("trace_row", "trace-row, sparse LU", "-"),
                   ("eigs_si", "shift-invert eigensolver", "-"),
                   ("null_svd", "null space, SVD", "-"),
                   ("propagate", "propagation, RK45", "-")]:
    sty = style(m)
    ax.loglog(M, C[m], color=sty["color"], marker=sty["marker"], ms=2.2, lw=1.0, ls=ls, label=lbl)
ax.axvline(s, color=st.OI["grey"], lw=0.6, ls=":")
ax.text(s * 1.15, 0.17, rf"$N_\psi = n_{{\mathrm{{in}}}}^2 = {s}$", transform=ax.get_xaxis_transform(),
        color=st.OI["grey"], fontsize=6, va="bottom")
ax.set_xlabel(r"number of sources $N_\psi$")
ax.set_ylabel("total wall time (s)")
ax.text(0.97, 0.04, rf"$D = {(Pc['N_c'] + 1) ** 2}$", transform=ax.transAxes, ha="right")
ax.yaxis.set_minor_formatter(NullFormatter())
st.panel_label(ax, "c")

# one shared legend for (b) and (c): same methods, same styles
hb, lb = axes[1, 0].get_legend_handles_labels()
hc, lc = axes[1, 1].get_legend_handles_labels()
handles = [hb[0], hb[1], hb[2], hb[3], hb[4], hb[5]]
labels = ["rank-one (this work)", "rank-one, each further source (b)", lb[2], lb[3], lb[4], lb[5]]
fig.tight_layout(h_pad=0.6, w_pad=1.5, rect=(0, 0.05, 1, 0.955))
# shared line-style key for (a) and (a'), above both panels
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
key = [Line2D([], [], color="k", lw=1.0), Line2D([], [], color="k", lw=0.7, ls="--"),
       Patch(color=st.OI["grey"], alpha=0.3, lw=0)]
fig.legend(key, ["solid: relative error, excited block", "dashed: absolute error, full state",
                 "25--75\\% range, 20 networks"],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6,
           handlelength=2.6, frameon=False)
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005),
           columnspacing=1.4, handlelength=2.6)
fig.savefig(HERE / "fig3.pdf")
print("saved")
