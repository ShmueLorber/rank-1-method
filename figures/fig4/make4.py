"""Fig. 4: training a quantum classification network (QCN; Lorber et al., PR Applied 2024),
overlap classification (Example I, 2-4-2 network, N_TS = 40, 1000 validation states).

(a) training cost versus wall time      (b) validation accuracy versus wall time
(c) wall time of one training step (cost over all N_TS states) versus network size, 2-M-2
Old route: null space (dense SVD) of the full Liouvillian for every training state, as in the
published QCN code (H built once per candidate). New route: rank-one, one LU per candidate H.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
import rankone.style as st  # noqa: E402

st.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from fig4lib import Net, overlap_dataset, accuracy  # noqa: E402

R = HERE / "results"
old, new, adam = (np.load(R / f"overlap_{m}.npz") for m in ("pso_old", "pso_new", "adam"))
SW = np.load(R / "size_sweep.npz")
Xtr, ytr, Xva, yva = overlap_dataset()
net = Net(2, 4, 2)

# identical trajectories: every particle's cost, every iteration
dmax = np.abs(old["costs"] - new["costs"]).max()
assert np.array_equal(old["pos"], new["pos"]), "PSO trajectories differ"


def acc_curve(run, n=40):
    it = np.unique(np.geomspace(1, len(run["t"]), n).astype(int)) - 1
    return run["t"][it], np.array([accuracy(net.pops_new(run["pos"][i], Xva), yva) for i in it])


OURS, NULL = st.METHOD["ours"], st.METHOD["null_svd"]
curves = [  # (run, label, color, ls, marker)
    (old, "PSO, null space (published route)", NULL["color"], "-", None),
    (new, "PSO, rank-one", OURS["color"], "--", None),
    (adam, "gradient (Adam), rank-one + adjoint", OURS["color"], "-", None),
]

fig, axes = plt.subplots(1, 3, figsize=(st.DOUBLE, 2.35))

# (a) cost vs wall time
ax = axes[0]
for run, lbl, c, ls, mk in curves:
    ax.semilogx(run["t"], run["best"], color=c, ls=ls, lw=1.0, label=lbl)
ax.set_xlabel("wall time (s)")
ax.set_ylabel("training cost")
r = old["t"][-1] / new["t"][-1]
ya = 0.545
ax.annotate("", xy=(new["t"][-1], ya), xytext=(old["t"][-1], ya),
            arrowprops=dict(arrowstyle="->", lw=0.6, color=st.OI["grey"], shrinkA=0, shrinkB=0))
for tt in (new["t"][-1], old["t"][-1]):
    ax.plot([tt, tt], [old["best"][-1] + 0.002, ya - 0.003], color=st.OI["grey"], lw=0.4, ls=":")
ax.text(np.sqrt(new["t"][-1] * old["t"][-1]), ya + 0.003, rf"PSO ${r:.0f}\times$ faster",
        ha="center", va="bottom", fontsize=6, color=st.OI["grey"])
ex = int(np.ceil(np.log10(dmax)))
ax.text(0.97, 0.97, r"\begin{tabular}{@{}r@{}}identical PSO trajectories\\"
        rf"(cost difference $< 10^{{{ex}}}$)\end{{tabular}}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6)
st.panel_label(ax, "a")

# (b) validation accuracy vs wall time
ax = axes[1]
for run, lbl, c, ls, mk in curves:
    t, a = acc_curve(run)
    ax.semilogx(t, a, color=c, ls=ls, lw=1.0, label=lbl)
ax.set_xlabel("wall time (s)")
ax.set_ylabel(r"validation accuracy ($N_v = 1000$)")
ax.set_ylim(0.4, 1.02)
st.panel_label(ax, "b")

# (c) one training step vs network size
ax = axes[2]
D = SW["D"]
ax.loglog(D, SW["old"], color=NULL["color"], marker=NULL["marker"], ms=2.6, lw=1.0, label="null space, one SVD per state")
ax.loglog(D, SW["new"], color=OURS["color"], marker=OURS["marker"], ms=2.6, lw=1.0, label="rank-one, cost")
ax.loglog(D, SW["new_grad"], color=OURS["color"], marker=OURS["marker"], mfc="white", ms=2.6, lw=0.8, ls=":",
          label="rank-one, cost + exact gradient")
ax.tick_params(axis="x", which="both", top=False)
top = ax.secondary_xaxis("top")
top.set_xscale("log")
sel = [i for i, Mi in enumerate(SW["M"]) if Mi in (2, 4, 8, 16, 32)]
top.set_xticks(D[sel], [rf"${SW['M'][i]}$" for i in sel])
top.xaxis.set_minor_locator(plt.NullLocator())
top.tick_params(direction="in", length=2.8, width=0.6, labelsize=6)
top.set_xlabel(r"hidden nodes $M$", fontsize=6.5, labelpad=2)
ax.set_xlabel(r"Liouville-space dimension $D$ (2-$M$-2 network)")
ax.set_ylabel(r"wall time, one training step (s)")
ax.set_ylim(top=SW["old"].max() * 20)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(loc="upper left", fontsize=6, handlelength=2.2)
ratio = SW["old"] / SW["new"]
ax.text(0.97, 0.04, rf"speed-up ${ratio[0]:.0f}\times$ to ${ratio.max():.0f}\times$", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=6)
st.panel_label(ax, "c")

fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.36, -0.005), columnspacing=1.4, handlelength=2.6)
fig.savefig(HERE / "fig4.pdf")
print("saved; PSO speed-up %.0fx, max |dcost| %.1e" % (r, dmax))
