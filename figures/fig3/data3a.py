"""Fig. 3(a) data: NESS error versus stiffness gamma/||A_ee|| for every solver.

Error metric: relative trace-norm error of the EXCITED block,
    ||rho_exc - rho_exc_ref||_1 / ||rho_exc_ref||_1,
because every observable (currents, populations) is linear in rho_exc, whose weight
~ gamma*tau becomes tiny at high stiffness; an absolute full-state error hides this.
Also stored: absolute full-state error ||rho - rho_ref||_1 (the common but misleading metric).
Reference: trace-row solve in 60-digit arithmetic (mpmath).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
import rankone as ro  # noqa: E402
from rankone.core import _normalize, unvec, vec  # noqa: E402
from rankone.reference import ness_mpmath  # noqa: E402

warnings.filterwarnings("ignore")
P = json.loads((HERE / "params3a.json").read_text())
N, n_in = P["N"], P["n_in"]
stiff = 10.0 ** np.arange(P["log10_stiffness"][0], P["log10_stiffness"][1] - 1, -P["log10_step"])


class Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, _):
        self.n += 1


def rel(r, ref):
    if r is None or not np.all(np.isfinite(r)):
        return np.nan
    return ro.trace_norm(r[1:, 1:] - ref[1:, 1:]) / ro.trace_norm(ref[1:, 1:])


def tr_matrix(L, d):
    Lt = sp.lil_matrix(L, dtype=complex)
    Lt[0, :] = vec(np.eye(d))
    b = np.zeros(L.shape[0], dtype=complex)
    b[0] = 1
    return Lt.tocsc(), b


def solvers(net, rho0, gamma, L, Aee):
    d = N + 1
    out = {}
    out["ours"] = ro.RankOneSolver(net).ness(rho0, gamma)
    # ours, iterative (GMRES on -A_ee)
    x, _ = spla.gmres(-Aee, vec(rho0), rtol=P["gmres_rtol"], atol=0, restart=P["gmres_restart"],
                      maxiter=P["gmres_maxiter"])
    G = unvec(x, N)
    tau = np.trace(G).real
    r = np.zeros((d, d), dtype=complex)
    r[1:, 1:] = G / (tau + 1 / gamma)
    r[0, 0] = (1 / gamma) / (tau + 1 / gamma)
    out["ours_gmres"] = r
    out["trace_row"] = ro.ness_trace_row_dense(L)          # replaces the vacuum-population row
    Ld = L.toarray()
    for name, row in (("trace_row_sitepop", 1 + 1 * d), ("trace_row_coh", 1 + 2 * d)):
        Lr = Ld.copy()
        Lr[row, :] = vec(np.eye(d))
        bb = np.zeros(d * d, dtype=complex)
        bb[row] = 1.0
        out[name] = _normalize(np.linalg.solve(Lr, bb), d)
    Lt, b = tr_matrix(L, d)
    x, _ = spla.gmres(Lt, b, rtol=P["gmres_rtol"], atol=0, restart=P["gmres_restart"],
                      maxiter=P["gmres_maxiter"])
    out["trace_row_gmres"] = _normalize(x, d)
    out["null_svd"] = ro.ness_svd_dense(L)
    out["eig"] = ro.ness_eig_dense(L)
    try:
        out["eigs_si"] = ro.ness_eigs_sparse(L, sigma=P["eigs_sigma"])
    except Exception:
        out["eigs_si"] = None
    try:
        w, V = spla.eigs(L, k=1, which="SM", maxiter=P["arpack_maxiter"], tol=P["arpack_tol"])
        out["arpack_sm"] = _normalize(V[:, 0], d)
    except Exception:
        out["arpack_sm"] = None
    # dense propagation over many relaxation times of both injection and internal dynamics
    t_relax = max(1 / gamma, 1 / P["slowest_internal_rate_est"])
    x = sl.expm(L.toarray() * P["propagate_factor"] * t_relax) @ vec(np.diag([1.0] + [0.0] * N))
    out["propagate"] = _normalize(x.astype(complex), d)
    return out


METHODS = ["ours", "ours_gmres", "trace_row", "trace_row_sitepop", "trace_row_coh",
           "trace_row_gmres", "null_svd", "eig", "eigs_si", "arpack_sm", "propagate"]

err = {m: np.full((P["n_networks"], len(stiff)), np.nan) for m in METHODS}
err_abs = {m: np.full((P["n_networks"], len(stiff)), np.nan) for m in METHODS}
p_exc = np.full((P["n_networks"], len(stiff)), np.nan)
rejected = []
rng = np.random.default_rng(P["seed"])
t0 = time.time()
k = 0
seed = P["seed"]
while k < P["n_networks"]:
    seed += 1
    net = ro.random_network(N, seed=seed, dephasing=P["dephasing"], exit_rate=P["exit_rate"],
                            loss_rate=P["loss_rate"])
    Aee = net.A_ee()
    if np.linalg.svd(Aee.toarray(), compute_uv=False).min() < P["dark_threshold"]:
        rejected.append(seed)
        continue
    psi = np.zeros(N, dtype=complex)
    psi[:n_in] = ro.random_pure_state(n_in, rng)
    rho0 = np.outer(psi, psi.conj())
    nA = np.linalg.norm(Aee.toarray(), 2)
    for j, s in enumerate(stiff):
        gamma = s * nA
        L = net.liouvillian(rho0, gamma)
        ref = ness_mpmath(L, dps=P["ref_dps"])
        p_exc[k, j] = 1 - ref[0, 0].real
        for m, r in solvers(net, rho0, gamma, L, Aee).items():
            err[m][k, j] = rel(r, ref)
            err_abs[m][k, j] = np.nan if r is None or not np.all(np.isfinite(r)) else ro.trace_norm(r - ref)
    print(f"network {k + 1}/{P['n_networks']} (seed {seed}) done, {time.time() - t0:.0f}s", flush=True)
    k += 1

np.savez(HERE / "fig3a_data.npz", stiffness=stiff, p_exc=p_exc, rejected=np.array(rejected),
         **{f"err_{m}": v for m, v in err.items()}, **{f"abs_{m}": v for m, v in err_abs.items()})
print("rejected (dark) networks:", rejected)
for m in METHODS:
    print(f"{m:16s} median err at max stiffness {np.nanmedian(err[m][:, -1]):.1e}, "
          f"at min {np.nanmedian(err[m][:, 0]):.1e}")
