"""Fig. 2(b, c) benchmarks: measured wall time.

(b) one source, runtime versus N (D = (N+1)^2), sparse-coupled random networks.
(c) fixed N (D = 400, as in Fig. 1), total runtime versus number of sources M.

Protocol: single BLAS thread, one warm-up call, median of `repeats` timings,
per-point time budget (methods that exceed it are not run at larger sizes / more sources).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
import rankone as ro  # noqa: E402
from rankone.core import vec  # noqa: E402

warnings.filterwarnings("ignore")
P = json.loads((HERE / "params2bc.json").read_text())
n_in = P["n_in"]
gamma = P["gamma"]


def now():
    return time.perf_counter()


def med_time(f, repeats):
    f()  # warm-up
    ts = []
    for _ in range(repeats):
        t = now()
        f()
        ts.append(now() - t)
    return float(np.median(ts))


def source(N, rng):
    psi = np.zeros(N, dtype=complex)
    psi[:n_in] = ro.random_pure_state(n_in, rng)
    return np.outer(psi, psi.conj())


# ------------------------------------------------------------------ single-source methods
# Matrix ASSEMBLY is excluded from every timing (it is implementation-dependent Python work).
# What is timed is what each method must redo per source: standard methods receive the
# rho0-independent part of L pre-assembled and add the rank-one injection column (O(nnz),
# the cheapest possible update); then they factor / iterate. Ours factors -A_ee.
class Prep:
    def __init__(self, net):
        self.net = net
        self.N = net.N
        d = net.N + 1
        self.d = d
        A = net.liouvillian(np.eye(net.N) / net.N, gamma, rank_one=False).tocsc()
        self.A = A
        At = sp.lil_matrix(A, dtype=complex)
        At[0, :] = vec(np.eye(d))
        self.A_tr = At.tocsc()
        self.mAee = (-net.A_ee()).tocsc()
        self.b = np.zeros(d * d, dtype=complex)
        self.b[0] = 1.0

    def column(self, rho0, skip_row0=False):
        u = gamma * vec(self.net.embed(rho0))
        if skip_row0:
            u[0] = 0.0
        nz = np.flatnonzero(u)
        n = self.d * self.d
        return sp.csc_matrix((u[nz], (nz, np.zeros_like(nz))), shape=(n, n))

    def L(self, rho0):
        return (self.A + self.column(rho0)).tocsc()


def ours_from_lu(lu, rho0, N):
    g = lu.solve(vec(rho0)).reshape(N, N, order="F")
    tau = np.trace(g).real
    return g / (tau + 1 / gamma)


def m_ours(pp, rho0):
    lu = spla.splu(pp.mAee, permc_spec="COLAMD")
    return ours_from_lu(lu, rho0, pp.N)


def m_trace_row(pp, rho0):
    Lt = (pp.A_tr + pp.column(rho0, skip_row0=True)).tocsc()
    return spla.splu(Lt, permc_spec="COLAMD").solve(pp.b)


def m_eigs(pp, rho0):
    w, V = spla.eigs(pp.L(rho0), k=1, sigma=P["eigs_sigma"], which="LM")
    return V[:, 0]


def m_svd(pp, rho0):
    _, _, Vh = np.linalg.svd(pp.L(rho0).toarray())
    return Vh[-1].conj()


def m_rk(pp, rho0):
    L = pp.L(rho0).tocsr()
    x0 = np.zeros(pp.d * pp.d, dtype=complex)
    x0[0] = 1.0
    sol = solve_ivp(lambda t, y: L @ y, (0, P["rk_t_final"]), x0, method="RK45",
                    rtol=P["rk_rtol"], atol=P["rk_atol"], t_eval=[P["rk_t_final"]])
    return sol.y[:, -1]


SINGLE = {"ours": m_ours, "trace_row": m_trace_row, "eigs_si": m_eigs, "null_svd": m_svd,
          "propagate": m_rk}


def bench_b():
    rng = np.random.default_rng(P["seed"])
    res = {m: [] for m in SINGLE}
    res["ours_solve"] = []
    alive = {m: True for m in SINGLE}
    for N in P["N_values"]:
        net = ro.sparse_random_network(N, seed=P["seed"] + N, dephasing=P["dephasing"],
                                       exit_rate=P["exit_rate"], loss_rate=P["loss_rate"])
        rho0 = source(N, rng)
        D = (N + 1) ** 2
        pp = Prep(net)
        for m, f in SINGLE.items():
            ok = alive[m] and not (m == "null_svd" and D > P["dense_D_max"])
            t = med_time(lambda: f(pp, rho0), P["repeats"]) if ok else np.nan
            if ok and t > P["budget_b"]:
                alive[m] = False
            res[m].append(t)
        lu = spla.splu(pp.mAee, permc_spec="COLAMD")
        res["ours_solve"].append(med_time(lambda: ours_from_lu(lu, rho0, N), P["repeats"]))
        print(f"(b) N={N:4d} D={D:6d} " + " ".join(f"{m}={res[m][-1]:.2e}" for m in res), flush=True)
    return {k: np.array(v) for k, v in res.items()}


# ------------------------------------------------------------------ many sources (cumulative)
def cumulative(method, pp, sources, checkpoints, budget):
    """Run sources sequentially; return wall time at each checkpoint M (nan beyond budget)."""
    net = pp.net
    N = net.N
    s_dim = n_in ** 2
    out = np.full(len(checkpoints), np.nan)
    cp = set(checkpoints)
    t0 = now()
    if method in ("ours", "ours_obs"):
        solver = ro.RankOneSolver.__new__(ro.RankOneSolver)
        solver.net, solver.N, solver.M = net, N, pp.mAee
        solver.lu = spla.splu(pp.mAee, permc_spec="COLAMD")
    if method == "ours_obs":
        Ks = [net.exit_operator(c) for c in net.exits]
        X = solver.forms(Ks, inputs=list(range(n_in)))
        Y = solver.residence_form(inputs=list(range(n_in))) + np.eye(n_in) / gamma
    basis_c, basis_x, Binv = [], [], None
    j = 0
    for M, rho0 in enumerate(sources, start=1):
        if method == "ours":
            if M <= s_dim:
                g = solver.G(rho0)
                basis_c.append(rho0[:n_in, :n_in].reshape(-1))
                basis_x.append(g.reshape(-1))
                if M == s_dim:
                    Binv = np.linalg.inv(np.array(basis_c).T)
                    S = np.array(basis_x).T
            else:
                g = (S @ (Binv @ rho0[:n_in, :n_in].reshape(-1))).reshape(N, N)
            tau = np.trace(g).real
            _ = g / (tau + 1 / gamma)
        elif method == "ours_obs":
            r = rho0[:n_in, :n_in]
            norm = np.real(np.sum(Y.T * r))
            _ = [np.real(np.sum(Xk.T * r)) / norm for Xk in X]
        else:
            SINGLE[method](pp, rho0)
        if M in cp:
            out[j] = now() - t0
            j += 1
            if out[j - 1] > budget:
                break
    return out


def bench_c():
    N = P["N_c"]
    net = ro.sparse_random_network(N, seed=P["seed"] + N, dephasing=P["dephasing"],
                                   exit_rate=P["exit_rate"], loss_rate=P["loss_rate"])
    rng = np.random.default_rng(P["seed"] + 7)
    checkpoints = [int(m) for m in np.unique(np.round(np.logspace(0, np.log10(P["M_max"]), 25)))]
    sources = [source(N, rng) for _ in range(P["M_max"])]
    res = {}
    for m in ["ours", "ours_obs", "trace_row", "eigs_si", "null_svd", "propagate"]:
        pp = Prep(net)
        runs = [cumulative(m, pp, sources, checkpoints, P["budget_c"]) for _ in range(P["repeats_c"])]
        res[m] = np.nanmedian(np.array(runs), axis=0) if np.isfinite(np.array(runs)).any() else runs[0]
        last = np.nanmax(np.where(np.isfinite(res[m]), checkpoints, np.nan))
        print(f"(c) {m}: up to M={last:.0f}, t={np.nanmax(res[m]):.2e}s", flush=True)
    res["M"] = np.array(checkpoints)
    return res


def hardware():
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        cpu = [l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")][0]
    except Exception:
        cpu = platform.processor()
    return dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, threads=os.environ["OMP_NUM_THREADS"],
                platform=platform.platform())


if __name__ == "__main__":
    which = sys.argv[1:] or ["b", "c"]
    hw = hardware()
    print(hw)
    (HERE / "hardware.json").write_text(json.dumps(hw, indent=2))
    if "b" in which:
        rb = bench_b()
        np.savez(HERE / "fig2b_data.npz", N=np.array(P["N_values"]), **rb)
    if "c" in which:
        rc = bench_c()
        np.savez(HERE / "fig2c_data.npz", **rc)
