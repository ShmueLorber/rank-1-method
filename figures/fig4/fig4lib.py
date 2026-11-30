"""
fig4lib — the two steady-state routes compared in Fig. 4, plus the datasets.

OLD route  (published QCN code, parallelCF.m, made fair: H and the H-independent
            part of the Liouvillian are built ONCE per candidate H):
            for every input state psi, add the source term and take the dense
            null space of the full Liouvillian (SVD), as `null(L)` does in MATLAB.

NEW route  (rank-one method): A = L_plain does not depend on psi, so
            - one sparse LU of A per candidate H,
            - n_in(n_in+1)/2 basis solves (real inputs) span every training state,
            - q adjoint solves give the exact gradient of the whole batch cost.
            Cost and gradient per candidate H are therefore independent of N_TS.
"""
import os, sys
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.sparse.linalg import splu

# QTN_Library (Lorber) is used read-only for H_from_vec, build_L_plain and the cost.
# Default location: next to this repository (some-folder/QTN_Library beside
# some-folder/rank-1-method, as in the README); override with the QTN_LIBRARY
# environment variable.
QTN_LIBRARY = os.environ.get('QTN_LIBRARY', os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'QTN_Library')))
sys.path.insert(0, QTN_LIBRARY)
from core.hamiltonian import H_from_vec
from core.lindblad import build_L_plain
from core.dynamics import build_psihelp_vec
from models.base import Topology, output_slice, population_squared_distance_cost


class Net:
    def __init__(self, k, m, q, gamma_dep=0.0):
        self.topo = Topology(input_sites=k, latent=m, output_sites=q)
        self.k, self.m, self.q = k, m, q
        self.l = self.topo.l
        self.gamma_in = np.ones(k)
        self.gamma_out = np.ones(q)
        self.gamma_dep = gamma_dep
        self.out_sl = output_slice(self.topo)
        self.dim = self.topo.n ** 2
        # real-symmetric basis of rho0 on the input sites (i<=j)
        self.pairs = [(i, j) for i in range(k) for j in range(i, k)]

    def A(self, H_vec):
        H = H_from_vec(H_vec, self.k, self.m, self.q)
        return build_L_plain(self.k, self.m, self.q, H, self.gamma_in, self.gamma_out, self.gamma_dep)

    # ---------------- OLD route: dense null space per state ----------------
    def rho_old(self, A_dense, psi):
        b = build_psihelp_vec(psi, self.l, self.k)            # vec(rho0), column-major
        L = A_dense.copy()
        L[:, 0] += b                                          # + gamma_in |rho0>><<0|  (gamma_in = 1)
        v = sla.null_space(L)                                 # dense SVD, as MATLAB null(L)
        v = v[:, :1]
        rho = v.reshape(self.l, self.l, order='F')
        return rho / np.trace(rho).real

    def cost_old(self, H_vec, X, T):
        A = self.A(H_vec).toarray()
        c = 0.0
        for psi, t in zip(X, T):
            rho = self.rho_old(A, psi)
            val, _ = population_squared_distance_cost(*self._pop(rho), t, rho, self.out_sl)
            c += val
        return c / len(X)

    def pops_old(self, H_vec, X):
        A = self.A(H_vec).toarray()
        return np.array([self._pop(self.rho_old(A, psi))[0] for psi in X])

    # ---------------- TRACE-ROW route: sparse LU per state -----------------
    def cost_trace_row(self, H_vec, X, T):
        """Standard sparse direct route, without rank-one reuse: replace the vacuum-population
        row of L by the trace functional and refactorize (sparse LU) for every state."""
        l = self.l
        A = self.A(H_vec).tolil()
        A[0, :] = np.eye(l).flatten(order='F')                # <<I| (trace row)
        A = A.tocsc()
        b = np.zeros(l * l, complex)
        b[0] = 1.0
        c = 0.0
        for psi, t in zip(X, T):
            u = build_psihelp_vec(psi, self.l, self.k)        # gamma_in = 1
            u[0] = 0.0                                        # row 0 is the trace row
            nz = np.flatnonzero(u)
            L = (A + sp.csc_matrix((u[nz], (nz, np.zeros(len(nz), int))), shape=A.shape)).tocsc()
            rho = splu(L).solve(b).reshape(l, l, order='F')
            val, _ = population_squared_distance_cost(*self._pop(rho), t, rho, self.out_sl)
            c += val
        return c / len(X)

    # ---------------- NEW route: one LU, basis solves, q adjoints ----------
    def _basis(self, lu):
        l, k = self.l, self.k
        G = []
        for (i, j) in self.pairs:
            E = np.zeros((l, l), complex)
            E[1 + i, 1 + j] = 1.0
            E[1 + j, 1 + i] = 1.0
            G.append(lu.solve(E.flatten(order='F')).reshape(l, l, order='F'))
        return G

    def _coef(self, X):
        X = np.asarray(X, float)
        return np.stack([X[:, i] * X[:, j] for (i, j) in self.pairs], axis=1)   # N x nb

    def _pop(self, rho):
        pop = np.real(np.diag(rho)[self.out_sl])
        return pop, float(pop.sum())

    def factor(self, H_vec):
        return splu(self.A(H_vec).tocsc())

    def pops_new(self, H_vec, X, lu=None):
        lu = lu or self.factor(H_vec)
        G = self._basis(lu)
        P = np.array([self._pop(g)[0] for g in G])            # nb x q (output diagonals)
        pops = self._coef(X) @ P                              # N x q, unnormalised (A^-1 rho0 has negative trace)
        return pops / pops.sum(1, keepdims=True)

    def cost_new(self, H_vec, X, T, grad=False):
        lu = self.factor(H_vec)
        G = self._basis(lu)
        P = np.array([self._pop(g)[0] for g in G])
        C = self._coef(X)
        pops = C @ P
        tot = pops.sum(1, keepdims=True)
        p = pops / tot
        r = p - np.asarray(T, float)
        cost = float(np.mean(np.sum(r ** 2, 1)))
        if not grad:
            return cost
        # dC_n/d pop_{n,r} on output diagonal (same formula as population_squared_distance_cost)
        W = (2.0 / tot) * (r - np.sum(r * p, 1, keepdims=True))   # N x q
        K = C.T @ W / len(X)                                       # nb x q
        l = self.l
        G_H = np.zeros((l, l), complex)
        for rr in range(self.q):
            e = np.zeros((l, l), complex)
            e[self.out_sl.start + rr, self.out_sl.start + rr] = -1.0
            M = lu.solve(e.flatten(order='F'), trans='H').reshape(l, l, order='F')
            Md = M.conj().T
            R = sum(K[b, rr] * G[b] for b in range(len(G)))
            G_H += -1j * (R @ Md - Md @ R)
        from training.adjoint import _pullback_H_grad
        return cost, _pullback_H_grad(G_H, self.topo)


def accuracy(pops, labels):
    return float(np.mean(np.argmax(pops, 1) == np.asarray(labels)))


# ---------------------------- datasets ----------------------------------------
def overlap_dataset(NG=20, n_val=1000, seed=0):
    """Example I of Lorber et al. PR Applied 2024: G=2 groups of NG vectors
    cos(x)|0>+sin(x)|1>, x~U[0,2pi]; training set = the group vectors with their
    group label; validation = n_val random states, labelled by the larger
    average overlap eta_g = mean_n |<phi_n^g|psi>|^2."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, 2 * np.pi, size=(2, NG))
    phi = np.stack([np.cos(xs), np.sin(xs)], -1)            # 2 x NG x 2
    Xtr = phi.reshape(-1, 2)
    ytr = np.repeat([0, 1], NG)
    th = rng.uniform(0, 2 * np.pi, n_val)
    Xva = np.stack([np.cos(th), np.sin(th)], 1)
    eta = np.stack([np.mean((phi[g] @ Xva.T) ** 2, 0) for g in range(2)], 1)
    yva = np.argmax(eta, 1)
    return Xtr, ytr, Xva, yva


def onehot(y, q):
    return np.eye(q)[np.asarray(y)]
