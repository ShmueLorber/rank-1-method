"""Rank-one Liouvillian inversion for source-driven Lindblad networks.

Model (single-excitation manifold)
-----------------------------------
Hilbert space: vacuum |0> plus N sites |1>..|N>  (dimension d = N + 1).
Generator L(rho0) = A + gamma |rho0>><<0|, where
  * H acts on the sites only,
  * dephasing       L_k = sqrt(g_k) |k><k|,
  * internal jumps  L   = sqrt(r)   |to><from|          (sites -> sites),
  * exit channels   L   = sqrt(k)   |0><site|           (sites -> vacuum),
  * injection Kraus V_j = sqrt(gamma p_j) |psi_j><0|,   sum_j p_j |psi_j><psi_j| = rho0.
A contains everything except the injection jump term gamma*rho0*<0|rho|0>; in particular it
contains the injection anticommutator -gamma/2 {|0><0|, rho}.

Vacuum elimination gives the exact NESS
  rho_exc = G rho0 / (tau + 1/gamma),  p0 = (1/gamma) / (tau + 1/gamma),
  G = (-A_ee)^{-1},  tau = Tr(G rho0).

Conventions: column-stacking vec, vec(A X B) = (B^T kron A) vec(X).
Indices in the user-facing API refer to sites 0..N-1 (vacuum excluded) unless stated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------------- superoperators
def vec(X):
    return np.asarray(X).reshape(-1, order="F")


def unvec(x, n):
    return np.asarray(x).reshape(n, n, order="F")


def _spre(A, n):
    return sp.kron(sp.identity(n, format="csr"), A, format="csr")


def _spost(B, n):
    return sp.kron(sp.csr_matrix(B).T, sp.identity(n, format="csr"), format="csr")


def hamiltonian_super(H):
    H = sp.csr_matrix(H)
    n = H.shape[0]
    return -1j * (_spre(H, n) - _spost(H, n))


def dissipator_super(Lop):
    Lop = sp.csr_matrix(Lop)
    n = Lop.shape[0]
    LdL = (Lop.conj().T @ Lop).tocsr()
    return (sp.kron(Lop.conj(), Lop, format="csr")
            - 0.5 * _spre(LdL, n) - 0.5 * _spost(LdL, n))


def anticomm_super(K):
    """rho -> -1/2 {K, rho}  (no-jump part of a dissipator with L^dag L = K)."""
    K = sp.csr_matrix(K)
    n = K.shape[0]
    return -0.5 * (_spre(K, n) + _spost(K, n))


# ----------------------------------------------------------------------------- network
@dataclass
class Network:
    """Source-driven open network on N sites.

    H         : (N, N) Hermitian site Hamiltonian.
    dephasing : scalar or length-N array of pure-dephasing rates.
    exits     : dict  channel_name -> list of (site, rate); L = sqrt(rate)|0><site|.
    internal  : list of (from_site, to_site, rate); L = sqrt(rate)|to><from|.
    """
    H: np.ndarray
    dephasing: float | np.ndarray = 0.0
    exits: dict = field(default_factory=dict)
    internal: list = field(default_factory=list)

    def __post_init__(self):
        self.H = np.asarray(self.H, dtype=complex)
        self.N = self.H.shape[0]
        if not np.allclose(self.H, self.H.conj().T):
            raise ValueError("H must be Hermitian")
        g = np.broadcast_to(np.asarray(self.dephasing, dtype=float), (self.N,))
        self.deph = np.array(g)

    # --- operators on the site space ------------------------------------------------------
    def exit_operator(self, channel=None):
        """K_c = sum_{(k, r) in channel} r |k><k| on the sites; channel=None: all channels."""
        K = np.zeros((self.N, self.N))
        chans = self.exits.values() if channel is None else [self.exits[channel]]
        for chan in chans:
            for site, rate in chan:
                K[site, site] += rate
        return K

    # --- excited-block generator ------------------------------------------------------------
    def A_ee(self):
        """Sparse N^2 x N^2 generator on the excited block (independent of gamma and rho0)."""
        N = self.N
        S = hamiltonian_super(self.H)
        for k in range(N):
            if self.deph[k] > 0:
                P = sp.csr_matrix(([np.sqrt(self.deph[k])], ([k], [k])), shape=(N, N))
                S = S + dissipator_super(P)
        for a, b, r in self.internal:
            Lop = sp.csr_matrix(([np.sqrt(r)], ([b], [a])), shape=(N, N))
            S = S + dissipator_super(Lop)
        S = S + anticomm_super(self.exit_operator())   # jump part leaves the block
        return S.tocsc()

    # --- full Liouvillian on vacuum + sites ---------------------------------------------------
    def embed(self, X):
        """Site-space operator -> (N+1)x(N+1) operator with the vacuum at index 0."""
        Y = np.zeros((self.N + 1, self.N + 1), dtype=complex)
        Y[1:, 1:] = X
        return Y

    def liouvillian(self, rho0, gamma, rank_one=True):
        """Full sparse Liouvillian L(rho0) on d = N+1; rank_one=False returns A instead."""
        N, d = self.N, self.N + 1
        Hf = self.embed(self.H)
        S = hamiltonian_super(Hf)
        for k in range(N):
            if self.deph[k] > 0:
                S = S + dissipator_super(sp.csr_matrix(([np.sqrt(self.deph[k])], ([k + 1], [k + 1])),
                                                       shape=(d, d)))
        for a, b, r in self.internal:
            S = S + dissipator_super(sp.csr_matrix(([np.sqrt(r)], ([b + 1], [a + 1])), shape=(d, d)))
        for chan in self.exits.values():
            for site, rate in chan:
                S = S + dissipator_super(sp.csr_matrix(([np.sqrt(rate)], ([0], [site + 1])),
                                                       shape=(d, d)))
        P0 = sp.csr_matrix(([1.0], ([0], [0])), shape=(d, d))
        S = S + gamma * anticomm_super(P0)
        if rank_one:
            # gamma |rho0>><<0| : <<0| picks vec index 0 (= |0><0| entry), so it is column 0
            u = gamma * vec(self.embed(rho0))
            nz = np.flatnonzero(u)
            S = S + sp.csr_matrix((u[nz], (nz, np.zeros_like(nz))), shape=(d * d, d * d))
        return S.tocsc()


# ----------------------------------------------------------------------------- rank-one solver
class RankOneSolver:
    """Factor -A_ee once; then forward solves (any source) and adjoint solves (any observable)."""

    def __init__(self, net: Network, permc_spec="COLAMD"):
        self.net = net
        self.N = net.N
        self.M = (-net.A_ee()).tocsc()
        self.lu = spla.splu(self.M, permc_spec=permc_spec)

    # forward: G rho0 for one or many sources --------------------------------------------------
    def G(self, rho0s):
        """rho0s: (N,N) or (m,N,N). Returns G rho0 with the same leading shape."""
        R = np.asarray(rho0s, dtype=complex)
        single = R.ndim == 2
        R = R[None] if single else R
        B = np.stack([vec(r) for r in R], axis=1)
        X = self.lu.solve(B)
        out = np.stack([unvec(X[:, j], self.N) for j in range(X.shape[1])])
        return out[0] if single else out

    def ness(self, rho0, gamma):
        """Exact NESS on vacuum + sites, (N+1)x(N+1), with p0 at [0,0]."""
        Grho = self.G(rho0)
        tau = np.trace(Grho).real
        rho = np.zeros((self.N + 1, self.N + 1), dtype=complex)
        rho[1:, 1:] = Grho / (tau + 1.0 / gamma)
        rho[0, 0] = (1.0 / gamma) / (tau + 1.0 / gamma)
        return rho

    # adjoint: effective measurement X_O on the input nodes -----------------------------------
    def form(self, O, inputs=None):
        """X_O with Tr(O G rho0) = Tr(X_O rho0) for every rho0 supported on `inputs`.

        One adjoint solve per observable, independent of the input dimension.
        O : (N,N) site operator. inputs : list of site indices (default: all sites).
        """
        z = self.lu.solve(vec(np.asarray(O, dtype=complex).T), trans="T")
        X = unvec(z, self.N).T
        if inputs is not None:
            idx = np.asarray(inputs)
            X = X[np.ix_(idx, idx)]
        return 0.5 * (X + X.conj().T)          # exact Hermiticity for Hermitian O

    def forms(self, ops, inputs=None):
        return [self.form(O, inputs) for O in ops]

    def residence_form(self, inputs=None):
        """Y_tau with tau(rho0) = Tr(Y_tau rho0) (mean residence / trapping time)."""
        return self.form(np.eye(self.N), inputs)


# ----------------------------------------------------------------------------- reference solvers
def _normalize(x, d):
    rho = unvec(x, d)
    rho = rho / np.trace(rho)
    return 0.5 * (rho + rho.conj().T)


def ness_eig_dense(L):
    """Eigenvector of the eigenvalue of smallest modulus (dense eig)."""
    Ld = L.toarray() if sp.issparse(L) else L
    d = int(round(np.sqrt(Ld.shape[0])))
    w, V = np.linalg.eig(Ld)
    return _normalize(V[:, np.argmin(np.abs(w))], d)


def ness_svd_dense(L):
    """Right singular vector of the smallest singular value (= MATLAB null())."""
    Ld = L.toarray() if sp.issparse(L) else L
    d = int(round(np.sqrt(Ld.shape[0])))
    _, _, Vh = np.linalg.svd(Ld)
    return _normalize(Vh[-1].conj(), d)


def _trace_row_system(L):
    d = int(round(np.sqrt(L.shape[0])))
    t = vec(np.eye(d))
    b = np.zeros(L.shape[0], dtype=complex)
    b[0] = 1.0
    return d, t, b


def ness_trace_row_dense(L):
    """Replace the first row of L by <<I| and solve with dense LU (QuTiP-'direct'-like)."""
    Ld = (L.toarray() if sp.issparse(L) else np.array(L)).astype(complex)
    d, t, b = _trace_row_system(Ld)
    Ld[0, :] = t
    return _normalize(np.linalg.solve(Ld, b), d)


def ness_trace_row_sparse(L):
    L = sp.lil_matrix(L, dtype=complex)
    d, t, b = _trace_row_system(L)
    L[0, :] = t
    return _normalize(spla.splu(L.tocsc()).solve(b), d)


def ness_eigs_sparse(L, sigma=1e-12):
    """Sparse shift-invert eigensolver near zero."""
    d = int(round(np.sqrt(L.shape[0])))
    w, V = spla.eigs(L.tocsc(), k=1, sigma=sigma, which="LM")
    return _normalize(V[:, 0], d)


def ness_propagate(L, rho_init, t_max=1e14, tol=1e-12, t0=1.0):
    """Time propagation by expm_multiply with doubling time steps until stationary.

    Returns (rho, converged, t_reached). Stops if the time horizon t_max is reached.
    """
    d = int(round(np.sqrt(L.shape[0])))
    x = vec(rho_init).astype(complex)
    t, dt = 0.0, t0
    while t < t_max:
        x_new = spla.expm_multiply(L * dt, x)
        t += dt
        if np.linalg.norm(x_new - x, 1) < tol * np.linalg.norm(x_new, 1):
            return _normalize(x_new, d), True, t
        x, dt = x_new, 2 * dt
    return _normalize(x, d), False, t


def trace_norm(X):
    return np.abs(np.linalg.eigvalsh(0.5 * (X + X.conj().T))).sum()
