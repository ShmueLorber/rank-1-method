"""High-precision reference NESS (mpmath), independent of every float64 solver.

The float64 problem data (H, rates, rho0, gamma) are converted exactly to mpmath numbers,
so the reference solves *the same* problem as the float64 solvers, at `dps` decimal digits.
"""
import mpmath as mp
import numpy as np
import scipy.sparse as sp


def ness_mpmath(L, dps=50):
    """Trace-row-replaced solve of L rho = 0, Tr rho = 1, in `dps`-digit arithmetic.

    At 50 digits a condition number up to ~1e30 still leaves >= 20 correct digits,
    so the result is a float64-exact reference for any stiffness tested here.
    """
    Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
    n = Ld.shape[0]
    d = int(round(np.sqrt(n)))
    with mp.workdps(dps):
        M = mp.matrix(n, n)
        for i, j in zip(*np.nonzero(Ld)):
            z = Ld[i, j]
            M[i, j] = mp.mpc(mp.mpf(float(z.real)), mp.mpf(float(z.imag)))
        # trace row: <<I| in column-stacking vec has ones at indices k*(d+1)
        for j in range(n):
            M[0, j] = mp.mpf(0)
        for k in range(d):
            M[0, k * (d + 1)] = mp.mpf(1)
        b = mp.matrix(n, 1)
        b[0] = mp.mpf(1)
        x = mp.lu_solve(M, b)
        out = np.array([complex(x[i]) for i in range(n)])
    rho = out.reshape(d, d, order="F")
    return 0.5 * (rho + rho.conj().T)
