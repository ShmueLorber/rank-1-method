"""Optimal source: maximize psi^dag X psi / psi^dag Y psi (Y > 0) -> generalized eigenproblem."""
import numpy as np
from scipy.linalg import eigh


def optimal_source(X, Y):
    """Return (J_max, psi_opt, J_min, psi_min) for the Rayleigh quotient psi^dag X psi / psi^dag Y psi.

    The maximum over all density matrices rho0 of Tr(X rho0)/Tr(Y rho0) is attained at a pure
    state (ratio of linear functionals over a convex set -> extreme point).
    """
    w, V = eigh(X, Y)
    psi_max = V[:, -1] / np.linalg.norm(V[:, -1])
    psi_min = V[:, 0] / np.linalg.norm(V[:, 0])
    # fix global phase: first nonzero component real positive
    for psi in (psi_max, psi_min):
        k = np.argmax(np.abs(psi) > 1e-12)
        psi *= np.exp(-1j * np.angle(psi[k]))
    return w[-1], psi_max, w[0], psi_min
