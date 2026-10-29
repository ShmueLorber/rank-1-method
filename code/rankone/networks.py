"""Model networks: seeded random networks (Fig. 2), the driven dimer (Fig. 1d)."""
import numpy as np

from .core import Network


def random_network(N, seed, coupling=1.0, dephasing=0.1, n_exit=None, exit_rate=0.1,
                   loss_rate=0.0, dephasing_spread=0.0):
    """Seeded random network.

    H          : GOE-like, off-diagonal ~ coupling * N(0,1)/sqrt(2), diagonal ~ coupling * N(0,1).
    dephasing  : uniform rate on every site (optionally spread by a factor of up to 1 +/- spread).
    exits      : 'trap' channel on `n_exit` randomly chosen sites (default max(1, N // 3)),
                 optional uniform 'loss' channel (recombination) on every site.
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    H = coupling * (A + A.conj().T) / (2 * np.sqrt(2))
    deph = dephasing * (1 + dephasing_spread * (2 * rng.random(N) - 1))
    n_exit = max(1, N // 3) if n_exit is None else n_exit
    trap_sites = rng.choice(N, size=n_exit, replace=False)
    exits = {"trap": [(int(s), exit_rate) for s in trap_sites]}
    if loss_rate > 0:
        exits["loss"] = [(k, loss_rate) for k in range(N)]
    return Network(H=H, dephasing=deph, exits=exits)


def sparse_random_network(N, seed, coupling=1.0, onsite=1.0, chords=None, dephasing=0.1,
                          n_exit=None, exit_rate=0.05, loss_rate=0.01):
    """Seeded network with sparse couplings (for scaling benchmarks).

    Graph: ring (nearest-neighbour bonds) plus `chords` random long-range bonds
    (default N // 4). Bond amplitudes ~ coupling * N(0,1), on-site energies ~ onsite * N(0,1).
    Exits: 'trap' on n_exit random sites (default max(1, N // 3)), uniform 'loss' on all sites.
    The Liouvillian then has O(1) nonzeros per row, as assumed in the sparse cost model.
    """
    rng = np.random.default_rng(seed)
    H = np.diag(onsite * rng.normal(size=N)).astype(complex)
    bonds = {(k, (k + 1) % N) for k in range(N)} if N > 2 else {(0, 1)}
    n_ch = N // 4 if chords is None else chords
    while n_ch > 0 and N > 3:
        a, b = rng.choice(N, size=2, replace=False)
        key = (min(a, b), max(a, b))
        if key not in bonds and (key[1], key[0]) not in bonds:
            bonds.add(key)
            n_ch -= 1
    for a, b in bonds:
        v = coupling * rng.normal()
        H[a, b] += v
        H[b, a] += v
    n_exit = max(1, N // 3) if n_exit is None else n_exit
    trap_sites = rng.choice(N, size=n_exit, replace=False)
    exits = {"trap": [(int(s), exit_rate) for s in trap_sites]}
    if loss_rate > 0:
        exits["loss"] = [(k, loss_rate) for k in range(N)]
    return Network(H=H, dephasing=dephasing, exits=exits)


def random_pure_state(n, rng):
    psi = rng.normal(size=n) + 1j * rng.normal(size=n)
    return psi / np.linalg.norm(psi)


def random_density_matrix(n, rng, rank=None):
    rank = n if rank is None else rank
    G = rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank))
    rho = G @ G.conj().T
    return rho / np.trace(rho).real


def dimer(eps=1.0, V=0.5, dephasing=0.1, k_trap=0.2, k_loss=0.02, trap_site=1):
    """Driven dimer: donor (site 0), acceptor (site 1).

    H = diag(eps/2, -eps/2) + V sigma_x; trap (useful exit) from the acceptor,
    uniform recombination loss k_loss from both sites, uniform dephasing.
    """
    H = np.array([[eps / 2, V], [V, -eps / 2]], dtype=complex)
    exits = {"trap": [(trap_site, k_trap)], "loss": [(0, k_loss), (1, k_loss)]}
    return Network(H=H, dephasing=dephasing, exits=exits)


def bloch_state(theta, phi):
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
