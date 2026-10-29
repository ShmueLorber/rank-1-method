"""Unit tests: every identity listed in plan Sec. 4, plus the adjoint forms and inverse map."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import rankone as ro
from rankone.core import vec, unvec
from rankone.reference import ness_mpmath


@pytest.fixture
def setup():
    rng = np.random.default_rng(1)
    net = ro.random_network(5, seed=3, dephasing=0.2, exit_rate=0.3, loss_rate=0.05)
    rho0 = ro.random_density_matrix(5, rng, rank=2)
    return net, rho0, rng


def test_exact_vs_all_references(setup):
    net, rho0, _ = setup
    gamma = 0.7
    rho = ro.RankOneSolver(net).ness(rho0, gamma)
    L = net.liouvillian(rho0, gamma)
    ref = ness_mpmath(L, dps=40)
    for f in (ro.ness_svd_dense, ro.ness_eig_dense, ro.ness_trace_row_dense, ro.ness_trace_row_sparse):
        assert ro.trace_norm(f(L) - ref) < 1e-12
    assert ro.trace_norm(rho - ref) < 1e-13
    assert np.linalg.norm(L @ vec(rho)) < 1e-13


def test_ness_positive_and_normalized(setup):
    net, _, rng = setup
    s = ro.RankOneSolver(net)
    for _ in range(20):
        rho = s.ness(ro.random_density_matrix(5, rng, rank=1), gamma=10 ** rng.uniform(-6, 2))
        assert abs(np.trace(rho) - 1) < 1e-14
        assert np.linalg.eigvalsh(rho).min() > -1e-14


def test_G_is_completely_positive(setup):
    net, _, _ = setup
    N = net.N
    s = ro.RankOneSolver(net)
    E = np.zeros((N * N, N, N), dtype=complex)
    for i in range(N):
        for j in range(N):
            E[i * N + j, i, j] = 1
    GE = s.G(E)
    choi = np.zeros((N * N, N * N), dtype=complex)
    for i in range(N):
        for j in range(N):
            choi[i * N:(i + 1) * N, j * N:(j + 1) * N] = GE[i * N + j]
    assert np.linalg.eigvalsh(0.5 * (choi + choi.conj().T)).min() > -1e-12


def test_determinant_lemma_identity(setup):
    net, rho0, _ = setup
    for gamma in (1e-8, 1.0, 50.0):
        A = net.liouvillian(rho0, gamma, rank_one=False).toarray()
        x = np.linalg.solve(A, vec(net.embed(rho0)))
        assert abs(gamma * x[0] + 1) < 1e-10          # gamma <<0|A^-1 rho0>> = -1


def test_Aee_independent_of_gamma_and_source(setup):
    net, rho0, rng = setup
    N = net.N
    idx = [i + j * (N + 1) for j in range(1, N + 1) for i in range(1, N + 1)]  # column-stacked block
    ref = net.A_ee().toarray()
    for gamma in (1e-9, 1.0, 1e3):
        A = net.liouvillian(ro.random_density_matrix(N, rng), gamma, rank_one=False).toarray()
        assert np.abs(A[np.ix_(idx, idx)] - ref).max() < 1e-15   # summation-order rounding only


def test_forms_match_forward(setup):
    net, rho0, rng = setup
    s = ro.RankOneSolver(net)
    gamma = 0.3
    K = net.exit_operator("trap")
    X = s.form(K)
    Y = s.residence_form()
    rho = s.ness(rho0, gamma)
    current = np.trace(K @ rho[1:, 1:]).real
    assert abs(current - np.trace(X @ rho0).real / (np.trace(Y @ rho0).real + 1 / gamma)) < 1e-14
    # every excitation exits: sum of channel forms = identity
    Xsum = sum(s.form(net.exit_operator(c)) for c in net.exits)
    assert np.abs(Xsum - np.eye(net.N)).max() < 1e-12


def test_transient_equals_stationary_efficiency(setup):
    net, rho0, _ = setup
    s = ro.RankOneSolver(net)
    K = net.exit_operator("trap")
    eta_ness = np.trace(s.form(K) @ rho0).real
    A = net.A_ee().toarray()
    n = net.N ** 2

    def rhs(t, y):
        x = y[:n]
        return np.concatenate([A @ x, [np.trace(K @ unvec(x, net.N))]])

    sol = solve_ivp(rhs, (0, 4000), np.concatenate([vec(rho0), [0]]).astype(complex),
                    method="DOP853", rtol=1e-12, atol=1e-14)
    eta_transient = sol.y[-1, -1].real
    assert abs(eta_transient - eta_ness) < 1e-9


def test_optimal_source_equals_brute_force(setup):
    net, _, rng = setup
    s = ro.RankOneSolver(net)
    inputs = [0, 1]
    X = s.form(net.exit_operator("trap"), inputs)
    Y = s.residence_form(inputs) + np.eye(2) / 0.5          # finite-pump current, gamma = 0.5
    Jmax, psi, _, _ = ro.optimal_source(X, Y)
    th, ph = np.meshgrid(np.linspace(0, np.pi, 801), np.linspace(0, 2 * np.pi, 1601))
    best = 0
    for t, p in zip(th.ravel(), ph.ravel()):
        v = ro.bloch_state(t, p)
        best = max(best, (v.conj() @ X @ v).real / (v.conj() @ Y @ v).real)
    assert best <= Jmax + 1e-14 and Jmax - best < 1e-5
    # and the optimum is a genuine NESS value
    rho = s.ness(net_embed_inputs(psi, inputs, net.N), gamma=0.5)
    assert abs(np.trace(net.exit_operator("trap") @ rho[1:, 1:]).real - Jmax) < 1e-13


def net_embed_inputs(psi, inputs, N):
    v = np.zeros(N, dtype=complex)
    v[inputs] = psi
    return np.outer(v, v.conj())


def test_inverse_map(setup):
    net, rho0, _ = setup
    gamma = 2.0
    rho = ro.RankOneSolver(net).ness(rho0, gamma)
    A = net.liouvillian(rho0, gamma, rank_one=False)
    y = unvec(A @ vec(rho), net.N + 1)
    rec = y[1:, 1:] / np.trace(y[1:, 1:])
    assert np.abs(rec - rho0).max() < 1e-12
    assert abs(y[1:, 1:].trace() + gamma * rho[0, 0]) < 1e-12


def test_dark_state_breaks_condition():
    # two degenerate input sites coupled identically to an exit site: (|0>-|1>)/sqrt2 is dark
    H = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0.5]], dtype=complex)
    rho0 = np.diag([1.0, 0, 0]).astype(complex)
    dark = ro.Network(H=H, dephasing=0.0, exits={"trap": [(2, 0.5)]})
    L = dark.liouvillian(rho0, 1.0)
    # all population ends in the dark state: the NESS has p0 = 0 and A_ee is singular
    assert ro.ness_svd_dense(L)[0, 0].real < 1e-12
    assert np.linalg.svd(dark.A_ee().toarray(), compute_uv=False).min() < 1e-12
    assert np.linalg.svd(dark.liouvillian(rho0, 1.0, rank_one=False).toarray(),
                         compute_uv=False).min() < 1e-12
    ok = ro.Network(H=H, dephasing=0.1, exits={"trap": [(2, 0.5)]})
    sv = np.linalg.svd(ok.liouvillian(rho0, 1.0).toarray(), compute_uv=False)
    assert (sv < 1e-10).sum() == 1
