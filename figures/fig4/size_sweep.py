"""
Fig. 4(c): cost of one training step versus network size, overlap data, 2-M-2 networks.
For each M: one random H (scale 0.5), the 40 overlap training states.
  old      : null-space route, per training state (dense SVD); total = per-state time x N_TS.
             Per-state cost does not depend on the state, so for large D it is timed on
             N_SAMPLE states and multiplied by N_TS (stated in the caption).
  new      : rank-one cost of the whole batch (one LU + n_in(n_in+1)/2 basis solves)
  new_grad : rank-one cost + exact adjoint gradient (+ q adjoint solves)
Single-threaded (OMP_NUM_THREADS=1), as for Fig. 3.  Writes results/size_sweep.npz
"""
import time, json, numpy as np
from fig4lib import Net, overlap_dataset, onehot
from core.hamiltonian import random_H_vec

MS = [2, 4, 8, 12, 16, 24, 32]
Xtr, ytr, _, _ = overlap_dataset()
T = onehot(ytr, 2)
N_TS = len(Xtr)


def best_of(f, reps, budget=2.0):
    ts = []
    t_all = time.perf_counter()
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
        if time.perf_counter() - t_all > budget and len(ts) >= 3:
            break
    return float(np.median(ts))


out = dict(M=[], D=[], old=[], new=[], new_grad=[], n_sample=[])
for M in MS:
    net = Net(2, M, 2)
    H = random_H_vec(2, M, 2, scale=0.5, seed=0)
    t_asm = best_of(lambda: net.A(H), 5)          # Liouvillian assembly, needed once per step by both routes
    A = net.A(H).toarray()
    n_s = N_TS if net.l ** 2 <= 450 else 3
    t = time.perf_counter()
    for psi in Xtr[:n_s]:
        net.rho_old(A, psi)
    t_old = (time.perf_counter() - t) / n_s * N_TS + t_asm
    t_new = best_of(lambda: net.cost_new(H, Xtr, T), 20)
    t_grad = best_of(lambda: net.cost_new(H, Xtr, T, grad=True), 20)
    for k, v in zip(['M', 'D', 'old', 'new', 'new_grad', 'n_sample'], [M, net.l ** 2, t_old, t_new, t_grad, n_s]):
        out[k].append(v)
    print(f'M={M:2d} D={net.l**2:5d}  old {t_old:9.3f} s  new {t_new*1e3:8.2f} ms  new+grad {t_grad*1e3:8.2f} ms'
          f'  ratio {t_old/t_new:8.0f}  (old timed on {n_s} states)', flush=True)
    np.savez('results/size_sweep.npz', **{k: np.array(v) for k, v in out.items()}, N_TS=N_TS)
