"""
Fig. 4(c): cost of one training step versus network size, overlap data, 2-M-2 networks.
For each M: one random H (scale 0.5), the 40 overlap training states.
  old       : null-space route, per training state (dense SVD); total = per-state time x N_TS.
              Per-state cost does not depend on the state, so for large D it is timed on
              N_SAMPLE states and multiplied by N_TS (stated in the caption).
  trace_row : standard sparse direct route, trace-row replacement and a new sparse LU for
              every training state (no rank-one reuse); all N_TS states are timed.
  new       : rank-one cost of the whole batch (one LU + n_in(n_in+1)/2 basis solves)
  new_grad  : rank-one cost + exact adjoint gradient (+ q adjoint solves)
Single-threaded (OMP_NUM_THREADS=1), as for Fig. 3.

usage:  python size_sweep.py             all routes   -> results/size_sweep.npz
        python size_sweep.py trace_row   trace_row and new only (same run)
                                         -> results/size_sweep_trace_row.npz
"""
import sys, time, json, numpy as np
from fig4lib import Net, overlap_dataset, onehot
from core.hamiltonian import random_H_vec

ONLY_TR = len(sys.argv) > 1 and sys.argv[1] == 'trace_row'
OUTFILE = 'results/size_sweep_trace_row.npz' if ONLY_TR else 'results/size_sweep.npz'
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


keys = ['M', 'D', 'trace_row', 'new'] if ONLY_TR else ['M', 'D', 'old', 'trace_row', 'new', 'new_grad', 'n_sample']
out = {k: [] for k in keys}
for M in MS:
    net = Net(2, M, 2)
    H = random_H_vec(2, M, 2, scale=0.5, seed=0)
    row = dict(M=M, D=net.l ** 2)
    if not ONLY_TR:
        t_asm = best_of(lambda: net.A(H), 5)      # Liouvillian assembly, needed once per step by both routes
        A = net.A(H).toarray()
        n_s = N_TS if net.l ** 2 <= 450 else 3
        t = time.perf_counter()
        for psi in Xtr[:n_s]:
            net.rho_old(A, psi)
        row['old'] = (time.perf_counter() - t) / n_s * N_TS + t_asm
        row['n_sample'] = n_s
    row['trace_row'] = best_of(lambda: net.cost_trace_row(H, Xtr, T), 20)   # includes assembly, like 'new'
    row['new'] = best_of(lambda: net.cost_new(H, Xtr, T), 20)
    if not ONLY_TR:
        row['new_grad'] = best_of(lambda: net.cost_new(H, Xtr, T, grad=True), 20)
    for k in keys:
        out[k].append(row[k])
    msg = f'M={M:2d} D={row["D"]:5d}  trace-row {row["trace_row"]*1e3:9.2f} ms  new {row["new"]*1e3:8.2f} ms' \
          f'  ratio trace-row/new {row["trace_row"]/row["new"]:6.1f}'
    if not ONLY_TR:
        msg += f'  old {row["old"]:9.3f} s  ratio old/new {row["old"]/row["new"]:6.0f}  (old timed on {row["n_sample"]} states)'
    print(msg, flush=True)
    np.savez(OUTFILE, **{k: np.array(v) for k, v in out.items()}, N_TS=N_TS)
