"""
Fig. 4 runs.  usage: python run_training.py overlap {pso_new|pso_old|adam|val}
Writes results/<dataset>_<method>.npz
  pso_*: identical seed, identical swarm -> cost history must coincide; only the
         steady-state route differs.  pso_old may be stopped after --old_iters
         iterations (it is then extrapolated with the measured time/iteration).
  adam : exact adjoint gradient (rank-one route only).
  val  : time to evaluate the validation set with both routes.
Timing excludes bookkeeping (accuracy evaluation is done afterwards from stored positions).
"""
import sys, time, os, numpy as np
from pyswarms.single import GlobalBestPSO
from fig4lib import *
from core.hamiltonian import random_H_vec

DS, METHOD = sys.argv[1], sys.argv[2]
OLD_ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs('results', exist_ok=True)
CFG = {'overlap': dict(kmq=(2, 4, 2), pso_iters=150, adam_steps=600, lr=0.05)}[DS]
k, m, q = CFG['kmq']
Xtr, ytr, Xva, yva = overlap_dataset()
T = onehot(ytr, q)
net = Net(k, m, q)
H0 = random_H_vec(k, m, q, scale=0.5, seed=0)
N_PART, SEED = 25, 0

if METHOD.startswith('pso'):
    route = METHOD.split('_')[1]
    f = (lambda h: net.cost_new(h, Xtr, T)) if route == 'new' else (lambda h: net.cost_old(h, Xtr, T))
    iters = CFG['pso_iters'] if route == 'new' or OLD_ITERS is None else OLD_ITERS
    log_t, log_c, log_pos = [], [], []
    best = [np.inf, None]
    t0 = [None]

    def objective(Xs):
        c = np.array([f(h) for h in Xs])
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best[0], best[1] = c[i], Xs[i].copy()
        log_t.append(time.perf_counter() - t0[0]); log_c.append(c.copy()); log_pos.append(best[1].copy())
        return c

    np.random.seed(SEED)
    init = np.random.uniform(-5, 5, size=(N_PART, net.dim)); init[0] = H0
    opt = GlobalBestPSO(n_particles=N_PART, dimensions=net.dim, options={'c1': 0.5, 'c2': 0.3, 'w': 0.9},
                        bounds=(np.full(net.dim, -5.), np.full(net.dim, 5.)), init_pos=init)
    t0[0] = time.perf_counter()
    opt.optimize(objective, iters=iters, verbose=False)
    np.savez(f'results/{DS}_{METHOD}.npz', t=np.array(log_t), costs=np.array(log_c),
             best=np.minimum.accumulate([c.min() for c in log_c]), pos=np.array(log_pos))
    print(DS, METHOD, 'iters', len(log_t), 'time', log_t[-1], 'final best', best[0])

elif METHOD == 'adam':
    H = H0.copy(); m1 = np.zeros_like(H); m2 = np.zeros_like(H)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, CFG['lr']
    log_t, log_c, log_pos = [], [], []
    t0 = time.perf_counter()
    for t in range(1, CFG['adam_steps'] + 1):
        c, g = net.cost_new(H, Xtr, T, grad=True)
        m1 = b1 * m1 + (1 - b1) * g; m2 = b2 * m2 + (1 - b2) * g ** 2
        H -= lr * (m1 / (1 - b1 ** t)) / (np.sqrt(m2 / (1 - b2 ** t)) + eps)
        log_t.append(time.perf_counter() - t0); log_c.append(c); log_pos.append(H.copy())
    np.savez(f'results/{DS}_adam.npz', t=np.array(log_t), best=np.array(log_c), pos=np.array(log_pos))
    print(DS, 'adam time', log_t[-1], 'final cost', log_c[-1])

elif METHOD == 'val':
    H = random_H_vec(k, m, q, scale=0.5, seed=0)
    res = {}
    for route, fn, n in [('old', net.pops_old, 1), ('new', net.pops_new, 20)]:
        t = time.perf_counter()
        for _ in range(n): P = fn(H, Xva)
        res[route] = (time.perf_counter() - t) / n
    for route, fn, n in [('old', lambda h: net.cost_old(h, Xtr, T), 2), ('new', lambda h: net.cost_new(h, Xtr, T), 50),
                         ('newgrad', lambda h: net.cost_new(h, Xtr, T, True), 50)]:
        t = time.perf_counter()
        for _ in range(n): fn(H)
        res['cost_' + route] = (time.perf_counter() - t) / n
    np.savez(f'results/{DS}_val.npz', **res, n_val=len(Xva), n_tr=len(Xtr))
    print(DS, res)
