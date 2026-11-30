# Rank-one Liouvillian inversion for nonequilibrium steady states

Code and figures for the paper *Exact Rank-One Inversion for Nonequilibrium Steady States of
Source-Driven Open Quantum Networks* (in preparation, target: J. Chem. Theory Comput.).

When excitations are injected from a vacuum state into a source state ρ₀ and later return to
the vacuum, the Liouvillian depends on ρ₀ only through a rank-one term,
ℒ(ρ₀) = A + γ|ρ₀⟩⟩⟨⟨0|. The excited part of the steady state is then
ρ_exc = (−A_ee)⁻¹ρ₀ / (τ + 1/γ), with τ = Tr[(−A_ee)⁻¹ρ₀]. A_ee does not depend on ρ₀ or γ,
so it is factorized once and reused for every source.

## Layout

```
code/rankone/      the method: Liouvillian builder, factor-once solver, adjoint forms,
                   reference solvers (trace-row, SVD/eig null space, shift-invert, propagation),
                   high-precision mpmath reference, model networks, figure style
code/tests/        unit tests for every identity used in the paper
figures/fig1/      Fig. 1 — theoretical operation count (params.json holds every constant)
figures/fig3/      Fig. 3 — measured accuracy vs stiffness and runtimes
                   data3a.py (accuracy), bench3bc.py (runtimes), make3.py (plot)
figures/fig4/      Fig. 4 — training a quantum classification network, old vs rank-one route
                   fig4lib.py (both routes + data), validate.py (cross-check),
                   run_training.py and size_sweep.py (data), make4.py (plot),
                   results/ (the data shown in the paper)
```

Fig. 2 of the paper (block structure of the Liouvillian) is a schematic with no data,
so it has no folder here.

## Reproduce

```bash
pip install -r requirements.txt
cd code && python -m pytest -q tests
cd ../figures/fig1 && python make1.py
cd ../fig3 && python data3a.py && python bench3bc.py && python make3.py
```

### Fig. 4

Fig. 4 also uses [QTN_Library](https://github.com/ShmueLorber/QTN_Library) (Hamiltonian,
Liouvillian and cost of the published QCN model). Clone it **next to** this repository and
check out the version the paper's results were produced with (v1.0):

```bash
git clone https://github.com/ShmueLorber/QTN_Library.git
cd QTN_Library && git checkout v1.0 && cd ..
```

```
some-folder/
├── QTN_Library/
└── rank-1-method/
```

To keep it elsewhere, set the environment variable `QTN_LIBRARY` to its path.
Then, from `figures/fig4`:

```bash
bash run_all.sh      # regenerates every file in results/ (long: includes the slow old route)
python make4.py      # plots fig4.pdf from results/
```

`python size_sweep.py trace_row` times only the standard sparse route (trace-row replacement,
a new sparse LU for every training vector) against the rank-one route, and writes
`results/size_sweep_trace_row.npz` without touching the Fig. 4(c) data.

`results/` already holds the paper's data, so `python make4.py` alone redraws the figure.
On Windows without bash, run the `python` lines of `run_all.sh` one by one, after setting
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

Figures are rendered through pdflatex (matplotlib pgf backend) with Helvetica + sansmath,
so a TeX installation with `helvet`, `sansmath` and `xcolor` is required.
Benchmarks run single-threaded (`OMP_NUM_THREADS=1`); the machine used is recorded in
`figures/fig3/hardware.json`.

## Notation

N sites, d = N+1 (vacuum + sites), D = d² Liouville-space dimension, N_ψ number of sources,
n_in input sites, n_h hidden sites, ℒ Liouvillian.
