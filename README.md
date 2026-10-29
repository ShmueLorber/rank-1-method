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
figures/fig2/      Fig. 2 — measured accuracy vs stiffness and runtimes
                   data2a.py (accuracy), bench2bc.py (runtimes), make2.py (plot)
```

## Reproduce

```bash
pip install numpy scipy matplotlib mpmath pytest
cd code && python -m pytest -q tests
cd ../figures/fig1 && python make1.py
cd ../fig2 && python data2a.py && python bench2bc.py && python make2.py
```

Figures are rendered through pdflatex (matplotlib pgf backend) with Helvetica + sansmath,
so a TeX installation with `helvet`, `sansmath` and `xcolor` is required.
Benchmarks run single-threaded (`OMP_NUM_THREADS=1`); the machine used is recorded in
`figures/fig2/hardware.json`.

## Notation

N sites, d = N+1 (vacuum + sites), D = d² Liouville-space dimension, N_ψ number of sources,
n_in input sites, n_h hidden sites, ℒ Liouvillian.
