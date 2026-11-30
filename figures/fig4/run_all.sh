#!/bin/bash
# Reproduce every Fig. 4 data file (single-threaded, as Fig. 3).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
python3 validate.py
python3 run_training.py overlap val
python3 run_training.py overlap pso_new
python3 run_training.py overlap adam
python3 size_sweep.py
python3 size_sweep.py trace_row
python3 run_training.py overlap pso_old
