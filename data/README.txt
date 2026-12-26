Prosanto Bhakta | Free-fermion chain | Local reproduction, December 2026

Scope
Original notebook source: https://github.com/proshant45/undergraduate-thesis/tree/main/notebooks
The thesis follows Kehrein (2024), DOI 10.1103/PhysRevB.109.224308.
The notebook extracts retain the original zero-based cell indices. Only the
necessary code is included. Fermionic cells 1, 2 and 4 supply the dense
solver, observables and continuum quadrature. Cell 3 in the original notebook
defines the grids for Figures 4 (linear panel), 5 and 6. Here these grids
are specified directly in reproduce.py. The original notebook code is MIT
licensed (LICENSE.txt). The six-site MPS example is a later tutorial exercise.
The tridiagonal implementation, diagnostics, figures and notes were prepared
with AI assistance for the portfolio after the thesis. These are new runs,
not archived outputs or claims that the diagnostics were in the thesis.

Version 1.2 updates the simulation cache, saved model checks and entropy
calls. Both PageCurveSimulation.reyni_entropy(C_sys) and the instance
method work. After changing model parameters, run again or load matching
results before saving. The six reference tables are unchanged from 1.1.

The grid includes t=51 and the six-site benchmark measures the
final state after each complete time step. Use a fresh results directory and both
notebook extracts from this release.

Run from the extracted directory with Python 3.11.15 on Linux.
Only execute trusted code. Both scripts execute selected notebook cells.
Use normal Python without -O so verification assertions remain enabled.

  python -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements.txt
  export OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
  python reproduce.py notebooks results
  python check.py notebooks results

Allow about a minute on the test machine after installation. Peak resident
memory was about 0.9 GiB for reproduce.py. Allow several GiB for other BLAS
implementations. The check script also produces bandwidth.csv. Compare the
data with the reference CSVs in reference/ using:
  python compare.py

Method
The system starts filled, bath empty. System hopping and hbar are one.
For C0 = diag(I_M,0), only the first M rows and columns of U are required:
C_system = U_SS U_SS^dagger. A real symmetric tridiagonal eigensolver
replaces dense diagonalisation. Entropy from eigenvalues is checked against
squared singular values of U_SS. For every original series, check.py compares
the largest sampled discrepancy with a dense 500-bath calculation at that
time (a shorter bath for the long runs). This is a spot check, not a test
of the smaller bath at late times. All logarithms are natural.

Data
curves.csv: 400 coupling samples (Fig. 5) and 800 size samples (Fig. 4).
bath.csv: 875 samples for Fig. 6, bath hopping 1. Use the numerical column.
controls.csv: 32 matched scaled times at N=500,1000, bath hopping 5.
grid.csv: 205 points, t=0 to 51 in steps of 0.25, N=1000.
Those four tables share columns M, N, g, bath hopping, time t,
tau = 4 g^2 t / [(M+1) bath], numerical entropy per site, remaining
fraction, independent-mode entropy per site, entropy per site after
dropping off-diagonal terms in the isolated-chain sine basis, and mode
entropy at a scaled time giving the same remaining fraction as the numerical
calculation. The last column uses root finding, not a new physical time.
bandwidth.csv: six dense checks at t=5000/199 with g^2/bath=1/16.
benchmark.csv: 61 rows of total subsystem entropy in nats (not per site).
Two filled sites, four empty, hopping 1, g=0.5, V=0, dt=0.04, chi_max=16.
Methods are full state vector, correlations, then TEBD.

Checkpoints (allow roundoff)
Continuum peak 0.52534054, finite 50-mode peak 0.53583666.
M=50, N=10000, g=0.5, bath=4 at t=25.12562814: numerical 0.14861711,
diagonal 0.20070193, mode estimate 0.20934818. At t=241.20603:
highest numerical sample 0.53232989. At 40% emission the interpolated
spread over four sizes is 0.01915. Six-site TEBD maximum absolute
difference from the correlation solver is approximately 0.000690.
