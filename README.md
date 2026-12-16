# ACHPC 2026 final report: source code

Code for the final report of *Advanced Course in High Performance Computing*
(University of Tsukuba, 2026).

Author: Ifty Rashedul Arefin (202620721)

| Folder | Problem |
|---|---|
| [`problem1/`](problem1/) | Operation counts of the DFT and FFT, FFT implementations in C, and timing of a 65536-point double-complex FFT |
| [`problem2/`](problem2/) | Cache blocking for C = AB: largest sub-matrix and smallest padding for a 12-way 1.5 MiB cache, checked with a cache simulator |
| [`problem3/`](problem3/) | Parallel performance model with communication cost: T(N), E(N) and P(N) for N = 2, 5, 10, 100 |
| [`problem4/`](problem4/) | Matrix-matrix multiplication from scratch in C: loop order, packing, NEON micro-kernel and OpenMP, compared with the measured peak |

Each folder has its own README with build instructions and results.
