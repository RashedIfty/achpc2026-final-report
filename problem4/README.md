# Problem 4: matrix-matrix multiplication

Source code for Problem 4 of the final report of *Advanced Course in High Performance
Computing* (University of Tsukuba, 2026): C = AB in double precision, written from scratch
without BLAS or any other matrix library.

Author: Ifty Rashedul Arefin (202620721)

## Files

| File | Content |
|---|---|
| `mm.c` | all versions, timing (`clock_gettime`) and a Freivalds check of the result |
| `peak.c` | measured peak FP64 throughput (independent NEON FMA chains per thread) |
| `clock.c` | effective clock frequency (chain of dependent integer additions) |
| `Makefile` | `make` builds `mm`, `peak` and `clock` (OpenMP via Homebrew libomp on macOS) |
| `run_all.sh` | builds everything, runs all measurements, writes `results/` |

## Versions in `mm.c`

| Version | Technique |
|---|---|
| naive | i-j-k triple loop |
| ikj | loop order i-k-j (unit stride, vectorized by the compiler) |
| tiled | i-k-j over 64 x 64 tiles |
| packed | GotoBLAS/BLIS blocking (KC = 512, MC = 64, NC = 2048), packed panels of A and B, 4 x 8 register-blocked NEON micro-kernel (16 FMAs per 6 loads) |
| packed+OpenMP | the packed version on all cores (dynamic schedule; on macOS the threads request the highest QoS) |

Performance is computed as (2n^3 - n^2) / t.

## Build and run

```sh
cd problem4
make                       # needs: brew install libomp (on macOS)
./clock                    # clock frequency
./peak                     # measured FP64 peak for 1..8 threads
./mm                       # all versions, n = 256 ... 4096
./mm omp 1024 2048         # only the OpenMP version
OMP_NUM_THREADS=4 ./mm omp 2048
./run_all.sh               # everything, with cool-down pauses; output in results/
```

## Results (Apple M3, MacBook Air; cores ran at 2.15 GHz during all measurements)

Theoretical peak of one performance core: 16 flops/cycle x 2.15 GHz = 34.4 GFLOPS.
Measured peak with `peak.c` (best of three runs, `results/peak_run*.txt`): 33.9 GFLOPS on one thread,
136.3 GFLOPS on 4 threads (the 4 performance cores) and 208.6 GFLOPS on 8 threads. Single runs can be
much lower when other programs interrupt the threads, so only the best of several runs is used.

| Version | n = 256 | 512 | 1024 | 2048 | 4096 | % of peak |
|---|---:|---:|---:|---:|---:|---:|
| naive | 1.46 | 1.21 | 1.13 | | | 3 to 4 |
| ikj | 8.63 | 8.61 | 8.56 | 8.49 | | 25 |
| tiled | 8.21 | 7.06 | 6.15 | 6.96 | 6.61 | 18 to 24 |
| **packed (1 thread)** | 32.29 | **33.02** | 32.37 | 31.64 | 31.74 | **92 to 96** |
| **packed+OpenMP (8)** | 99.37 | **171.91** | 160.04 | 154.13 | 90.70 | 43 to 82 (of 208.6) |

GFLOPS, best run (`results/mm.txt`). All results pass the check with a relative error below 5e-15.
