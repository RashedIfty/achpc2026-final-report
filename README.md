# FFT implementations in C (ACHPC 2026, Problem 1)

Source code for Problem 1 of the final report of *Advanced Course in High Performance
Computing* (University of Tsukuba, 2026): count the operations of a 64-point DFT and FFT, write
an FFT program, and time a 65536-point double-complex FFT.

Author: Ifty Rashedul Arefin (202620721)

## What is in `fft.c`

All versions compute the forward transform y(k) = sum_j x(j) w^(jk), w = exp(-2 pi i / n), on
interleaved double-complex data, without scaling.

| Function | Algorithm |
|---|---|
| `dft_naive` | direct O(n^2) DFT, used as the reference |
| `fft_recursive` | recursive radix-2 decimation-in-time FFT |
| `fft_iter_r2` | iterative radix-2 Cooley-Tukey FFT (bit-reversal gather, in-place butterflies) |
| `fft_stockham2` | radix-2 Stockham autosort FFT (no bit reversal) |
| `fft_stockham4` | radix-4 Stockham autosort FFT (one radix-2 pass first when log2 n is odd) |
| `vdsp_*` | Apple Accelerate `vDSP_fft_zopD`, for comparison (macOS only) |

Built with `-DCOUNT_OPS`, the program counts every real multiplication and addition instead of
timing.

## Build and run

```sh
make              # builds ./fft and ./fft_count
./fft_count       # operation counts for n = 64 and n = 1024
./fft             # check all versions against the DFT and time n = 65536
./fft scale       # time n = 2^10 ... 2^22
./run_all.sh      # all of the above plus -O0/-O2 builds and the NumPy check; output in results/
```

On Linux the vDSP reference is left out automatically. `verify_numpy.py` needs NumPy.

## Results (Apple M3, MacBook Air, one core, `-O3 -mcpu=native`)

Operation counts for n = 64:

| Algorithm | Real multiplications | Real additions | Total |
|---|---:|---:|---:|
| DFT | 16,384 | 16,256 | 32,640 |
| Radix-2 FFT | 768 | 1,152 | 1,920 |
| Radix-4 FFT | 576 | 1,056 | 1,632 |

65536-point double-complex FFT (median of 101 batches):

| Version | Time | GFLOPS (5 n log2 n / t) | Speedup vs. DFT |
|---|---:|---:|---:|
| Direct DFT | 8.57 s | 4.01 | 1 |
| Recursive radix-2 | 1303.5 us | 4.02 | 6,574 |
| Iterative radix-2 | 957.2 us | 5.48 | 8,953 |
| Stockham radix-2 | 797.3 us | 6.58 | 10,748 |
| **Stockham radix-4** | **560.9 us** | **9.35** | **15,278** |
| vDSP (incl. format conversion) | 819.8 us | 6.40 | 10,454 |
| NumPy 2.5.4 `np.fft.fft` | 1052.5 us | 4.98 | 8,142 |

The radix-4 result agrees with `numpy.fft.fft` to a relative L2 difference of 5.4e-16. The raw
outputs, including the scaling run and the machine details, are in `results/`.
