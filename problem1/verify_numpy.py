"""Independent check of the C FFT against NumPy, and NumPy's own FFT timing.

Reads results/x.bin and results/y_stockham4.bin written by ./fft
(65536 double-complex values each, interleaved re/im).
"""
import timeit

import numpy as np

x = np.fromfile("results/x.bin", dtype=np.complex128)
y_c = np.fromfile("results/y_stockham4.bin", dtype=np.complex128)
n = x.size

y_np = np.fft.fft(x)
err = np.linalg.norm(y_c - y_np) / np.linalg.norm(y_np)
print(f"n = {n}: relative L2 difference C (Stockham radix-4) vs numpy.fft.fft = {err:.2e}")

reps = 200
times = np.array(timeit.repeat(lambda: np.fft.fft(x), number=reps, repeat=21)) / reps
t = np.median(times)
print(f"numpy {np.__version__} np.fft.fft: min {times.min()*1e6:.2f} us, "
      f"median {t*1e6:.2f} us, {5*n*np.log2(n)/t*1e-9:.3f} GFLOPS")
