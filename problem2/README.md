# Problem 2: cache blocking and padding for C = AB

Source code for Problem 2 of the final report of *Advanced Course in High Performance
Computing* (University of Tsukuba, 2026).

Author: Ifty Rashedul Arefin (202620721)

## Problem

A CPU has a 12-way set-associative 1.5 MiB cache with 64-byte lines. C = AB is computed for
131,072 x 131,072 (2^17) double-precision matrices. Square sub-matrices of A, B and C should be
kept in the cache. Find (1) the best and maximum sub-matrix size and (2) the best and minimum
padding p, where an N x N matrix is stored as `A[N][N+p]` and all three matrices use the same p.

## Answer

| | Value | Reason |
|---|---|---|
| Cache sets | 2048 | 1.5 MiB / 64 B = 24,576 lines, / 12 ways |
| Sub-matrix size | **256 x 256** | 3 x 256^2 x 8 B = 1.5 MiB, exactly the cache size (4 lines per set from each matrix) |
| Padding | **p = 64** doubles (512 B, 8 lines) | p must be a multiple of 8 (line-aligned rows), and the row shift p/8 lines must be at least 8 so that the 32-line rows of a block cover every set exactly 4 times |

Without padding a row is 1 MiB = 8 x 128 KiB (the size of one way), so all 256 rows of a block
map to the same 32 sets and only 12 rows can stay in the cache.

## Program

`cachesim.c` checks the answer in two ways for every padding p:

1. it counts how many lines of the three 256 x 256 blocks fall into each of the 2048 sets;
2. it simulates a 12-way LRU cache while running the block product C_IJ += A_IK B_KJ twice.
   If the blocks fit, the second pass has no misses.

```sh
cd problem2
make            # builds ./cachesim
./cachesim      # 256 x 256 blocks
./cachesim 264  # 264 x 264 blocks (too large for the cache)
make run        # writes both outputs to results/
```

Result for 256 x 256 blocks (from `results/cachesim_256.txt`):

| p | max lines in a set | pass-2 misses |
|---:|---:|---:|
| 0 | 512 | 2,113,536 |
| 8 | 64 | 2,073,973 |
| 32 | 16 | 16,032 |
| 56 | 15 | 13,902 |
| **64** | **12** | **0** |
| 256 | 12 | 0 |
| 512 | 16 | 8,192 |

The smallest padding that fits is p = 64. All fitting paddings up to 2048 are multiples of 64
that are not multiples of 512 (64, 128, ..., 448, 576, ...). With 264 x 264 blocks no padding
fits, because the blocks need 26,136 lines and the cache has 24,576.
