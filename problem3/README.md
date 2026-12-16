# Problem 3: parallel performance with communication cost

Source code for Problem 3 (3) of the final report of *Advanced Course in High Performance
Computing* (University of Tsukuba, 2026). Parts (1) and (2) are written answers in the report.

Author: Ifty Rashedul Arefin (202620721)

## Model

A problem of 1 TFLOP (10^12 floating-point operations) takes 200 s on one processor. The
computation parallelizes perfectly, and communication costs 0.2 N^2 s on N processors:

```
T(N) = 200 / N + 0.2 N^2          [s]
E(N) = T(1) / (N T(N)) x 100      [%]
P(N) = 10^12 / T(N) / 10^6        [MFLOPS]
```

## Run

```sh
cd problem3
python3 parallel_model.py
```

## Result (`results/parallel_model.txt`)

| N | T(N) [s] | E(N) [%] | P(N) [MFLOPS] |
|---:|---:|---:|---:|
| 1 | 200.0 | 100.0 | 5,000.0 |
| 2 | 100.8 | 99.2 | 9,920.6 |
| 5 | 45.0 | 88.9 | 22,222.2 |
| 10 | 40.0 | 50.0 | 25,000.0 |
| 100 | 2,002.0 | 0.1 | 499.5 |

The time is shortest at N = 8 (37.8 s, 26,455 MFLOPS); dT/dN = 0 gives N^3 = 500.
