"""Problem 3 (3): execution time, efficiency and performance with a communication cost.

ACHPC 2026 final report, Problem 3 (Advanced Course in High Performance Computing)
Author: Ifty Rashedul Arefin (202620721), University of Tsukuba

Model (from the problem):
    work                 W    = 1 TFLOP = 1e12 floating-point operations
    one processor        T(1) = 200 s  (no communication)
    N processors         T(N) = 200 / N + 0.2 * N**2   [s]
                                (perfectly parallel computation + communication cost)
    efficiency           E(N) = T(1) / (N * T(N))        (speedup divided by N)
    performance          P(N) = W / T(N)                 [MFLOPS = 1e6 FLOP/s]
"""

W = 1e12      # FLOP
T1 = 200.0    # s


def t_comp(n):
    return T1 / n


def t_comm(n):
    return 0.2 * n * n if n > 1 else 0.0


def T(n):
    return t_comp(n) + t_comm(n)


def row(n):
    t = T(n)
    return n, t_comp(n), t_comm(n), t, T1 / t, 100.0 * T1 / (n * t), W / t / 1e6


def main():
    hdr = f"{'N':>4} {'T_comp[s]':>10} {'T_comm[s]':>10} {'T(N)[s]':>10} {'speedup':>8} {'E(N)[%]':>9} {'P(N)[MFLOPS]':>13}"
    print("Cases asked in the problem (N = 1 is the single-processor reference):")
    print(hdr)
    for n in (1, 2, 5, 10, 100):
        print("{:>4d} {:>10.3f} {:>10.3f} {:>10.3f} {:>8.3f} {:>9.3f} {:>13.1f}".format(*row(n)))

    # Number of processors with the shortest time: dT/dN = -200/N^2 + 0.4 N = 0  ->  N^3 = 500
    n_real = (T1 / 0.4) ** (1.0 / 3.0)
    best = min(range(1, 101), key=T)
    print(f"\ndT/dN = 0 at N = (200/0.4)^(1/3) = {n_real:.3f}; best integer N = {best}")
    print(hdr)
    for n in range(1, 21):
        print("{:>4d} {:>10.3f} {:>10.3f} {:>10.3f} {:>8.3f} {:>9.3f} {:>13.1f}".format(*row(n)))


if __name__ == "__main__":
    main()
