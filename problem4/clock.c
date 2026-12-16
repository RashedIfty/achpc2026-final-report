/*
 * clock.c -- Effective clock frequency of the core running this program
 *
 * ACHPC 2026 final report, Problem 4 (Advanced Course in High Performance Computing)
 * Author: Ifty Rashedul Arefin (202620721), University of Tsukuba
 *
 * A chain of dependent integer additions executes one addition per cycle, so the number of
 * additions per second equals the clock frequency. arm64 only (inline assembly).
 *
 * Build: make clock      Run: ./clock
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(void)
{
    for (int rep = 0; rep < 3; rep++) {
        long x = 0;
        const long iters = 20000000;
        const double t0 = now();
        for (long i = 0; i < iters; i++)
            __asm__ volatile(".rept 100\n add %0, %0, #1\n .endr\n" : "+r"(x));
        const double t = now() - t0;
        printf("run %d: %.3f GHz\n", rep + 1, (double)iters * 100.0 / t * 1e-9);
    }
    return 0;
}
