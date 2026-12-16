/*
 * peak.c -- Measured peak FP64 throughput of the CPU cores (NEON FMA)
 *
 * ACHPC 2026 final report, Problem 4 (Advanced Course in High Performance Computing)
 * Author: Ifty Rashedul Arefin (202620721), University of Tsukuba
 *
 * Every thread runs CH independent chains v = v + x * y with 128-bit FMA instructions
 * (2 doubles, 2 flops each), so the FMA units never wait for a previous result.
 * Each thread measures its own rate; the sum of the rates is the throughput of the chip.
 *
 * Build: make peak       Run: ./peak
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#include <pthread.h>
#include <sys/qos.h>
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <arm_neon.h>
#include <omp.h>
#include <stdio.h>
#include <time.h>

#define CH 24          /* independent FMA chains (enough to hide the FMA latency) */
#define ITERS 50000000L

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Returns the rate of the calling thread in GFLOPS. */
static double fma_rate(double *sink)
{
    float64x2_t v[CH];
    const float64x2_t x = vdupq_n_f64(0.9999999), y = vdupq_n_f64(1e-7);
    for (int c = 0; c < CH; c++) v[c] = vdupq_n_f64(1.0 + 0.001 * c);
    const double t0 = now();
    for (long it = 0; it < ITERS; it++)
        for (int c = 0; c < CH; c++) v[c] = vfmaq_f64(v[c], x, y); /* v is the accumulator */
    const double t = now() - t0;
    double s = 0.0;
    for (int c = 0; c < CH; c++) s += vgetq_lane_f64(v[c], 0) + vgetq_lane_f64(v[c], 1);
    *sink += s; /* keep the result alive */
    return (double)ITERS * CH * 4.0 / t * 1e-9;
}

int main(void)
{
    const int maxt = omp_get_num_procs();
    double sink = 0.0;
#ifdef __APPLE__ /* same thread placement as mm.c: prefer the performance cores */
#pragma omp parallel num_threads(maxt)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    printf("%7s %12s %12s %12s\n", "threads", "sum [GFLOPS]", "min/thread", "max/thread");
    for (int nt = 1; nt <= maxt; nt++) {
        double rate[64] = {0};
#pragma omp parallel num_threads(nt) reduction(+ : sink)
        rate[omp_get_thread_num()] = fma_rate(&sink);
        double sum = 0.0, lo = 1e30, hi = 0.0;
        for (int i = 0; i < nt; i++) {
            sum += rate[i];
            if (rate[i] < lo) lo = rate[i];
            if (rate[i] > hi) hi = rate[i];
        }
        printf("%7d %12.2f %12.2f %12.2f\n", nt, sum, lo, hi);
    }
    if (sink == 12345.0) printf("%f\n", sink);
    return 0;
}
