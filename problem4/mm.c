/*
 * mm.c -- Matrix-matrix multiplication C = A B in double precision, written from scratch
 *
 * ACHPC 2026 final report, Problem 4 (Advanced Course in High Performance Computing)
 * Author: Ifty Rashedul Arefin (202620721), University of Tsukuba
 *
 * Versions (no BLAS or other matrix library is used):
 *   naive          i-j-k triple loop (dot product, B is read along a column)
 *   ikj            i-k-j loop order (unit-stride inner loop, vectorized by the compiler)
 *   tiled          i-k-j with cache blocking in T x T tiles
 *   packed         GotoBLAS/BLIS-style blocking (NC, KC, MC) with packed panels of A and B and
 *                  a 4 x 8 register-blocked micro-kernel using Arm NEON FMA instructions
 *   packed+OpenMP  the packed version, parallelized with OpenMP
 *
 * Matrices are n x n, row major, with n a multiple of 8.
 * Performance = (2 n^3 - n^2) / time.  The result is checked with Freivalds' test.
 *
 * Build: make          Run: ./mm [n ...]   or   ./mm omp [n ...]   (only packed+OpenMP)
 *                      OMP_NUM_THREADS sets the number of threads of packed+OpenMP
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE /* for pthread_set_qos_class_self_np */
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __APPLE__
#include <pthread.h>
#include <sys/qos.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define HAVE_NEON 1
#endif

#define MR 4      /* micro-kernel rows    (register block of C: MR x NR) */
#define NR 8      /* micro-kernel columns                                */
/* Block sizes (can be changed at compile time, e.g. -DKC=512)                              */
#ifndef KC
#define KC 512    /* depth of a packed panel: B micro-panel KC x NR = 32 KiB (L1) */
#endif
#ifndef MC
#define MC 64     /* rows of a packed A block: MC x KC = 256 KiB (L2)              */
#endif
#ifndef NC
#define NC 2048   /* columns of a packed B block: KC x NC = 8 MiB (L2)             */
#endif
#ifndef TILE
#define TILE 64   /* tile size of the tiled version                                */
#endif

typedef void (*mm_fn)(int n, const double *A, const double *B, double *C);

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double *alloc(size_t count)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, count * sizeof(double)) != 0) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static int imin(int a, int b) { return a < b ? a : b; }

/* ---------------------------------------------------------------------------------------- */
/* 1. Naive i-j-k                                                                            */
/* ---------------------------------------------------------------------------------------- */
static void mm_naive(int n, const double *A, const double *B, double *C)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = s;
        }
}

/* ---------------------------------------------------------------------------------------- */
/* 2. Loop order i-k-j: the inner loop runs along rows of B and C with unit stride           */
/* ---------------------------------------------------------------------------------------- */
static void mm_ikj(int n, const double *restrict A, const double *restrict B, double *restrict C)
{
    memset(C, 0, sizeof(double) * (size_t)n * n);
    for (int i = 0; i < n; i++) {
        double *c = C + (size_t)i * n;
        for (int k = 0; k < n; k++) {
            const double a = A[(size_t)i * n + k];
            const double *b = B + (size_t)k * n;
            for (int j = 0; j < n; j++) c[j] += a * b[j];
        }
    }
}

/* ---------------------------------------------------------------------------------------- */
/* 3. Cache blocking: work on TILE x TILE sub-matrices that stay in the cache                 */
/* ---------------------------------------------------------------------------------------- */
static void mm_tiled(int n, const double *restrict A, const double *restrict B, double *restrict C)
{
    memset(C, 0, sizeof(double) * (size_t)n * n);
    for (int ii = 0; ii < n; ii += TILE)
        for (int kk = 0; kk < n; kk += TILE)
            for (int jj = 0; jj < n; jj += TILE)
                for (int i = ii; i < imin(ii + TILE, n); i++) {
                    double *c = C + (size_t)i * n;
                    for (int k = kk; k < imin(kk + TILE, n); k++) {
                        const double a = A[(size_t)i * n + k];
                        const double *b = B + (size_t)k * n;
                        for (int j = jj; j < imin(jj + TILE, n); j++) c[j] += a * b[j];
                    }
                }
}

/* ---------------------------------------------------------------------------------------- */
/* 4. Packed panels and a register-blocked micro-kernel                                      */
/* ---------------------------------------------------------------------------------------- */
/* Copy an mc x kc block of A into panels of MR rows: Ap[panel][k][r], contiguous in k.     */
static void pack_A(int mc, int kc, const double *A, int lda, double *Ap)
{
    for (int i0 = 0; i0 < mc; i0 += MR)
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++) *Ap++ = A[(size_t)(i0 + r) * lda + k];
}

/* Copy a kc x NR micro-panel of B: Bp[k][c], contiguous in k.                              */
static void pack_B_panel(int kc, const double *B, int ldb, double *Bp)
{
    for (int k = 0; k < kc; k++) memcpy(Bp + (size_t)k * NR, B + (size_t)k * ldb, NR * sizeof(double));
}

/* C[0:MR, 0:NR] += Ap(MR x kc) * Bp(kc x NR). The 4 x 8 block of C is kept in 16 NEON
 * registers (2 doubles each); every k step does 16 FMAs on 6 loads.                         */
static inline void kernel(int kc, const double *restrict a, const double *restrict b,
                          double *restrict c, int ldc)
{
#ifdef HAVE_NEON
    float64x2_t acc[MR][NR / 2];
    for (int r = 0; r < MR; r++)
        for (int v = 0; v < NR / 2; v++) acc[r][v] = vld1q_f64(c + (size_t)r * ldc + 2 * v);
    for (int k = 0; k < kc; k++) {
        const float64x2_t b0 = vld1q_f64(b), b1 = vld1q_f64(b + 2);
        const float64x2_t b2 = vld1q_f64(b + 4), b3 = vld1q_f64(b + 6);
        const float64x2_t a01 = vld1q_f64(a), a23 = vld1q_f64(a + 2);
#define ROW(r, av, lane)                                      \
    acc[r][0] = vfmaq_laneq_f64(acc[r][0], b0, av, lane);     \
    acc[r][1] = vfmaq_laneq_f64(acc[r][1], b1, av, lane);     \
    acc[r][2] = vfmaq_laneq_f64(acc[r][2], b2, av, lane);     \
    acc[r][3] = vfmaq_laneq_f64(acc[r][3], b3, av, lane);
        ROW(0, a01, 0)
        ROW(1, a01, 1)
        ROW(2, a23, 0)
        ROW(3, a23, 1)
#undef ROW
        a += MR;
        b += NR;
    }
    for (int r = 0; r < MR; r++)
        for (int v = 0; v < NR / 2; v++) vst1q_f64(c + (size_t)r * ldc + 2 * v, acc[r][v]);
#else /* portable version for other CPUs */
    double acc[MR][NR];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < NR; j++) acc[r][j] = c[(size_t)r * ldc + j];
    for (int k = 0; k < kc; k++, a += MR, b += NR)
        for (int r = 0; r < MR; r++)
            for (int j = 0; j < NR; j++) acc[r][j] += a[r] * b[j];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < NR; j++) c[(size_t)r * ldc + j] = acc[r][j];
#endif
}

/* Loop structure of GotoBLAS/BLIS: jc (NC) -> pc (KC, pack B) -> ic (MC, pack A) -> jr -> ir. */
static void mm_packed_impl(int n, const double *A, const double *B, double *C, int parallel)
{
    memset(C, 0, sizeof(double) * (size_t)n * n);
    double *Bp = alloc((size_t)KC * NC);
    for (int jc = 0; jc < n; jc += NC) {
        const int nc = imin(NC, n - jc);
        for (int pc = 0; pc < n; pc += KC) {
            const int kc = imin(KC, n - pc);
#pragma omp parallel for schedule(static) if (parallel)
            for (int j0 = 0; j0 < nc; j0 += NR)
                pack_B_panel(kc, B + (size_t)pc * n + jc + j0, n, Bp + (size_t)j0 * kc);
#pragma omp parallel if (parallel)
            {
                double *Ap = alloc((size_t)MC * KC); /* private to each thread */
#pragma omp for schedule(dynamic)
                for (int ic = 0; ic < n; ic += MC) {
                    const int mc = imin(MC, n - ic);
                    pack_A(mc, kc, A + (size_t)ic * n + pc, n, Ap);
                    for (int jr = 0; jr < nc; jr += NR)
                        for (int ir = 0; ir < mc; ir += MR)
                            kernel(kc, Ap + (size_t)ir * kc, Bp + (size_t)jr * kc,
                                   C + (size_t)(ic + ir) * n + jc + jr, n);
                }
                free(Ap);
            }
        }
    }
    free(Bp);
}

static void mm_packed(int n, const double *A, const double *B, double *C) { mm_packed_impl(n, A, B, C, 0); }
static void mm_packed_omp(int n, const double *A, const double *B, double *C) { mm_packed_impl(n, A, B, C, 1); }

/* ---------------------------------------------------------------------------------------- */
/* Check (Freivalds): for a random x, C x must equal A (B x). Costs O(n^2).                  */
/* ---------------------------------------------------------------------------------------- */
static double check(int n, const double *A, const double *B, const double *C)
{
    double *x = alloc(n), *y = alloc(n), *z = alloc(n), *w = alloc(n);
    for (int i = 0; i < n; i++) x[i] = 2.0 * drand48() - 1.0;
    for (int pass = 0; pass < 3; pass++) {
        const double *M = pass == 0 ? B : pass == 1 ? A : C;
        const double *in = pass == 1 ? y : x;
        double *out = pass == 0 ? y : pass == 1 ? z : w;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += M[(size_t)i * n + k] * in[k];
            out[i] = s;
        }
    }
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        num += (w[i] - z[i]) * (w[i] - z[i]);
        den += z[i] * z[i];
    }
    free(x); free(y); free(z); free(w);
    return sqrt(num / den);
}

int main(int argc, char **argv)
{
    static const struct {
        const char *name;
        mm_fn f;
        int max_n; /* largest n to run (the slow versions would take minutes) */
    } methods[] = {
        {"naive", mm_naive, 1024},
        {"ikj", mm_ikj, 2048},
        {"tiled", mm_tiled, 4096},
        {"packed (1 thread)", mm_packed, 8192},
        {"packed+OpenMP", mm_packed_omp, 8192},
    };
    int sizes[16] = {256, 512, 1024, 2048, 4096}, nsizes = 5;
    int first = 1, only_omp = 0; /* "./mm omp n ..." runs only the OpenMP version */
    if (argc > 1 && strcmp(argv[1], "omp") == 0) {
        only_omp = 1;
        first = 2;
    }
    if (argc > first) {
        nsizes = 0;
        for (int i = first; i < argc && nsizes < 16; i++) sizes[nsizes++] = atoi(argv[i]);
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#ifdef __APPLE__
    /* Ask macOS to run all OpenMP threads with the highest QoS so that they prefer the
     * performance cores of the Apple M3 (4 performance + 4 efficiency cores). */
#pragma omp parallel
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
#endif
    printf("MR x NR = %d x %d, KC = %d, MC = %d, NC = %d, TILE = %d, OpenMP threads = %d\n\n", MR, NR,
           KC, MC, NC, TILE, threads);
    printf("%6s  %-18s %6s %12s %12s %10s %10s\n", "n", "version", "runs", "best [s]", "median [s]",
           "GFLOPS", "check");

    for (int s = 0; s < nsizes; s++) {
        const int n = sizes[s];
        if (n <= 0 || n % 8 != 0) {
            fprintf(stderr, "n = %d skipped: n must be a positive multiple of 8\n", n);
            continue;
        }
        const double flops = 2.0 * n * (double)n * n - (double)n * n; /* 2 n^3 - n^2 */
        double *A = alloc((size_t)n * n), *B = alloc((size_t)n * n), *C = alloc((size_t)n * n);
        srand48(n);
        for (size_t i = 0; i < (size_t)n * n; i++) {
            A[i] = 2.0 * drand48() - 1.0;
            B[i] = 2.0 * drand48() - 1.0;
        }
        for (size_t m = 0; m < sizeof methods / sizeof methods[0]; m++) {
            if (n > methods[m].max_n || (only_omp && methods[m].f != mm_packed_omp)) continue;
            double t[32];
            int runs = 0;
            double total = 0.0;
            do { /* at least 3 runs and 1 s in total, at most 20 runs; one run if it takes > 5 s */
                const double t0 = now();
                methods[m].f(n, A, B, C);
                t[runs] = now() - t0;
                total += t[runs++];
            } while (runs < 20 && t[0] < 5.0 && (runs < 3 || total < 1.0));
            for (int i = 1; i < runs; i++) /* insertion sort to get best and median */
                for (int j = i; j > 0 && t[j] < t[j - 1]; j--) {
                    const double tmp = t[j]; t[j] = t[j - 1]; t[j - 1] = tmp;
                }
            printf("%6d  %-18s %6d %12.4f %12.4f %10.2f %10.1e\n", n, methods[m].name, runs, t[0],
                   t[runs / 2], flops / t[0] * 1e-9, check(n, A, B, C));
            fflush(stdout);
        }
        free(A); free(B); free(C);
    }
    return 0;
}
