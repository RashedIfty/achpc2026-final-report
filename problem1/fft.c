/*
 * fft.c -- Discrete Fourier transform and FFT implementations with a benchmark
 *
 * ACHPC 2026 final report, Problem 1 (Advanced Course in High Performance Computing)
 * Author: Ifty Rashedul Arefin (202620721), University of Tsukuba
 *
 * Forward transform, no scaling:
 *     y(k) = sum_{j=0}^{n-1} x(j) * w_n^{jk},   w_n = exp(-2*pi*i/n)
 *
 * Implementations (all double-complex, interleaved re/im):
 *   dft_naive      direct O(n^2) DFT                         (reference)
 *   fft_recursive  recursive radix-2 decimation-in-time FFT  (textbook version)
 *   fft_iter_r2    iterative radix-2 Cooley-Tukey FFT, bit-reversal + in-place butterflies
 *   fft_stockham2  radix-2 Stockham autosort FFT (no bit reversal; same kernel as FFT2 in Lecture 7)
 *   fft_stockham4  radix-4 Stockham autosort FFT (one radix-2 pass first if log2 n is odd)
 *   vDSP           Apple Accelerate vDSP_fft_zopD, used only as a reference (macOS only)
 *
 * Usage:
 *   ./fft            verify all versions and time a 65536-point FFT
 *   ./fft scale      time the FFTs for n = 2^10 ... 2^22
 *   ./fft_count      (build with -DCOUNT_OPS) count real multiplications/additions
 *
 * Build: see Makefile (make; make count).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__APPLE__) && !defined(NO_VDSP) && !defined(COUNT_OPS)
#define HAVE_VDSP 1
#include <Accelerate/Accelerate.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------------- */
/* Complex arithmetic. Written out by hand so that every real operation is   */
/* visible (and countable with -DCOUNT_OPS).                                 */
/* ------------------------------------------------------------------------- */
typedef struct {
    double re, im;
} cplx;

#ifdef COUNT_OPS
static long long g_mul = 0, g_add = 0;
#define COUNT(m, a) (g_mul += (m), g_add += (a))
#else
#define COUNT(m, a) ((void)0)
#endif

static inline cplx cadd(cplx a, cplx b) /* 2 real additions */
{
    COUNT(0, 2);
    return (cplx){a.re + b.re, a.im + b.im};
}
static inline cplx csub(cplx a, cplx b) /* 2 real additions */
{
    COUNT(0, 2);
    return (cplx){a.re - b.re, a.im - b.im};
}
static inline cplx cmul(cplx a, cplx b) /* 4 real multiplications, 2 real additions */
{
    COUNT(4, 2);
    return (cplx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static inline cplx cmul_mi(cplx a) /* multiply by -i: swap and negate, no arithmetic */
{
    return (cplx){a.im, -a.re};
}

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */
static void *xmalloc(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int ilog2(int n)
{
    int p = 0;
    while ((1 << p) < n) p++;
    return p;
}

/* Plan: everything that depends only on n is prepared once, outside the timing
 * (twiddle factors, bit-reversal table, work buffer), as FFT libraries do. */
typedef struct {
    int n, logn;
    cplx *w;   /* w[k] = exp(-2*pi*i*k/n), k = 0..n-1 */
    int *rev;  /* bit-reversal permutation */
    cplx *tmp; /* work array for the Stockham versions */
#ifdef HAVE_VDSP
    FFTSetupD setup;
    DSPDoubleSplitComplex in, out;
#endif
} plan_t;

static plan_t *plan_create(int n)
{
    plan_t *p = xmalloc(sizeof *p);
    p->n = n;
    p->logn = ilog2(n);
    p->w = xmalloc(sizeof(cplx) * (size_t)n);
    for (int k = 0; k < n; k++) {
        double t = -2.0 * M_PI * (double)k / (double)n;
        p->w[k] = (cplx){cos(t), sin(t)};
    }
    p->rev = xmalloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) {
        int r = 0;
        for (int b = 0; b < p->logn; b++)
            if (i & (1 << b)) r |= 1 << (p->logn - 1 - b);
        p->rev[i] = r;
    }
    p->tmp = xmalloc(sizeof(cplx) * (size_t)n);
#ifdef HAVE_VDSP
    p->setup = vDSP_create_fftsetupD(p->logn, kFFTRadix2);
    p->in.realp = xmalloc(sizeof(double) * (size_t)n);
    p->in.imagp = xmalloc(sizeof(double) * (size_t)n);
    p->out.realp = xmalloc(sizeof(double) * (size_t)n);
    p->out.imagp = xmalloc(sizeof(double) * (size_t)n);
#endif
    return p;
}

static void plan_destroy(plan_t *p)
{
    free(p->w);
    free(p->rev);
    free(p->tmp);
#ifdef HAVE_VDSP
    vDSP_destroy_fftsetupD(p->setup);
    free(p->in.realp);
    free(p->in.imagp);
    free(p->out.realp);
    free(p->out.imagp);
#endif
    free(p);
}

/* ------------------------------------------------------------------------- */
/* 1. Direct DFT: n^2 complex multiplications, n(n-1) complex additions.     */
/* ------------------------------------------------------------------------- */
static void dft_naive(const plan_t *p, const cplx *x, cplx *y)
{
    const int n = p->n;
    for (int k = 0; k < n; k++) {
        cplx s = cmul(x[0], p->w[0]); /* j = 0 term */
        int idx = k;                  /* idx = (j*k) mod n, updated incrementally */
        for (int j = 1; j < n; j++) {
            s = cadd(s, cmul(x[j], p->w[idx]));
            idx += k;
            if (idx >= n) idx -= n;
        }
        y[k] = s;
    }
}

/* ------------------------------------------------------------------------- */
/* 2. Recursive radix-2 DIT FFT. x is read with stride s; the twiddle w_m^k  */
/*    of a size-m subproblem is w_n^(k*n/m) = w[k*ws].                        */
/* ------------------------------------------------------------------------- */
static void fft_rec(int m, const cplx *x, int s, cplx *y, const cplx *w, int ws)
{
    if (m == 1) {
        y[0] = x[0];
        return;
    }
    const int h = m / 2;
    fft_rec(h, x, 2 * s, y, w, 2 * ws);         /* even-indexed samples -> y[0 .. h)  */
    fft_rec(h, x + s, 2 * s, y + h, w, 2 * ws); /* odd-indexed samples  -> y[h .. m)  */
    for (int k = 0; k < h; k++) {               /* butterflies */
        cplx t = cmul(w[k * ws], y[k + h]);
        cplx a = y[k];
        y[k] = cadd(a, t);
        y[k + h] = csub(a, t);
    }
}

static void fft_recursive(const plan_t *p, const cplx *x, cplx *y)
{
    fft_rec(p->n, x, 1, y, p->w, 1);
}

/* ------------------------------------------------------------------------- */
/* 3. Iterative radix-2 Cooley-Tukey FFT (decimation in time).               */
/*    Bit-reversal is done as a gather (y[i] = x[rev[i]]), then log2 n stages */
/*    of in-place butterflies on y.                                           */
/* ------------------------------------------------------------------------- */
static void fft_iter_r2(const plan_t *p, const cplx *x, cplx *y)
{
    const int n = p->n;
    const cplx *w = p->w;
    for (int i = 0; i < n; i++) y[i] = x[p->rev[i]];
    for (int len = 2; len <= n; len <<= 1) {
        const int h = len >> 1, ws = n / len; /* w_len^j = w[j*ws] */
        for (int b = 0; b < n; b += len) {
            for (int j = 0; j < h; j++) {
                cplx t = cmul(w[j * ws], y[b + j + h]);
                cplx a = y[b + j];
                y[b + j] = cadd(a, t);
                y[b + j + h] = csub(a, t);
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* 4./5. Stockham autosort FFT (decimation in frequency).                    */
/*    One stage of radix r with n = l*r*m reads  src[k + j*m + q*l*m]        */
/*    and writes dst[k + r*j*m + q*m]  (j < l, k < m, q < r), applying the   */
/*    twiddle w_{r*l}^{j*q}. The output comes out in natural order, so no    */
/*    bit reversal is needed. The radix-2 stage is the FFT2 kernel of        */
/*    Lecture 7:  A(M,L,2) -> B(M,2,L).                                       */
/* ------------------------------------------------------------------------- */
static void stage_r2(int l, int m, int ws, const cplx *w, const cplx *src, cplx *dst)
{
    for (int j = 0; j < l; j++) {
        const cplx w1 = w[j * ws]; /* w_{2l}^j */
        const cplx *a0 = src + j * m, *a1 = a0 + l * m;
        cplx *b0 = dst + 2 * j * m, *b1 = b0 + m;
        for (int k = 0; k < m; k++) {
            cplx c0 = a0[k], c1 = a1[k];
            b0[k] = cadd(c0, c1);
            b1[k] = cmul(w1, csub(c0, c1));
        }
    }
}

static void stage_r4(int l, int m, int ws, const cplx *w, const cplx *src, cplx *dst)
{
    for (int j = 0; j < l; j++) {
        const cplx w1 = w[j * ws], w2 = w[2 * j * ws], w3 = w[3 * j * ws]; /* w_{4l}^{j,2j,3j} */
        const cplx *a0 = src + j * m, *a1 = a0 + l * m, *a2 = a1 + l * m, *a3 = a2 + l * m;
        cplx *b0 = dst + 4 * j * m, *b1 = b0 + m, *b2 = b1 + m, *b3 = b2 + m;
        for (int k = 0; k < m; k++) {
            cplx c0 = a0[k], c1 = a1[k], c2 = a2[k], c3 = a3[k];
            cplx d0 = cadd(c0, c2), d1 = csub(c0, c2);
            cplx d2 = cadd(c1, c3), d3 = cmul_mi(csub(c1, c3));
            b0[k] = cadd(d0, d2);
            b1[k] = cmul(w1, cadd(d1, d3));
            b2[k] = cmul(w2, csub(d0, d2));
            b3[k] = cmul(w3, csub(d1, d3));
        }
    }
}

/* Run the stages, alternating between y and tmp so that the last stage writes y
 * and the input x is never modified. radix4 = 0: all radix-2; 1: radix-4. */
static void stockham_run(const plan_t *p, const cplx *x, cplx *y, int radix4)
{
    const int n = p->n;
    int n2 = radix4 ? (p->logn & 1) : p->logn; /* number of radix-2 stages */
    int n4 = radix4 ? (p->logn >> 1) : 0;      /* number of radix-4 stages */
    int stages = n2 + n4;
    const cplx *src = x;
    cplx *dst = (stages % 2 == 0) ? p->tmp : y;
    cplx *other = (dst == y) ? p->tmp : y;
    int l = n, m = 1;
    for (int s = 0; s < stages; s++) {
        int r = (s < n2) ? 2 : 4;
        l /= r;
        if (r == 2)
            stage_r2(l, m, n / (2 * l), p->w, src, dst);
        else
            stage_r4(l, m, n / (4 * l), p->w, src, dst);
        m *= r;
        src = dst;
        cplx *t = dst;
        dst = other;
        other = t;
    }
    if (stages == 0) y[0] = x[0];
}

static void fft_stockham2(const plan_t *p, const cplx *x, cplx *y) { stockham_run(p, x, y, 0); }
static void fft_stockham4(const plan_t *p, const cplx *x, cplx *y) { stockham_run(p, x, y, 1); }

/* ------------------------------------------------------------------------- */
/* Apple vDSP reference (split re/im format).                                */
/*   vdsp_native: data already in split format (input prepared beforehand).  */
/*   vdsp_conv  : includes conversion from/to interleaved format.            */
/* ------------------------------------------------------------------------- */
#ifdef HAVE_VDSP
static void vdsp_native(const plan_t *p, const cplx *x, cplx *y)
{
    (void)x;
    (void)y;
    vDSP_fft_zopD(p->setup, &((plan_t *)p)->in, 1, &((plan_t *)p)->out, 1, p->logn,
                  kFFTDirection_Forward);
}
static void vdsp_conv(const plan_t *p, const cplx *x, cplx *y)
{
    plan_t *q = (plan_t *)p;
    vDSP_ctozD((const DSPDoubleComplex *)x, 2, &q->in, 1, (vDSP_Length)p->n);
    vDSP_fft_zopD(q->setup, &q->in, 1, &q->out, 1, p->logn, kFFTDirection_Forward);
    vDSP_ztocD(&q->out, 1, (DSPDoubleComplex *)y, 2, (vDSP_Length)p->n);
}
#endif

/* ------------------------------------------------------------------------- */
/* Benchmark machinery                                                       */
/* ------------------------------------------------------------------------- */
typedef void (*fft_fn)(const plan_t *, const cplx *, cplx *);

typedef struct {
    const char *name;
    fft_fn f;
} method_t;

static const method_t methods[] = {
    {"recursive radix-2", fft_recursive},
    {"iterative radix-2", fft_iter_r2},
    {"Stockham radix-2", fft_stockham2},
    {"Stockham radix-4", fft_stockham4},
#ifdef HAVE_VDSP
    {"vDSP (incl. conversion)", vdsp_conv},
    {"vDSP (split format)", vdsp_native},
#endif
};
static const int n_methods = (int)(sizeof methods / sizeof methods[0]);

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Time f: a few warm-up calls, then `trials` timed batches of `reps` calls each,
 * where reps is chosen so that one batch lasts at least min_batch seconds.
 * Returns per-call times (minimum and median over the batches). */
static void bench(fft_fn f, const plan_t *p, const cplx *x, cplx *y, int trials,
                  double min_batch, double *tmin, double *tmed)
{
    double t0 = now();
    f(p, x, y);
    double est = now() - t0;
    if (est < 0.1)
        for (int i = 0; i < 5; i++) f(p, x, y); /* warm-up: caches, page faults, clocks */
    int reps = est > 0 ? (int)ceil(min_batch / est) : 1000;
    if (reps < 1) reps = 1;
    double *ts = xmalloc(sizeof(double) * (size_t)trials);
    for (int t = 0; t < trials; t++) {
        double s = now();
        for (int r = 0; r < reps; r++) f(p, x, y);
        ts[t] = (now() - s) / reps;
    }
    qsort(ts, (size_t)trials, sizeof(double), cmp_double);
    *tmin = ts[0];
    *tmed = ts[trials / 2];
    free(ts);
}

static double rel_err(int n, const cplx *a, const cplx *ref)
{
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double dr = a[i].re - ref[i].re, di = a[i].im - ref[i].im;
        num += dr * dr + di * di;
        den += ref[i].re * ref[i].re + ref[i].im * ref[i].im;
    }
    return sqrt(num / den);
}

static void random_input(int n, cplx *x)
{
    srand48(20261216);
    for (int i = 0; i < n; i++) x[i] = (cplx){2.0 * drand48() - 1.0, 2.0 * drand48() - 1.0};
}

static double fft_flops(int n) { return 5.0 * n * ilog2(n); }  /* 5 n log2 n */
static double dft_flops(int n) { return 8.0 * n * (double)n - 2.0 * n; } /* 8 n^2 - 2 n */

static void write_bin(const char *path, int n, const cplx *v)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fwrite(v, sizeof(cplx), (size_t)n, fp);
    fclose(fp);
}

/* ------------------------------------------------------------------------- */
/* Main benchmark: n = 65536                                                 */
/* ------------------------------------------------------------------------- */
static void run_main(int n)
{
    plan_t *p = plan_create(n);
    cplx *x = xmalloc(sizeof(cplx) * (size_t)n);
    cplx *y = xmalloc(sizeof(cplx) * (size_t)n);
    cplx *yref = xmalloc(sizeof(cplx) * (size_t)n);
    cplx *z = xmalloc(sizeof(cplx) * (size_t)n);
    random_input(n, x);
#ifdef HAVE_VDSP
    vDSP_ctozD((const DSPDoubleComplex *)x, 2, &p->in, 1, (vDSP_Length)n);
#endif

    printf("n = %d (log2 n = %d), double complex, %.1f KiB per array\n", n, p->logn,
           sizeof(cplx) * (double)n / 1024.0);
    printf("FFT flop count 5 n log2 n = %.0f, DFT flop count 8 n^2 - 2 n = %.0f\n\n",
           fft_flops(n), dft_flops(n));

    /* Reference: direct DFT (also timed). */
    double tmin, tmed;
    bench(dft_naive, p, x, yref, 3, 0.0, &tmin, &tmed);
    double t_dft = tmed;
    printf("%-26s %12s %12s %9s %12s %10s\n", "method", "min [us]", "median [us]", "GFLOPS",
           "vs DFT", "rel.err");
    printf("%-26s %12.1f %12.1f %9.3f %12s %10s\n", "direct DFT", tmin * 1e6, tmed * 1e6,
           dft_flops(n) / tmed * 1e-9, "1", "(ref)");

    for (int i = 0; i < n_methods; i++) {
        memset(y, 0, sizeof(cplx) * (size_t)n);
        bench(methods[i].f, p, x, y, 101, 0.005, &tmin, &tmed);
#ifdef HAVE_VDSP
        if (methods[i].f == vdsp_native) vdsp_conv(p, x, y); /* get output for checking */
#endif
        printf("%-26s %12.2f %12.2f %9.3f %11.0fx %10.2e\n", methods[i].name, tmin * 1e6,
               tmed * 1e6, fft_flops(n) / tmed * 1e-9, t_dft / tmed, rel_err(n, y, yref));
    }

    /* Round trip with the inverse transform: x = conj(FFT(conj(FFT(x)))) / n */
    fft_stockham4(p, x, y);
    for (int i = 0; i < n; i++) y[i].im = -y[i].im;
    fft_stockham4(p, y, z);
    for (int i = 0; i < n; i++) z[i] = (cplx){z[i].re / n, -z[i].im / n};
    printf("\nround trip (Stockham radix-4, inverse via conjugation): rel.err = %.2e\n",
           rel_err(n, z, x));

    /* Write input and output for the independent NumPy check (verify_numpy.py). */
    fft_stockham4(p, x, y);
    write_bin("results/x.bin", n, x);
    write_bin("results/y_stockham4.bin", n, y);

    free(x);
    free(y);
    free(yref);
    free(z);
    plan_destroy(p);
}

/* ------------------------------------------------------------------------- */
/* Scaling: n = 2^10 ... 2^22                                                */
/* ------------------------------------------------------------------------- */
static void run_scale(void)
{
    printf("%-4s %9s", "logn", "n");
    for (int i = 0; i < n_methods; i++)
        if (methods[i].f != fft_recursive) printf(" | %-23s", methods[i].name);
    printf("\n%-4s %9s", "", "");
    for (int i = 0; i < n_methods; i++)
        if (methods[i].f != fft_recursive) printf(" | %11s %11s", "median[us]", "GFLOPS");
    printf("\n");
    for (int lg = 10; lg <= 22; lg++) {
        int n = 1 << lg;
        plan_t *p = plan_create(n);
        cplx *x = xmalloc(sizeof(cplx) * (size_t)n);
        cplx *y = xmalloc(sizeof(cplx) * (size_t)n);
        random_input(n, x);
#ifdef HAVE_VDSP
        vDSP_ctozD((const DSPDoubleComplex *)x, 2, &p->in, 1, (vDSP_Length)n);
#endif
        printf("%-4d %9d", lg, n);
        for (int i = 0; i < n_methods; i++) {
            if (methods[i].f == fft_recursive) continue;
            double tmin, tmed;
            bench(methods[i].f, p, x, y, 21, 0.01, &tmin, &tmed);
            printf(" | %11.2f %11.3f", tmed * 1e6, fft_flops(n) / tmed * 1e-9);
        }
        printf("\n");
        fflush(stdout);
        free(x);
        free(y);
        plan_destroy(p);
    }
}

/* ------------------------------------------------------------------------- */
/* Operation counting (build with -DCOUNT_OPS)                               */
/* ------------------------------------------------------------------------- */
#ifdef COUNT_OPS
static void run_count(void)
{
    static const method_t cm[] = {
        {"direct DFT", dft_naive},           {"recursive radix-2", fft_recursive},
        {"iterative radix-2", fft_iter_r2}, {"Stockham radix-2", fft_stockham2},
        {"Stockham radix-4", fft_stockham4},
    };
    const int sizes[] = {64, 1024};
    for (int s = 0; s < 2; s++) {
        int n = sizes[s];
        plan_t *p = plan_create(n);
        cplx *x = xmalloc(sizeof(cplx) * (size_t)n), *y = xmalloc(sizeof(cplx) * (size_t)n);
        random_input(n, x);
        printf("n = %d:  formulas  DFT: 4n^2 = %.0f mul, 4n^2-2n = %.0f add;  "
               "radix-2 FFT: 2n log2 n = %d mul, 3n log2 n = %d add\n",
               n, 4.0 * n * n, 4.0 * n * n - 2.0 * n, 2 * n * ilog2(n), 3 * n * ilog2(n));
        printf("  %-20s %12s %12s %12s\n", "method", "real mul", "real add", "total");
        for (int i = 0; i < 5; i++) {
            if (cm[i].f == fft_stockham4 && (ilog2(n) & 1)) continue;
            g_mul = g_add = 0;
            cm[i].f(p, x, y);
            printf("  %-20s %12lld %12lld %12lld\n", cm[i].name, g_mul, g_add, g_mul + g_add);
        }
        printf("\n");
        free(x);
        free(y);
        plan_destroy(p);
    }
}
#endif

int main(int argc, char **argv)
{
#ifdef COUNT_OPS
    (void)argc;
    (void)argv;
    run_count();
#else
    if (argc > 1 && strcmp(argv[1], "scale") == 0)
        run_scale();
    else
        run_main(argc > 1 ? atoi(argv[1]) : 65536);
#endif
    return 0;
}
