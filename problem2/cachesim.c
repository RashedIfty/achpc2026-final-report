/*
 * cachesim.c -- Placement of A, B and C sub-matrices in a set-associative cache
 *
 * ACHPC 2026 final report, Problem 2 (Advanced Course in High Performance Computing)
 * Author: Ifty Rashedul Arefin (202620721), University of Tsukuba
 *
 * Cache : 12-way set associative, 1.5 MiB, 64-byte lines  ->  2048 sets
 * Data  : C = AB with N x N doubles, N = 131072 = 2^17, stored as M[N][N+p] (row major)
 * Block : square BS x BS sub-matrices of A, B and C
 *
 * For each padding p the program
 *   1. counts how many cache lines of the three sub-matrices map to every set
 *      (a set can hold at most 12 lines), and
 *   2. simulates an LRU cache while it runs the block product C_IJ += A_IK * B_KJ twice.
 *      The first pass loads the blocks (compulsory misses); if the three blocks fit in the
 *      cache, the second pass has no misses at all.
 *
 * The set index is taken from the address as  set = (address / 64) mod 2048,  i.e. the
 * analysis assumes that the matrix addresses map to the cache like contiguous memory
 * (for example with 2 MiB huge pages).
 *
 * Usage: ./cachesim            occupancy table for p = 0..512 and LRU runs for selected p
 *        ./cachesim BS          the same for another block size
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINE 64
#define WAYS 12
#define CACHE_BYTES (1536L * 1024L)
#define SETS (CACHE_BYTES / LINE / WAYS) /* 2048 */
#define N (1L << 17)

static int BS = 256;

/* Block coordinates (in units of BS): A_IK, B_KJ, C_IJ. Any values give the same result. */
enum { BI = 1, BJ = 3, BK = 2 };

/* Byte address of element (i, j) of matrix m (0 = A, 1 = B, 2 = C).
 * The three arrays are allocated one after the other. */
static uint64_t addr(int m, long p, long i, long j)
{
    uint64_t base = (uint64_t)m * (uint64_t)N * (uint64_t)(N + p) * 8u;
    return base + ((uint64_t)i * (uint64_t)(N + p) + (uint64_t)j) * 8u;
}

/* First row and column of the block of matrix m. */
static void block_origin(int m, long *r0, long *c0)
{
    static const int rows[3] = {BI, BK, BI}, cols[3] = {BK, BJ, BJ};
    *r0 = (long)rows[m] * BS;
    *c0 = (long)cols[m] * BS;
}

/* ------------------------------------------------------------------------- */
/* 1. Static analysis: lines per set                                          */
/* ------------------------------------------------------------------------- */
typedef struct {
    long lines;   /* distinct cache lines of the three blocks */
    int max_set;  /* largest number of lines in one set */
    int min_set;  /* smallest number of lines in one set */
    int overfull; /* sets with more than WAYS lines */
} occ_t;

static occ_t occupancy(long p)
{
    static int cnt[SETS];
    memset(cnt, 0, sizeof cnt);
    occ_t o = {0, 0, 1 << 30, 0};
    for (int m = 0; m < 3; m++) {
        long r0, c0;
        block_origin(m, &r0, &c0);
        for (long r = 0; r < BS; r++) {
            uint64_t first = addr(m, p, r0 + r, c0) / LINE;
            uint64_t last = (addr(m, p, r0 + r, c0 + BS) - 1) / LINE;
            for (uint64_t l = first; l <= last; l++) {
                cnt[l % SETS]++;
                o.lines++;
            }
        }
    }
    for (int s = 0; s < SETS; s++) {
        if (cnt[s] > o.max_set) o.max_set = cnt[s];
        if (cnt[s] < o.min_set) o.min_set = cnt[s];
        if (cnt[s] > WAYS) o.overfull++;
    }
    return o;
}

/* ------------------------------------------------------------------------- */
/* 2. LRU simulation of the block product                                    */
/* ------------------------------------------------------------------------- */
static uint64_t tag[SETS][WAYS], stamp[SETS][WAYS];
static int valid[SETS][WAYS];
static uint64_t now_t, misses;

static void cache_reset(void)
{
    memset(valid, 0, sizeof valid);
    now_t = 0;
    misses = 0;
}

static void access_line(uint64_t a)
{
    uint64_t line = a / LINE;
    int s = (int)(line % SETS);
    uint64_t t = line / SETS;
    now_t++;
    int victim = 0;
    for (int w = 0; w < WAYS; w++) {
        if (valid[s][w] && tag[s][w] == t) { /* hit */
            stamp[s][w] = now_t;
            return;
        }
        if (!valid[s][w]) {
            victim = w;
        } else if (valid[s][victim] && stamp[s][w] < stamp[s][victim]) {
            victim = w;
        }
    }
    misses++; /* miss: fill an empty way or replace the least recently used line */
    valid[s][victim] = 1;
    tag[s][victim] = t;
    stamp[s][victim] = now_t;
}

/* One block product C_IJ += A_IK B_KJ in i-k-j order; returns the misses of this pass. */
static uint64_t block_product(long p)
{
    long ar, ac, br, bc, cr, cc;
    block_origin(0, &ar, &ac);
    block_origin(1, &br, &bc);
    block_origin(2, &cr, &cc);
    uint64_t before = misses;
    for (long i = 0; i < BS; i++)
        for (long k = 0; k < BS; k++) {
            access_line(addr(0, p, ar + i, ac + k)); /* a = A[i][k] */
            for (long j = 0; j < BS; j++) {
                access_line(addr(1, p, br + k, bc + j)); /* B[k][j] */
                access_line(addr(2, p, cr + i, cc + j)); /* C[i][j] += a * B[k][j] */
            }
        }
    return misses - before;
}

int main(int argc, char **argv)
{
    if (argc > 1) BS = atoi(argv[1]);
    printf("cache: %d-way, %ld KiB, %d-byte lines, %ld sets (%ld KiB per way)\n", WAYS,
           CACHE_BYTES / 1024, LINE, SETS, SETS * LINE / 1024);
    printf("matrix: N = %ld, row = %ld KiB; block %d x %d = %d KiB per matrix, %d KiB for A, B, C\n\n",
           N, N * 8 / 1024, BS, BS, BS * BS * 8 / 1024, 3 * BS * BS * 8 / 1024);

    /* Smallest padding for which the three blocks fit without conflicts. */
    long pmin = -1;
    for (long p = 0; p <= 4096 && pmin < 0; p++) {
        occ_t o = occupancy(p);
        if (o.max_set <= WAYS) pmin = p;
    }
    if (pmin >= 0)
        printf("smallest padding p with at most %d lines in every set: %ld doubles\n\n", WAYS, pmin);
    else
        printf("no padding p <= 4096 fits: the three blocks need more lines than the cache has\n\n");

    printf("Lines per set for the three blocks (capacity %d per set)\n", WAYS);
    printf("%6s %10s %8s %8s %10s %5s\n", "p", "lines", "min/set", "max/set", "overfull", "fits");
    for (long p = 0; p <= 512; p++) {
        int show = (p <= 16) || (p % 8 == 0 && p <= 128) || p % 64 == 0;
        if (!show) continue;
        occ_t o = occupancy(p);
        printf("%6ld %10ld %8d %8d %10d %5s\n", p, o.lines, o.min_set, o.max_set, o.overfull,
               o.max_set <= WAYS ? "yes" : "no");
    }

    printf("\nAll paddings 1 <= p <= 2048 for which the blocks fit:\n");
    for (long p = 1; p <= 2048; p++)
        if (occupancy(p).max_set <= WAYS) printf(" %ld", p);
    printf("\n\nLRU simulation of C_IJ += A_IK B_KJ (run twice)\n");
    printf("%6s %14s %14s\n", "p", "pass-1 misses", "pass-2 misses");
    const long plist[] = {0, 1, 8, 16, 32, 56, 64, 128, 192, 256, 512};
    for (size_t t = 0; t < sizeof plist / sizeof plist[0]; t++) {
        cache_reset();
        uint64_t m1 = block_product(plist[t]);
        uint64_t m2 = block_product(plist[t]);
        printf("%6ld %14llu %14llu\n", plist[t], (unsigned long long)m1, (unsigned long long)m2);
        fflush(stdout);
    }
    return 0;
}
