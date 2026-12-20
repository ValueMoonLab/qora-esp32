/* Allocation-failure injection over tv_model_init / tv_synthesize (WO4 A).

   Every allocation the engine performs is counted.  For N = 1, 2, ... the N-th
   allocation of a fresh model load + synthesis returns NULL; the API must report a
   non-crash error (TV_OOM = -4, or tv_model_init's -1) and leave no live allocation
   behind.  The first N that completes without a failure tells us the allocation count
   of the normal path.

   Build (see engine/host/Makefile):
     oomtest <tvoca.bin> <test0.bin> [startN] [endN]

   The wrappers are separate from the engine: tv.c and tv_dsp.c are compiled with
     -Dmalloc=t_malloc -Dcalloc=t_calloc -Dfree=t_free
   and tv_kernels_ref.c with
     -Dtv_alloc=ref_tv_alloc -Dtv_free=ref_tv_free
   so the production sources stay untouched. */
#include "tv.h"
#include "tv_kernels.h"
#include "oom_shim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long long g_calls;       /* allocation attempts in the current run */
static long long g_allocs;      /* successful allocations in the current run */
static long long g_live;        /* allocations not yet freed */
static long long g_fail_at;     /* 1-based index of the allocation to fail, 0 = none */
static int g_injected;          /* the failure this run was asked for actually happened */

static void reset_counters(void) {
    g_calls = g_allocs = 0;
    g_fail_at = 0;
    g_injected = 0;
}

static int should_fail(void) {
    ++g_calls;
    if (g_fail_at > 0 && g_calls == g_fail_at) {
        g_injected = 1;
        return 1;
    }
    return 0;
}

/* Engine-private blocks (tv.c xmalloc -> tv_alloc).  ref_tv_alloc adds the 16-byte
   alignment and the 64-byte tail slack the PIE kernels expect. */
void *tv_alloc(size_t n) {
    if (should_fail()) return NULL;
    void *p = ref_tv_alloc(n);
    if (!p) return NULL;
    g_allocs++;
    g_live++;
    return p;
}

void tv_free(void *p) {
    if (!p) return;
    ref_tv_free(p);
    g_live--;
}

/* Direct libc calls in tv.c (g_slut, the project bias copy, the bias calloc fallback)
   and the FFT plan tables in tv_dsp.c. */
void *t_malloc(size_t n) {
    if (should_fail()) return NULL;
    void *p = malloc(n);
    if (!p) return NULL;
    g_allocs++;
    g_live++;
    return p;
}

void *t_calloc(size_t count, size_t size) {
    if (should_fail()) return NULL;
    void *p = calloc(count, size);
    if (!p) return NULL;
    g_allocs++;
    g_live++;
    return p;
}

void t_free(void *p) {
    if (!p) return;
    free(p);
    g_live--;
}

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END)) { perror(path); fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0) { fprintf(stderr, "%s: empty file\n", path); fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET)) { perror(path); fclose(f); return NULL; }
    void *p = malloc((size_t)n);
    if (!p) { fprintf(stderr, "%s: no memory for %ld bytes\n", path, n); fclose(f); return NULL; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { perror(path); free(p); fclose(f); return NULL; }
    fclose(f);
    *size = (size_t)n;
    return p;
}

/* One full API cycle: model load, one short synthesis, then free everything the API
   handed back.  Returns 0 only when both stages succeeded. */
static int one_run(const void *mdata, size_t msize, const int32_t *ids,
                   const int32_t *stress, const int32_t *voice, int n) {
    tv_model model;
    tv_result r;
    int rc = tv_model_init(&model, mdata, msize);
    if (rc) {
        g_fail_at = 0;
        return rc;                      /* tv_model_init cleans up after itself */
    }
    tv_options opt;
    memset(&opt, 0, sizeof opt);
    opt.speed = 1.0f;
    memset(&r, 0, sizeof r);
    rc = tv_synthesize(&model, ids, stress, n, voice ? *voice : 0, &opt, &r);
    if (rc == 0) {
        tv_free(r.audio);               /* tv_alloc'd by tv_synthesize */
        tv_free(r.durations);
    }
    tv_model_free(&model);
    g_fail_at = 0;
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s <tvoca.bin> <test0.bin> [startN] [endN]\n", argv[0]);
        return 2;
    }
    long start = argc > 3 ? atol(argv[3]) : 1;
    long end = argc > 4 ? atol(argv[4]) : 0;      /* 0: stop at the first success */
    if (start < 1) start = 1;

    size_t msize = 0, tsize = 0;
    void *mdata = read_file(argv[1], &msize);
    if (!mdata) return 2;
    void *tdata = read_file(argv[2], &tsize);
    if (!tdata) { free(mdata); return 2; }

    tv_file tf;
    if (tv_file_open(&tf, tdata, tsize)) {
        fprintf(stderr, "%s: not a TVQ1 test vector\n", argv[2]);
        free(mdata); free(tdata);
        return 2;
    }
    const tv_entry *ids_e = tv_file_find(&tf, "ids");
    const tv_entry *stress_e = tv_file_find(&tf, "stress");
    if (!ids_e || ids_e->dtype != TV_I32 || !stress_e || stress_e->dtype != TV_I32 ||
        !ids_e->shape[0] || ids_e->nbytes != stress_e->nbytes) {
        fprintf(stderr, "%s: ids/stress tensors missing or mismatched\n", argv[2]);
        free(mdata); free(tdata);
        return 2;
    }
    int n = (int)ids_e->shape[0];
    const int32_t *ids = (const int32_t *)(tf.base + ids_e->offset);
    const int32_t *stress = (const int32_t *)(tf.base + stress_e->offset);
    const int32_t *voice = tv_file_get(&tf, "voice", TV_I32, 1);

    /* Cold successful run: measures the normal path and leaves the vocoder's FFT plan
       cache (tv_dsp.c keeps it in static storage for the life of the process) resident.
       Its leftovers become the baseline every injected run must return to. */
    reset_counters();
    int rc = one_run(mdata, msize, ids, stress, voice, n);
    if (rc) {
        fprintf(stderr, "oomtest: clean run failed (rc=%d), cannot set a baseline\n", rc);
        free(mdata); free(tdata);
        return 2;
    }
    long long cold_allocs = g_allocs;
    long long baseline = g_live;
    printf("oomtest: normal path %lld allocations (%lld live after cleanup: cached FFT plans)\n",
           cold_allocs, baseline);

    long first_ok = -1;
    int cases = 0, failed = 0;
    long fail_list[64];
    int nfail_list = 0;
    for (long N = start;; N++) {
        reset_counters();
        g_fail_at = N;
        rc = one_run(mdata, msize, ids, stress, voice, n);
        cases++;
        if (!g_injected) {              /* N beyond the last allocation: normal path */
            first_ok = N;
            int pass = rc == 0 && g_live == baseline;
            printf("N=%ld rc=%d live=%lld%s (no allocation failed)\n", N, rc, g_live,
                   pass ? " PASS" : " FAIL");
            if (!pass) {
                failed++;
                if (nfail_list < 64) fail_list[nfail_list++] = N;
            }
            break;
        }
        int pass = rc != 0 && g_live == baseline;
        printf("N=%ld rc=%d live=%lld%s\n", N, rc, g_live, pass ? " PASS" : " FAIL");
        if (!pass) {
            failed++;
            if (nfail_list < 64) fail_list[nfail_list++] = N;
        }
        if (end > 0 && N >= end) break;
        if (N > 1000000) break;         /* runaway guard; should never trigger */
    }

    if (first_ok < 0) {
        printf("oomtest: no successful run in N=%ld..%ld\n", start, end > 0 ? end : start);
    } else {
        printf("oomtest: first successful run at N=%ld (%lld allocation attempts in that run)\n",
               first_ok, g_calls);
    }
    if (failed) {
        printf("oomtest: %d cases, FAIL at N=", cases);
        for (int i = 0; i < nfail_list; i++) printf("%s%ld", i ? "," : "", fail_list[i]);
        printf("\n");
    } else {
        printf("oomtest: %d cases, all pass\n", cases);
    }

    free(mdata);
    free(tdata);
    return failed ? 1 : 0;
}
