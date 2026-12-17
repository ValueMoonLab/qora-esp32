/* arenatest.c — host mirror of firmware/main/tv_arena.c (FIX-E). Runs the real selftest, a
   scripted tv_synthesize chunk sequence (T=44 and T=64, predict N=40, TV_TILE=4; sizes from
   engine/tv.c, the sequence peak.c measures) and 200 randomized round-trips (fixed seed).
   After every op an independent segment-list model recomputes largest_run / free_total, and a
   shadow byte-owner map proves no overlap, no false NULL and exact block accounting.

   build (from engine/host):
     gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -I.. -I../../firmware/main \
         -include mingw_shim.h -o arenatest.exe arenatest.c ../../firmware/main/tv_arena.c -lm
*/
#include "tv_arena.h"
#define TV_TILE 4                     /* cardputer; matches TILE below and the budget model */
#include "tv_budget.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host malloc is 16-aligned, so size = WANT and largest run = WANT - 32. Pick WANT so the run
   equals the measured cardputer value exactly (the board raw block is 8-aligned, pad 8, which
   is why its run is 180,176 rather than 180,192). The live tests then model the board 1:1. */
#define WANT 180208
#define RUN_BOARD 180176              /* measured drained largest run on the cardputer */
#define TV_C 192
#define TV_HEADS 4
#define TV_HEAD_DIM 48
#define TV_FF 640
#define TV_PRED 128
#define TILE 4
#define KCH 128

#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

/* ---- independent reference model: sorted segment list, same policy, different mechanism ---- */
typedef struct { size_t off, len; int is_free; } seg;
static seg sm[8192];
static int ns;
static uint8_t *abase;
static size_t asize;
static int *shadow;                          /* byte owner id over the whole arena, 0 = free */
static int owner_next = 1;
static int null_count;

static void model_init(void) { ns = 1; sm[0] = (seg){0, asize, 1}; }

static size_t need_of(size_t n) {
    size_t need = ((n + 15) & ~(size_t)15) + 32;
    return need < 48 ? 48 : need;
}

/* payload offset, or SIZE_MAX when no run fits; *blklen = the whole block extent.
   Mirrors the policy: big first-fit from low, small (<1 KB) from the top. */
static size_t model_alloc(size_t n, size_t *blklen) {
    size_t need = need_of(n);
    int small = need < 1024;
    int lo = small ? ns - 1 : 0, hi = small ? 0 : ns - 1, step = small ? -1 : 1;
    for (int i = lo; step > 0 ? i <= hi : i >= hi; i += step) {
        if (!sm[i].is_free || sm[i].len < need) continue;
        size_t off = sm[i].off, cs = sm[i].len;
        if (cs - need >= 48) {
            CHECK(ns < 8192);
            if (small) {                       // allocated block at the high end of the free run
                sm[i].len = cs - need;
                memmove(&sm[i + 2], &sm[i + 1], (size_t)(ns - i - 1) * sizeof(seg));
                sm[i + 1] = (seg){off + cs - need, need, 0};
                ns++;
                *blklen = need;
                return off + cs - need + 16;
            }
            sm[i].len = need; sm[i].is_free = 0;
            memmove(&sm[i + 2], &sm[i + 1], (size_t)(ns - i - 1) * sizeof(seg));
            sm[i + 1] = (seg){off + need, cs - need, 1};
            ns++;
            *blklen = need;
        } else { sm[i].is_free = 0; *blklen = cs; }
        return off + 16;
    }
    return SIZE_MAX;
}

static void model_free(size_t payoff) {
    size_t off = payoff - 16;
    int i = 0;
    while (i < ns && sm[i].off != off) i++;
    CHECK(i < ns && !sm[i].is_free);
    sm[i].is_free = 1;
    if (i + 1 < ns && sm[i + 1].is_free) {
        sm[i].len += sm[i + 1].len;
        memmove(&sm[i + 1], &sm[i + 2], (size_t)(ns - i - 2) * sizeof(seg));
        ns--;
    }
    if (i > 0 && sm[i - 1].is_free) {
        sm[i - 1].len += sm[i].len;
        memmove(&sm[i], &sm[i + 1], (size_t)(ns - i - 1) * sizeof(seg));
        ns--;
    }
}

static void verify_accounting(void) {
    size_t best = 0, total = 0;
    for (int i = 0; i < ns; i++)
        if (sm[i].is_free) {
            total += sm[i].len - 32;
            if (sm[i].len - 32 > best) best = sm[i].len - 32;
        }
    CHECK(tv_arena_largest_run() == best);
    CHECK(tv_arena_free_total() == total);
}

/* A/F mimic tv_alloc/tv_free on the device: +64 kernel over-read slack, arena first. */
static void *A(size_t n) {
    size_t nreq = n + 64, blklen;
    size_t mo = model_alloc(nreq, &blklen);
    void *p = tv_arena_alloc(nreq);
    if (mo == SIZE_MAX) {
        CHECK(p == NULL);                    /* exhaustion must return NULL, not garbage */
        null_count++;
        verify_accounting();
        return NULL;
    }
    CHECK(p != NULL);                        /* never a false NULL when a free run fits */
    CHECK(p == abase + mo);
    CHECK(((uintptr_t)p & 15) == 0);
    CHECK(tv_arena_owns(p));
    size_t boff = mo - 16;
    int id = owner_next++;
    for (size_t k = boff; k < boff + blklen; k++) CHECK(shadow[k] == 0);   /* no overlap */
    for (size_t k = boff; k < boff + blklen; k++) shadow[k] = id;
    verify_accounting();
    return p;
}

static void F(void *p) {
    if (!p) { tv_arena_free(NULL); return; }
    CHECK(tv_arena_owns(p));
    size_t payoff = (size_t)((uint8_t *)p - abase);
    size_t off = payoff - 16;
    int i = 0;
    while (i < ns && sm[i].off != off) i++;
    CHECK(i < ns && !sm[i].is_free);
    size_t blklen = sm[i].len;
    int id = shadow[off];
    CHECK(id != 0);
    for (size_t k = off; k < off + blklen; k++) CHECK(shadow[k] == id);
    for (size_t k = off; k < off + blklen; k++) shadow[k] = 0;
    model_free(payoff);
    tv_arena_free(p);
    verify_accounting();
}

/* ---- one tv_synthesize chunk, allocation order exactly as engine/tv.c ---- */
static void scratch_seq(int T) {
    int nch = (T + KCH - 1) / KCH;
    void *b[14];
    b[0] = A((size_t)T * TV_C);                            /* q8 */
    b[1] = A((size_t)TV_HEADS * T * TV_HEAD_DIM);          /* kh */
    b[2] = A((size_t)TV_HEADS * nch * TV_HEAD_DIM * KCH);  /* vt */
    b[3] = A((size_t)TILE * TV_HEAD_DIM * 4);              /* vacc[0] */
    b[4] = A((size_t)TILE * TV_HEAD_DIM * 4);              /* vacc[1] */
    b[5] = A((size_t)TILE * TV_FF * 4);                    /* h */
    b[6] = A((size_t)TILE * 3 * TV_C * 4);                 /* qkv */
    b[7] = A((size_t)TILE * TV_C * 4);                     /* y */
    b[8] = A((size_t)(TILE + 6) * TV_C * 4);               /* ln2 */
    b[9] = A((size_t)T * TV_HEAD_DIM / 2 * 4);             /* cos_t */
    b[10] = A((size_t)T * TV_HEAD_DIM / 2 * 4);            /* sin_t */
    b[11] = A((size_t)TILE * TV_FF);                       /* i8 */
    b[12] = A((size_t)TILE * TV_FF);                       /* g8 */
    b[13] = A((size_t)TILE * TV_FF * 4);                   /* acc */
    for (int i = 0; i < 14; i++) F(b[i]);
}

static void predict_seq(int N) {
    void *win = A((size_t)N * 3 * TV_C * 4);
    void *h1 = A((size_t)N * TV_PRED * 4), *h2 = A((size_t)N * TV_PRED * 4);
    void *q = A((size_t)N * 3 * TV_C);
    void *acc = A((size_t)N * TV_PRED * 4);
    void *out = A((size_t)N * 2 * 4);
    F(win); F(h1); F(h2); F(q); F(acc); F(out);
}

static void synth_chunk(int N, int T) {
    void *x = A((size_t)N * TV_C * 4), *hidden = A((size_t)N * TV_C * 4);
    scratch_seq(N);                          /* encoder over tokens */
    F(x);
    void *dur = A((size_t)N * 4);
    predict_seq(N);
    void *frames = A((size_t)T * TV_C * 4), *ph = A((size_t)T * TV_C * 4);
    void *vowel = A((size_t)T);
    F(hidden);
    scratch_seq(T);                          /* prosody */
    void *pros = A((size_t)T * 3 * 4);
    F(vowel);
    scratch_seq(T);                          /* acoustic: frames+ph+scratch is the peak */
    F(frames);
    void *q = A((size_t)T * TV_C);
    void *harm = A((size_t)T * 98 * 4), *nz = A((size_t)T * 36 * 4);
    void *f0 = A((size_t)T * 4);
    void *acc = A((size_t)T * 98 * 4);
    void *voiced = A((size_t)T);
    for (int k = 0; k < 8; k++) {            /* i2s_player stream chunks during playback */
        void *pcm = A(1024 * 2);
        F(pcm);
    }
    F(q); F(harm); F(nz); F(f0); F(acc); F(voiced);
    F(ph); F(pros);
    F(dur);                                  /* res->durations, freed by the caller */
    CHECK(tv_arena_largest_run() == asize - 32);
}

static void random_rounds(void) {
    srand(20261217);
    void *live[128];
    int nl = 0;
    for (int op = 0; op < 200; op++) {
        if (nl == 0 || nl == 128 || rand() % 3) {
            size_t n;
            int cls = rand() % 4;
            if (cls == 0) n = 1 + (size_t)(rand() % 64);
            else if (cls == 1) n = 65 + (size_t)(rand() % 960);
            else if (cls == 2) n = 1025 + (size_t)(rand() % 7168);
            else n = 8193 + (size_t)(rand() % 51808);
            void *p = A(n);
            if (p) live[nl++] = p;
        } else {
            int i = rand() % nl;
            F(live[i]);
            live[i] = live[--nl];
        }
    }
    while (nl) F(live[--nl]);
    CHECK(tv_arena_largest_run() == asize - 32);
    CHECK(tv_arena_free_total() == asize - 32);
}

/* ---- arena v2: the phase-aware gate (tv_budget.h), firmware-independent ---- */

/* The measured collapse: the old gate budgeted against a run shrunken by the previous piece's
   in-flight stream chunks; the vocoder envelope was the binding one. Reproduce the exact budget
   sequence from the exact measured runs, then show a 31-frame char passes healthy but fails once
   the run collapses. */
static void budget_model(void) {
    static const long runs[4] = {180176, 139360, 129664, 114240};
    static const long old_budget[4] = {42, 20, 15, 7};
    for (int i = 0; i < 4; i++) {
        long f2 = (runs[i] - TV_VOC_FIXED - TV_STREAM_SLOP) / TV_VOC_RAM;
        CHECK(f2 == old_budget[i]);
    }
    CHECK(tv_budget_frame_fit(runs[0], 31));
    CHECK(!tv_budget_frame_fit(runs[1], 31));
    CHECK(!tv_budget_frame_fit(runs[2], 31));
    CHECK(!tv_budget_frame_fit(runs[3], 31));
    /* the new gate budgets against the drained run: constant 42 frames, 30 tokens */
    CHECK(tv_budget_frames(RUN_BOARD) == 42);
    CHECK(tv_budget_tokens(RUN_BOARD) == 30);
    /* gate consistency across runs: f fits both envelopes, f+1 fails at least one; same tokens */
    for (long run = 100000; run <= 200000; run += 997) {
        long f = tv_budget_frames(run);
        if (f > 0) { CHECK(tv_budget_frame_fit(run, f)); CHECK(!tv_budget_frame_fit(run, f + 1)); }
        long t = tv_budget_tokens(run);
        if (t > 0) { CHECK(tv_budget_token_fit(run, t)); CHECK(!tv_budget_token_fit(run, t + 1)); }
    }
    /* zero-drop axiom: every single char (<= 36 frames, <= 8 tokens) passes on the drained run */
    for (long T = 1; T <= 36; T++) CHECK(tv_budget_frame_fit(RUN_BOARD, T));
    for (long n = 1; n <= 8; n++) CHECK(tv_budget_token_fit(RUN_BOARD, n));
    printf("budget model: PASS (measured collapse 42/20/15/7; drained gate 42 frames / 30 tokens; single chars <= 36 always fit)\n");
}

/* ---- live arena with a simulated player: at most 2 stream chunks in flight ---- */
static void *inflight[2];
static int ninflight;

static void player_release(void) {           /* the player task frees the oldest chunk */
    if (ninflight > 0) { F(inflight[0]); inflight[0] = inflight[1]; ninflight--; }
}
static void player_drain(void) { while (ninflight) player_release(); }
static void player_queue(void *pcm) {
    if (!pcm) return;
    if (ninflight == 2) player_release();    /* backpressure: at most 2 in flight */
    inflight[ninflight++] = pcm;
}

/* One piece, allocation order exactly as engine/tv.c + tv_dsp.c (TV_TILE=4, VOC_BLOCK=1024):
   predict, the three stacks, the vocoder arrays, branch x2 + out block, then 4800-sample stream
   chunks queued to the player. The tail stays in flight when the piece returns (the player frees
   it asynchronously). sizeof(branch)=30,780 and the out block is 1024 floats, per the work order. */
static void piece_alloc(int N, int T) {
    void *x = A((size_t)N * TV_C * 4), *hidden = A((size_t)N * TV_C * 4);
    scratch_seq(N);
    F(x);
    void *dur = A((size_t)N * 4);
    predict_seq(N);
    void *frames = A((size_t)T * TV_C * 4), *ph = A((size_t)T * TV_C * 4);
    void *vowel = A((size_t)T);
    F(hidden);
    scratch_seq(T);
    void *pros = A((size_t)T * 3 * 4);
    F(vowel);
    scratch_seq(T);
    F(frames);
    void *q = A((size_t)T * TV_C);
    void *harm = A((size_t)T * 98 * 4), *nz = A((size_t)T * 36 * 4);
    void *f0 = A((size_t)T * 4), *acc = A((size_t)T * 98 * 4), *voiced = A((size_t)T);
    void *hb = A(30780), *nb = A(30780), *out = A(4096);
    int nchunks = (T * 256 + 4799) / 4800;
    for (int k = 0; k < nchunks; k++) player_queue(A(9600));
    F(hb); F(nb); F(out);
    F(q); F(harm); F(nz); F(f0); F(acc); F(voiced);
    F(ph); F(pros); F(dur);
}

/* Without the drain: pieces run back-to-back with the tail in flight, the splitter shrinks each
   piece to the collapsing budget, and eventually even the shortest single char (26 frames) no
   longer fits -> a dropped character. This is the measured long-paragraph failure. */
static void collapse_without_drain(void) {
    player_drain();
    long first_run = (long)tv_arena_largest_run();
    int pieces = 0, dropped = 0;
    long budget = 0;
    for (int p = 0; p < 12 && !dropped; p++) {
        long run = (long)tv_arena_largest_run();
        budget = tv_budget_frames(run);
        printf("  no-drain piece %d: run %ld B -> budget %ld frames\n", p + 1, run, budget);
        if (budget < 26) { dropped = 1; break; }   /* shortest measured char (天 26) fails */
        int T = budget < 31 ? (int)budget : 31;
        null_count = 0;
        piece_alloc(6, T);
        CHECK(null_count == 0);                    /* a gated piece must never false-NULL */
        pieces++;
    }
    CHECK(dropped && pieces >= 1);
    CHECK(tv_arena_largest_run() < first_run);     /* the tail pinned the run down */
    player_drain();
    CHECK(tv_arena_largest_run() == asize - 32);   /* giving the tail back restores the run */
    printf("collapse without drain: PASS (run collapses while the tail is in flight; budget %ld < 26 drops a char)\n", budget);
}

/* With the drain: every piece budgets against the full drained run, every single-char size and a
   40-piece paragraph fit with zero NULL and at most 2 chunks in flight. The zero-drop axiom. */
static void drained_sweep(void) {
    player_drain();
    for (int T = 1; T <= 36; T++) {
        player_drain();                            /* i2s_player_drain() at say_piece entry */
        long run = (long)tv_arena_largest_run();
        CHECK(run == RUN_BOARD);                   /* drained arena: the budget basis is constant */
        CHECK(tv_budget_frames(run) == 42);
        CHECK(tv_budget_frame_fit(run, T));
        CHECK(tv_budget_token_fit(run, 8));
        null_count = 0;
        piece_alloc(8, T);
        CHECK(null_count == 0);                    /* the envelopes cover the real allocation order */
        CHECK(ninflight <= 2);
    }
    for (int p = 0; p < 40; p++) {
        player_drain();
        long run = (long)tv_arena_largest_run();
        CHECK(run == RUN_BOARD);
        int T = 26 + (p * 7) % 11;                 /* 26..36 frames */
        int N = 4 + (p * 3) % 5;                   /* 4..8 tokens */
        CHECK(tv_budget_frame_fit(run, T) && tv_budget_token_fit(run, N));
        null_count = 0;
        piece_alloc(N, T);
        CHECK(null_count == 0);
        CHECK(ninflight <= 2);
    }
    player_drain();
    CHECK(tv_arena_largest_run() == asize - 32);
    CHECK(tv_arena_free_total() == asize - 32);
    printf("drained sweep: PASS (36 single-char sizes + 40 paragraph pieces; run constant 180176, zero NULL, <= 2 chunks in flight)\n");
}

/* The split guards (tv_budget.h) must be runaway guards only: the recursive splitter must be
   able to reach single codepoints for any sentence without hitting either cap, or the tail of
   a long paragraph drops even on a healthy drained arena (the old fixed cap 64 did exactly
   that at 42 frames per chunk). */
static void split_guards(void) {
    for (long c = 1; c <= 2046; c++) {           /* say() buffer is 2048 B: <= 2046 codepoints */
        CHECK(2 * c - 1 <= tv_split_piece_cap(c));   /* full halving tree: c leaves, c-1 internal */
        long depth = 1, parts = c;               /* clause split at depth 0, then halve */
        while (parts > 1) { parts = (parts + 1) / 2; depth++; }
        CHECK(depth <= TV_SPLIT_DEPTH_CAP);
    }
    printf("split guards: PASS (piece cap and depth cap never bind for <= 2046-codepoint sentences)\n");
}

int main(void) {
    CHECK(tv_arena_init(WANT));
    CHECK(tv_arena_ready());
    tv_arena_selftest();
    asize = tv_arena_size();
    CHECK(asize % 16 == 0 && asize >= 96 * 1024);
    CHECK(tv_arena_largest_run() == RUN_BOARD);    /* host arena models the board run exactly */
    void *probe = tv_arena_alloc(1024);      /* big: first-fit from the low end -> base + 16 */
    CHECK(probe);
    abase = (uint8_t *)probe - 16;           /* first block starts at base, payload at +16 */
    CHECK(tv_arena_owns(abase) && !tv_arena_owns(abase - 1));
    tv_arena_free(probe);
    CHECK(tv_arena_largest_run() == asize - 32);
    shadow = calloc(asize, sizeof(int));
    CHECK(shadow);
    model_init();
    verify_accounting();

    null_count = 0;
    synth_chunk(20, 44);
    CHECK(null_count == 0);
    printf("scripted T=44 N=20: PASS (fits, no false NULL, accounting exact, no overlap)\n");
    null_count = 0;
    synth_chunk(40, 44);
    CHECK(null_count > 0);                   /* N=40 predict phase needs ~208 KB: tokens_fit rejects it */
    printf("scripted T=44 N=40: PASS (predict phase exhausts honestly, clean unwind)\n");
    null_count = 0;
    synth_chunk(40, 64);
    CHECK(null_count > 0);                   /* T=64 peaks past the arena: NULLs must be honest */
    printf("scripted T=64 N=40: PASS (acoustic peak exhausts honestly, clean unwind)\n");
    random_rounds();
    printf("randomized 200 ops (seed 20261217): PASS\n");
    budget_model();
    collapse_without_drain();
    drained_sweep();
    split_guards();
    free(shadow);
    printf("arenatest: ALL PASS\n");
    return 0;
}
