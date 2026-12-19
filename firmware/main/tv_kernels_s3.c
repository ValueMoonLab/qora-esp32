// ESP32-S3 backend of tv_kernels.h: PIE assembly kernels, matmuls split over both cores.
#include "tv_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "tv_arena.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

void dot_rows_s8_accx(const int8_t *x, const int8_t *W, int32_t *out, int N, int k16);
void dot48_rows_accx(const int8_t *q, const int8_t *K, int32_t *out, int N);
void qacc_mm_s8(const int8_t *x, const int8_t *wblk, const uint8_t *raw_in, uint8_t *raw_out, int k32);

uint64_t tv_time_us(void) { return (uint64_t)esp_timer_get_time(); }

void *tv_alloc(size_t n) {
    // Dedicated internal-RAM arena first (no-PSRAM boards): one contiguous block kills the
    // fragmentation that swung the largest free block. +64 keeps the kernels' over-read slack.
    // The phase-aware gate (tv_budget.h) plus the say_piece drain must make a miss impossible
    // for engine blocks; if one ever happens it is a gate bug, so say so loudly before the
    // last-resort general-heap fallback (which cannot serve a contiguous tile anyway).
    if (tv_arena_ready()) {
        void *p = tv_arena_alloc(n + 64);
        if (p) return p;
        printf("tv: ARENA MISS %u B (run %u, free %u) - gate leak, falling back\n",
               (unsigned)n, (unsigned)tv_arena_largest_run(), (unsigned)tv_arena_free_total());
    }
    void *p = heap_caps_aligned_alloc(16, n + 64, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_aligned_alloc(16, n + 64, MALLOC_CAP_8BIT);
    if (!p) {
        printf("tv: out of memory (%u bytes; internal free %u, largest internal block %u, PSRAM %u)\n",
               (unsigned)n,
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
        return NULL;
    }
    return p;
}

void tv_free(void *p) {
    if (tv_arena_owns(p)) tv_arena_free(p);
    else heap_caps_free(p);
}

// ---------------------------------------------------------------- QACC raw layout
static void pack_qacc(const int32_t *v, uint8_t *raw) {      // 16 values (20-bit) -> 64 bytes
    memset(raw, 0, 64);
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 8; i++) {
            uint32_t u = (uint32_t)v[8 * h + i] & 0xFFFFF;
            int bit = 20 * i;
            for (int b = 0; b < 20; b++, bit++)
                if (u >> b & 1) raw[32 * h + bit / 8] |= 1 << (bit % 8);
        }
}

static inline void unpack_qacc(const uint8_t *raw, int32_t *o) {
    for (int h = 0; h < 2; h++, raw += 32, o += 8) {
        const uint32_t *w = (const uint32_t *)raw;
        uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
        o[0] = (int32_t)(w0 << 12) >> 12;
        o[1] = (int32_t)(((w0 >> 20) | (w1 << 12)) << 12) >> 12;
        o[2] = (int32_t)(w1 << 4) >> 12;
        o[3] = (int32_t)(((w1 >> 28) | (w2 << 4)) << 12) >> 12;
        o[4] = (int32_t)(((w2 >> 16) | (w3 << 16)) << 12) >> 12;
        o[5] = (int32_t)(w3 << 8) >> 12;
        o[6] = (int32_t)(((w3 >> 24) | (w4 << 8)) << 12) >> 12;
        o[7] = (int32_t)w4 >> 12;
    }
}

// Backend data per linear: none. The per-channel output scale and the packed preloads used to be
// heap copies (105,856 B of internal RAM over the 48 linears, the bulk of what kept the int8 model
// off a no-PSRAM S3FN8); mm_run now derives them from the flash-mapped container arrays into
// 16-element stack scratch. Values are identical, computed the same way.
typedef struct {
    int unused;
} backend;

static const uint8_t zero_raw[64] __attribute__((aligned(16))) = {0};

int tv_linear_prepare(tv_linear *L) {
    return (L->K % (32 * L->chunks)) ? -1 : 0;
}

void tv_linear_release(tv_linear *L) { L->backend = NULL; }

// ---------------------------------------------------------------- matmul over both cores
typedef struct {
    const tv_linear *L;
    const int8_t *x;
    void *out;
    const tv_epilogue *e;
    int T, nb0, nb1;
    long saturations;
} mm_job;

static void mm_run(void *arg) {
    mm_job *j = arg;
    const tv_linear *L = j->L;
    const int K = L->K, N = L->N, chunk = K / L->chunks;
    uint8_t raw[64] __attribute__((aligned(16)));
    uint8_t raw_pre[64] __attribute__((aligned(16)));
    int32_t lanes[16], total[16], pre16[16];
    float scale16[16];
    long sat = 0;
    for (int nb = j->nb0; nb < j->nb1; nb++) {
        const int8_t *wb = L->wq + (size_t)nb * K * 16;
        const int width = N - nb * 16 < 16 ? N - nb * 16 : 16;
        for (int i = 0; i < 16; i++) scale16[i] = nb * 16 + i < N ? L->in_scale * L->ws[nb * 16 + i] : 0.0f;
        const float *scale = scale16, *bias = L->bias + nb * 16;
        for (int t = 0; t < j->T; t++) {
            const int8_t *xt = j->x + (size_t)t * K;
            for (int c = 0; c < L->chunks; c++) {
                // preload for this chunk/block, derived from the container array instead of a heap copy
                const uint8_t *init = zero_raw;
                const int32_t *pre = NULL;
                if (L->pre) {
                    for (int i = 0; i < 16; i++)
                        pre16[i] = nb * 16 + i < N ? L->pre[(size_t)c * N + nb * 16 + i] : 0;
                    pack_qacc(pre16, raw_pre);
                    init = raw_pre;
                    pre = pre16;
                }
                qacc_mm_s8(xt + c * chunk, wb + (size_t)c * chunk * 16, init, raw, chunk / 32);
                unpack_qacc(raw, lanes);
                for (int i = 0; i < width; i++) {
                    int32_t v = lanes[i];
                    sat += v == TV_QACC_MAX || v == -TV_QACC_MAX - 1;
                    total[i] = (c ? total[i] : 0) + v - (pre ? pre[i] : 0);
                }
            }
            const size_t at = (size_t)t * N + nb * 16;
            const tv_epilogue *e = j->e;
            if (e->mode == TV_EPI_STORE) {
                float *yt = (float *)j->out + at;
                for (int i = 0; i < width; i++) yt[i] = (float)total[i] * scale[i] + bias[i];
            } else if (e->mode == TV_EPI_ADD) {
                float *yt = (float *)j->out + at;
                for (int i = 0; i < width; i++) yt[i] += (float)total[i] * scale[i] + bias[i];
            } else {
                int8_t *ot = (int8_t *)j->out + at;
                for (int i = 0; i < width; i++) {
                    int8_t q = tv_quant((float)total[i] * scale[i] + bias[i], e->inv);
                    ot[i] = e->lut ? e->lut[q + 128] : q;
                }
            }
        }
    }
    j->saturations = sat;
}

static SemaphoreHandle_t go_sem, done_sem;
static void (*worker_fn)(void *);
static void *worker_arg;

static void worker(void *unused) {
    for (;;) {
        xSemaphoreTake(go_sem, portMAX_DELAY);
        worker_fn(worker_arg);
        xSemaphoreGive(done_sem);
    }
}

void tv_parallel2(void (*fn)(void *), void *a, void *b) {
    if (!go_sem || !done_sem) { fn(a); fn(b); return; }
    worker_fn = fn;
    worker_arg = b;
    xSemaphoreGive(go_sem);
    fn(a);
    xSemaphoreTake(done_sem, portMAX_DELAY);
}


void tv_kernels_init(void) {
    if (go_sem) return;
    go_sem = xSemaphoreCreateBinary();
    done_sem = xSemaphoreCreateBinary();
    if (!go_sem || !done_sem ||
        xTaskCreatePinnedToCore(worker, "tv_worker", 8192, NULL, configMAX_PRIORITIES - 2, NULL, 1) != pdPASS) {
        if (go_sem) vSemaphoreDelete(go_sem);
        if (done_sem) vSemaphoreDelete(done_sem);
        go_sem = done_sem = NULL;
        printf("tv: worker init failed, tv_parallel2 runs on one core\n");
    }
}

long tv_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    int nblocks = (L->N + 15) / 16;
    if (nblocks < 2) {
        mm_job j = {L, x, out, e, T, 0, nblocks, 0};
        mm_run(&j);
        return j.saturations;
    }
    int split = nblocks / 2;
    mm_job a = {L, x, out, e, T, 0, split, 0}, b = {L, x, out, e, T, split, nblocks, 0};
    tv_parallel2(mm_run, &a, &b);
    return a.saturations + b.saturations;
}

void tv_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) {
    if (K == 48) { dot48_rows_accx(x, W, out, N); return; }       // attention scores: query held in registers
    dot_rows_s8_accx(x, W, out, N, K / 16);
}
