// First-fit boundary-tag allocator over one contiguous internal-RAM block (see tv_arena.h).
// Block layout: [tag, padded to 16][payload...][footer tag]; tag bit0 = free, size = tag & ~7
// (multiple of 16). Payloads are 16-aligned: the S3 PIE kernels load vectors with 128-bit
// instructions that need it (8 would fault). The footer lets free() coalesce backwards. Walking
// every block by its size is O(blocks), which is tiny (the engine holds ~30 live allocations).
// Big blocks first-fit from the low end; small (<1 KB) from the top, so the tiny long-lived
// dur/vowel/pros buffers cluster high and never pin a low hole apart across scratch cycles.
// Alloc runs on the core-0 run task; the I2S player task frees stream chunks through tv_free,
// so list updates sit in a critical section.
#include "tv_arena.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
static portMUX_TYPE arena_mux = portMUX_INITIALIZER_UNLOCKED;
#define ARENA_LOCK()   portENTER_CRITICAL(&arena_mux)
#define ARENA_UNLOCK() portEXIT_CRITICAL(&arena_mux)
#else
#define ARENA_LOCK()   ((void)0)
#define ARENA_UNLOCK() ((void)0)
#endif

#define MIN_BLOCK 48
static uint8_t *base;
static size_t size;

static size_t bsize(const uint8_t *p)  { return *(const size_t *)p & ~(size_t)7; }
static int    bfree(const uint8_t *p)  { return (int)(*(const size_t *)p & 1); }
static void   bset(uint8_t *p, size_t s, int free) {
    *(size_t *)p = s | (size_t)free;
    *(size_t *)(p + s - 8) = s | (size_t)free;
}

static void *carve(uint8_t *p, size_t need, int top) {
    size_t cs = bsize(p);
    if (cs - need >= MIN_BLOCK) {
        if (top) {                       // keep the free remainder below: small blocks stack high
            bset(p, cs - need, 1);
            bset(p + cs - need, need, 0);
            return p + cs - need + 16;
        }
        bset(p, need, 0); bset(p + need, cs - need, 1);
    } else bset(p, cs, 0);
    return p + 16;
}

bool tv_arena_init(size_t want) {
    if (base) return true;
#ifdef ESP_PLATFORM
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t take = want;
    if (largest < want) {
        if (largest < 96 * 1024 + 16384) return false;
        take = largest - 16384;   // was 32768; measured boot largest ~213 KB -> arena ~196 KB.
    }
    uint8_t *raw = heap_caps_malloc(take, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    size_t take = want;
    uint8_t *raw = malloc(take);
#endif
    if (!raw) return false;
    size_t pad = (16 - ((uintptr_t)raw & 15)) & 15;
    base = raw + pad;
    size = (take - pad) & ~(size_t)15;
    if (size < MIN_BLOCK) { base = NULL; size = 0; return false; }
    bset(base, size, 1);
    return true;
}

void *tv_arena_alloc(size_t n) {
    if (!base) return NULL;
    size_t need = ((n + 15) & ~(size_t)15) + 32;
    if (need < MIN_BLOCK) need = MIN_BLOCK;
    ARENA_LOCK();
    if (need < 1024) {
        for (uint8_t *end = base + size; end > base; ) {
            size_t ps = *(const size_t *)(end - 8) & ~(size_t)7;      // footer of the last block
            uint8_t *p = end - ps;
            if (bfree(p) && ps >= need) { void *r = carve(p, need, 1); ARENA_UNLOCK(); return r; }
            end = p;
        }
    } else {
        for (uint8_t *p = base; p < base + size; p += bsize(p))
            if (bfree(p) && bsize(p) >= need) { void *r = carve(p, need, 0); ARENA_UNLOCK(); return r; }
    }
    ARENA_UNLOCK();
    return NULL;
}

void tv_arena_free(void *p) {
    if (!p || !base) return;
    uint8_t *b = (uint8_t *)p - 16;
    ARENA_LOCK();
    size_t cs = bsize(b);
    bset(b, cs, 1);
    uint8_t *np = b + cs;
    if (np < base + size && bfree(np)) { cs += bsize(np); bset(b, cs, 1); }
    if (b > base) {
        size_t ps = *(const size_t *)(b - 8) & ~(size_t)7;
        uint8_t *pp = b - ps;
        if (bfree(pp)) { cs += ps; b = pp; bset(b, cs, 1); }
    }
    ARENA_UNLOCK();
}

bool tv_arena_ready(void) { return base != NULL; }
bool tv_arena_owns(const void *p) { return base && (const uint8_t *)p >= base && (const uint8_t *)p < base + size; }
size_t tv_arena_size(void) { return size; }

size_t tv_arena_largest_run(void) {
    size_t best = 0;
    ARENA_LOCK();
    for (uint8_t *p = base; base && p < base + size; p += bsize(p))
        if (bfree(p) && bsize(p) - 32 > best) best = bsize(p) - 32;
    ARENA_UNLOCK();
    return best;
}

size_t tv_arena_free_total(void) {
    size_t total = 0;
    ARENA_LOCK();
    for (uint8_t *p = base; base && p < base + size; p += bsize(p))
        if (bfree(p)) total += bsize(p) - 32;
    ARENA_UNLOCK();
    return total;
}

void tv_arena_selftest(void) {
    if (!base) { printf("arena selftest: FAIL (not ready)\n"); return; }
    size_t L0 = tv_arena_largest_run();
    int ok = 1;
    void *a = tv_arena_alloc(1024), *b = tv_arena_alloc(2048), *c = tv_arena_alloc(3072);
    ok &= a && b && c;
    ok &= !((uintptr_t)a & 15) && !((uintptr_t)b & 15) && !((uintptr_t)c & 15);
    ok &= tv_arena_owns(a) && !tv_arena_owns(&ok);
    tv_arena_free(b);
    void *d = tv_arena_alloc(1024);
    ok &= d && (uint8_t *)d >= (uint8_t *)a && (uint8_t *)d < (uint8_t *)c;
    tv_arena_free(a); tv_arena_free(c); tv_arena_free(d);
    ok &= tv_arena_largest_run() == L0;
    void *big = tv_arena_alloc(L0);
    ok &= big != NULL;
    ok &= tv_arena_alloc(8) == NULL;
    tv_arena_free(big);
    void *rev = tv_arena_alloc(8);
    ok &= rev != NULL;
    tv_arena_free(rev);
    ok &= tv_arena_largest_run() == L0;
    printf("arena selftest: %s (split/coalesce, align, exhaust, revive, owns)\n", ok ? "OK" : "FAIL");
}
