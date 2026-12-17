/* MinGW host-build shim for the tiny-voca engine (upstream Makefile assumes glibc/macOS).
   Provides the math constants and posix_memalign that -std=c11 hides on Windows. */
#ifndef TV_MINGW_SHIM_H
#define TV_MINGW_SHIM_H
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif
#include <stdlib.h>
#if defined(_WIN32) && !defined(posix_memalign)
/* Plain malloc on purpose: tv_alloc() only wants 16 bytes so the ESP32 PIE kernels can load
   vectors, and the host build runs the scalar reference kernels. _aligned_malloc would corrupt
   the heap, because tv_free() calls free() — a pairing glibc allows and UCRT does not (it dies
   inside RtlFreeHeap on the first tv_free). */
static inline int posix_memalign(void **p, size_t align, size_t n) {
    (void)align;
    *p = malloc(n);
    return *p ? 0 : 12;
}
#endif
/* tv_kernels_ref.c times itself with clock_gettime(CLOCK_MONOTONIC); this MinGW redirects that to
   clock_gettime64 in its headers but never exports the symbol. clock_shim.c provides it (a separate
   translation unit, because this header is force-included into every file). */

/* Host mirror of esp_heap_caps so firmware/main/tv_arena.c compiles unchanged (FIX-E): one plain
   malloc block, flags ignored. tv_arena.c guards its ESP_PLATFORM path itself; these mappings
   cover any heap_caps call site a host build pulls in. */
#ifndef ESP_PLATFORM
#define MALLOC_CAP_INTERNAL 0
#define MALLOC_CAP_8BIT 0
#define MALLOC_CAP_SPIRAM 0
#define heap_caps_malloc(n, caps) malloc(n)
#define heap_caps_free(p) free(p)
#define heap_caps_get_largest_free_block(caps) ((size_t)-1)
#endif
#endif
