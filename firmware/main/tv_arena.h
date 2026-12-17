// Engine-dedicated internal-RAM arena: one contiguous block, boundary-tag free list. Kills the
// fragmentation that made frame_budget() oscillate on the PSRAM-less cardputer
// (total free stable, largest block swinging 81..196 KB as board/USB/I2S allocations pinned holes).
// Big blocks first-fit from the low end, small (<1 KB) from the top: the engine's tiny long-lived
// dur/vowel/pros buffers then never pin a low hole apart across scratch alloc/free cycles.
// All engine scratch goes through tv_alloc -> here; the model's ~22 KB resident tables use libc
// malloc inside tv.c and stay in the general heap. tv_arena_largest_run() is the stable basis
// for the frame budget: only engine allocations move inside it, all within the budget envelope.
#ifndef TV_ARENA_H
#define TV_ARENA_H
#include <stdbool.h>
#include <stddef.h>

bool   tv_arena_init(size_t want);     // one INTERNAL|8BIT block; falls back to largest-32K if >=96K
void  *tv_arena_alloc(size_t n);       // NULL when no free run fits; sizes rounded to 16, 16-aligned
void   tv_arena_free(void *p);         // NULL ok; coalesces adjacent free blocks
bool   tv_arena_ready(void);
bool   tv_arena_owns(const void *p);   // p inside [base, base+size)
size_t tv_arena_largest_run(void);     // largest allocatable payload, for frame_budget()
size_t tv_arena_free_total(void);
size_t tv_arena_size(void);
void   tv_arena_selftest(void);        // split/coalesce, align, exhaust, revive, owns; on the real arena

#endif
