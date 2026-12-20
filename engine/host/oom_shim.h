/* Allocation wrappers for oomtest.c (WO4 A).
   Force-included into tv.c and tv_dsp.c together with
     -Dmalloc=t_malloc -Dcalloc=t_calloc -Dfree=t_free
   so every heap operation the engine can see goes through oomtest's counters.
   Only prototypes belong here: the definitions live in oomtest.c, and the wrappers
   forward to the real libc (or to ref_tv_alloc/ref_tv_free for the kernel file). */
#ifndef TV_OOM_SHIM_H
#define TV_OOM_SHIM_H

#include <stddef.h>

void *t_malloc(size_t n);
void *t_calloc(size_t count, size_t size);
void t_free(void *p);

/* tv.c/tv_dsp.c call tv_alloc()/tv_free(); the definitions in oomtest.c wrap these
   exported reference-kernel versions (tv_kernels_ref.c is built with
   -Dtv_alloc=ref_tv_alloc -Dtv_free=ref_tv_free). */
void *ref_tv_alloc(size_t n);
void ref_tv_free(void *p);

#endif
