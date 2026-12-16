/* Provide the clock_gettime64 that this MinGW's headers reference but never export, so the host
   build of the engine (tv_kernels_ref.c uses clock_gettime for tv_time_us) can link. */
#if defined(_WIN32)
#include <time.h>
#include <windows.h>

int clock_gettime64(clockid_t clock_id, struct _timespec64 *tp) {
    LARGE_INTEGER f, n;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&n);
    long long us = (long long)((double)n.QuadPart / (double)f.QuadPart * 1000000.0);
    tp->tv_sec = (__time64_t)(us / 1000000);
    tp->tv_nsec = (long)(us % 1000000) * 1000L;
    (void)clock_id;
    return 0;
}
#endif
