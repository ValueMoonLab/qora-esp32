/* peak.c — measure the engine's true internal-RAM peak and its per-frame slope.

   Shadows tv_alloc/tv_free (defined in tv_kernels_ref.c) with tracking versions; GNU ld's
   --allow-multiple-definition makes the first definition (this one) win. Mimics the firmware
   streaming path: opt.on_audio set, opt.debug NULL, noise NULL. force_durations sweeps the frame
   count T deterministically from 1..5 frames/token, so (peak(mK)-peak(m1))/(K-1)/N = bytes/frame.

   build (from engine/host):
     gcc -O1 -std=c11 -include mingw_shim.h -Wl,--allow-multiple-definition \
         -o peak_t4.exe peak.c zhtest_slurp.c ../tv.c ../tv_dsp.c ../tv_kernels_ref.c \
         ../../firmware/main/phonemize_zh.c -lm -DTV_TILE=4
*/
#include "phonemize.h"
#include "tv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- tracking allocator (shadows tv_kernels_ref.c's) ---- */
#define MAXA 8192
static void *akey[MAXA]; static size_t aval[MAXA]; static int acount;
static size_t live_now, live_peak, largest_single;
void *tv_alloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "tv: out of memory (%zu bytes)\n", n); abort(); }
    if (acount >= MAXA) { fprintf(stderr, "peak: alloc table overflow\n"); abort(); }
    akey[acount] = p; aval[acount] = n; acount++;
    live_now += n;
    if (live_now > live_peak) live_peak = live_now;
    if (n > largest_single) largest_single = n;
    return p;
}
void tv_free(void *p) {
    if (!p) return;
    for (int i = --acount; i >= 0; i--) {
        if (akey[i] == p) {
            live_now -= aval[i];
            akey[i] = akey[acount]; aval[i] = aval[acount];
            free(p);
            return;
        }
    }
    acount++; /* pointer was not ours */
    free(p);
}

static char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *p = (char *)malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(p); return NULL; }
    p[n] = 0; fclose(f); *len = n; return p;
}

static void sink_audio(void *user, const float *x, int n) { (void)user; (void)x; (void)n; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s tvoca.bin phonemizer_zh.bin sentence.txt [voice]\n", argv[0]); return 2; }
    long mlen, plen, tlen;
    char *mdata = slurp(argv[1], &mlen), *pblob = slurp(argv[2], &plen), *text = slurp(argv[3], &tlen);
    if (!mdata || !pblob || !text) return 2;
    /* strip trailing newline/CR of the single sentence */
    for (char *p = text + tlen - 1; p >= text && (*p == '\n' || *p == '\r'); p--) *p = 0;

    if (tvp_init(pblob, (size_t)plen)) { fprintf(stderr, "tvp_init: %s\n", tvp_error()); return 2; }
    static int32_t ids[4096], stress[4096];
    int N = tvp_phonemize(text, ids, stress, 4096);
    if (N < 1) { fprintf(stderr, "phonemize -> %d (%s)\n", N, tvp_error()); return 2; }

    static tv_model model;
    if (tv_model_init(&model, mdata, (size_t)mlen)) { fprintf(stderr, "model: %s\n", model.error); return 1; }
    int loaded_base = (int)live_now;

    int voice = argc > 4 ? atoi(argv[4]) : 1;
    int32_t *fd = (int32_t *)malloc((size_t)N * sizeof(int32_t));

    printf("N=%d tokens, loaded_base=%d B, TV_TILE=%d\n", N, loaded_base,
#ifdef TV_TILE
           TV_TILE
#else
           64
#endif
    );
    printf("mult T_frames peak_B largest_B\n");
    double slope_num[6] = {0}; size_t peak[6] = {0};
    for (int mult = 1; mult <= 5; mult++) {
        live_peak = largest_single = 0;
        for (int i = 0; i < N; i++) fd[i] = mult;   /* T = N*mult exactly */
        tv_options opt = {.speed = 1.0f, .noise = NULL, .seed = 7u,
                          .force_durations = fd, .on_audio = sink_audio};
        tv_result r;
        int rc = tv_synthesize(&model, ids, stress, N, voice, &opt, &r);
        if (rc) { printf("mult %d -> ERR %d\n", mult, rc); continue; }
        printf("%d     %8d %10zu %10zu\n", mult, r.n_frames, live_peak, largest_single);
        peak[mult] = live_peak;
        if (r.audio) tv_free(r.audio);
        if (r.durations) tv_free(r.durations);
    }
    /* slope: least squares over consecutive deltas */
    double sx = 0, sy = 0, sxy = 0, sxx = 0; int m = 0;
    for (int mult = 2; mult <= 5; mult++) {
        if (!peak[mult] || !peak[1]) continue;
        double x = (mult - 1) * (double)N, y = (double)peak[mult] - (double)peak[1];
        sx += x; sy += y; sxy += x * y; sxx += x * x; m++;
    }
    if (m >= 2) {
        double b = (m * sxy - sx * sy) / (m * sxx - sx * sx);
        double a = (sy - b * sx) / m;
        printf("\npeak(T) = %.0f + %.1f * T  bytes  (R over %d samples)\n", a, b, m);
        printf("=> %.1f B per frame, intercept %.0f B (fixed tiles + per-token arrays + slop)\n", b, a);
    }
    return 0;
}
