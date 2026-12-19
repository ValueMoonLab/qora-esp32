// Source-filter vocoder of tiny-voca (model.py SourceFilter), batch size 1.
// Matches torch.stft/istft with center=True, constant padding, periodic Hann window.
#include "tv.h"
#include "tv_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define SYNTH_FFT 512
#define SYNTH_HOP 128
#define NOISE_FFT 256
#define NOISE_HOP 64
#define CEP_CAUSAL 80
#define CEP_ANTI 16
#define NOISE_CEP 32
#define HARMONIC_LIMIT 0.47

// ---------------------------------------------------------------- fast float math
// exp: Cody-Waite reduction + degree-6 polynomial (~2 ulp). sincos: quadrant reduction + minimax.
static inline float fast_expf(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    float n = rintf(x * 1.44269504f);
    float r = x - n * 0.693145752f - n * 1.42860677e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666672f + r * (0.0416666679f + r * (0.00833333377f + r * 0.00138888892f)))));
    union { float f; int32_t i; } u = {p};
    u.i += (int32_t)n << 23;
    return u.f;
}

static inline void fast_sincosf(float x, float *s, float *c) {
    float k = rintf(x * 0.636619772f);                  // quadrant
    float r = x - k * 1.57079601f - k * 3.13916473e-07f - k * 5.39030253e-15f;
    float r2 = r * r;
    float sn = r + r * r2 * (-0.166666657f + r2 * (0.00833330024f + r2 * -0.000198409713f));
    float cs = 1.0f + r2 * (-0.5f + r2 * (0.0416666418f + r2 * (-0.00138867637f + r2 * 2.43904487e-05f)));
    int q = (int)k & 3;
    *s = q == 0 ? sn : q == 1 ? cs : q == 2 ? -sn : -cs;
    *c = q == 0 ? cs : q == 1 ? -sn : q == 2 ? -cs : sn;
}

// ---------------------------------------------------------------- FFT with cached tables
// Complex radix-2 FFT of size m (128 or 256) used for real FFTs of size 2m.
typedef struct {
    int m;
    float *tw_re, *tw_im;       // exp(-2 pi i j / m), j < m/2
    float *rw_re, *rw_im;       // exp(-2 pi i k / 2m), k <= m (real-FFT split)
    uint16_t *rev;
} fft_plan;

static fft_plan plans[2];

static const fft_plan *plan_for(int n) {           // n = real size (256 or 512)
    int m = n / 2;
    fft_plan *p = &plans[m == 256];
    if (p->m == m) return p;
    p->tw_re = malloc(m / 2 * sizeof(float)); p->tw_im = malloc(m / 2 * sizeof(float));
    p->rw_re = malloc((m + 1) * sizeof(float)); p->rw_im = malloc((m + 1) * sizeof(float));
    p->rev = malloc(m * sizeof(uint16_t));
    if (!p->tw_re || !p->tw_im || !p->rw_re || !p->rw_im || !p->rev) {
        free(p->tw_re); free(p->tw_im); free(p->rw_re); free(p->rw_im); free(p->rev);
        p->tw_re = p->tw_im = p->rw_re = p->rw_im = NULL;
        p->rev = NULL;
        p->m = 0;
        return NULL;
    }
    for (int j = 0; j < m / 2; j++) { p->tw_re[j] = (float)cos(-2 * M_PI * j / m); p->tw_im[j] = (float)sin(-2 * M_PI * j / m); }
    for (int k = 0; k <= m; k++) { p->rw_re[k] = (float)cos(-2 * M_PI * k / n); p->rw_im[k] = (float)sin(-2 * M_PI * k / n); }
    int bits = 0;
    while ((1 << bits) < m) bits++;
    for (int i = 0; i < m; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
        p->rev[i] = (uint16_t)r;
    }
    p->m = m;
    return p;
}

// In place, unscaled; inverse uses conjugate twiddles.
static void cfft(const fft_plan *p, float *re, float *im, int inverse) {
    int m = p->m;
    for (int i = 0; i < m; i++) {
        int j = p->rev[i];
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    const float sign = inverse ? -1.0f : 1.0f;
    for (int len = 2, step = m / 2; len <= m; len <<= 1, step >>= 1) {
        int half = len / 2;
        for (int i = 0; i < m; i += len)
            for (int k = 0; k < half; k++) {
                float wr = p->tw_re[k * step], wi = sign * p->tw_im[k * step];
                int a = i + k, b = a + half;
                float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
            }
    }
}

// rfft of n real values -> n/2+1 bins, via a complex FFT of size n/2.
static int rfft(const float *x, int n, float *re, float *im, float *zr, float *zi) {
    const fft_plan *p = plan_for(n);
    if (!p) return -1;
    int m = n / 2;
    for (int k = 0; k < m; k++) { zr[k] = x[2 * k]; zi[k] = x[2 * k + 1]; }
    cfft(p, zr, zi, 0);
    for (int k = 0; k <= m; k++) {
        int a = k % m, b = (m - k) % m;
        float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);      // (Z[k] + conj Z[m-k]) / 2
        float orr = 0.5f * (zi[a] + zi[b]), oi = -0.5f * (zr[a] - zr[b]);    // (Z[k] - conj Z[m-k]) / 2i
        float wr = p->rw_re[k], wi = p->rw_im[k];
        re[k] = er + wr * orr - wi * oi;
        im[k] = ei + wr * oi + wi * orr;
    }
    return 0;
}

// irfft: n/2+1 bins -> n real values (imaginary parts of DC and Nyquist ignored, like torch).
static int irfft(const float *re, const float *im, int n, float *x, float *zr, float *zi) {
    const fft_plan *p = plan_for(n);
    if (!p) return -1;
    int m = n / 2;
    for (int k = 0; k < m; k++) {
        float ar = re[k], ai = k ? im[k] : 0.0f;
        float br = re[m - k], bi = (m - k) == m ? 0.0f : -im[m - k];         // conj X[m-k]
        if (k == 0) bi = 0.0f;
        float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
        float wr = p->rw_re[k], wi = -p->rw_im[k];                            // conj W^k
        float orr = dr * wr - di * wi, oi = dr * wi + di * wr;
        zr[k] = er - oi;                                                      // E + i O
        zi[k] = ei + orr;
    }
    cfft(p, zr, zi, 1);
    float inv = 1.0f / m;
    for (int k = 0; k < m; k++) { x[2 * k] = zr[k] * inv; x[2 * k + 1] = zi[k] * inv; }
    return 0;
}

// exp(FFT(cepstrum)) as a complex response: causal part at the start of the buffer,
// anticausal part (reversed) at its end.
static int cepstrum_response(const float *causal, int nc, const float *anti, int na, int n,
                             float *re, float *im, float *buf, float *tr, float *ti) {
    memset(buf, 0, n * sizeof(float));
    memcpy(buf, causal, nc * sizeof(float));
    for (int i = 0; i < na; i++) buf[n - na + i] = anti[na - 1 - i];
    if (rfft(buf, n, re, im, tr, ti)) return -1;
    for (int k = 0; k <= n / 2; k++) {
        float mag = fast_expf(re[k] < -14 ? -14 : re[k] > 6 ? 6 : re[k]);
        float sn, cs;
        fast_sincosf(im[k], &sn, &cs);
        re[k] = mag * cs;
        im[k] = mag * sn;
    }
    return 0;
}

// Two knobs for the harmonic branch, runtime-settable so a listening A/B can be produced without a
// rebuild per variant. Both defaults reproduce the reference model exactly.
//   g_harm_limit: the pulse's spectral ceiling, as a fraction of Nyquist (0.47 -> 11.3 kHz). Lowering
//     it removes the top of the sawtooth, i.e. the "sharp" edge of the glottal source.
//   g_lifter_tau: the quefrency taper 1/(1+i/tau) applied to the cepstrum. Lowering it smooths the
//     spectral envelope, i.e. takes the fine comb of the filter response off the voice.
static float g_harm_limit = HARMONIC_LIMIT;
static float g_lifter_tau = 4.0f;
void tv_set_voc_tone(float harmonic_limit, float lifter_tau) {
    if (harmonic_limit > 0.0f) g_harm_limit = harmonic_limit;
    if (lifter_tau > 0.0f) g_lifter_tau = lifter_tau;
}

static float lifter(int i, int first) {
    if (first == 0 && i == 0) return 2.0f;
    return 1.0f / (1.0f + (float)(first + i) / g_lifter_tau);
}

// Band-limited pulse train with unit power (model.py pulse_train), produced sample by sample.
// The phase is kept in double cycles (exact enough over minutes); everything else is float.
typedef struct {
    const float *f0;
    int T, s;                   // next sample index
    double cycles;
    float k0, k1;               // log f0 at this frame and the next
} pulse_gen;

static float pulse_next(pulse_gen *g) {
    int f = g->s / TV_HOP, i = g->s % TV_HOP;
    if (i == 0) {
        const float *f0 = g->f0;
        int n = f + 1 < g->T ? f + 1 : g->T - 1;
        g->k0 = logf(f0[f] < 1 ? 1.0f : f0[f]);
        g->k1 = logf(f0[n] < 1 ? 1.0f : f0[n]);
    }
    g->s++;
    float w = (float)i / TV_HOP;
    float freq = fast_expf(g->k0 + (g->k1 - g->k0) * w);
    g->cycles += freq * (1.0f / TV_SAMPLE_RATE);
    if (g->cycles >= 1.0) g->cycles -= 1.0;
    float phase = (float)g->cycles;                     // in [0, 1)
    float th = 6.28318531f * phase;
    float harmonics = g_harm_limit * TV_SAMPLE_RATE / freq;
    if (harmonics < 1) harmonics = 1;
    float whole = floorf(harmonics);
    float s_half, c_half, s_core, c_core, s_top, c_top;
    fast_sincosf(0.5f * th, &s_half, &c_half);
    float u = (whole + 0.5f) * phase, v = (whole + 1.0f) * phase;     // reduce in cycles first
    fast_sincosf(6.28318531f * (u - floorf(u)), &s_core, &c_core);
    fast_sincosf(6.28318531f * (v - floorf(v)), &s_top, &c_top);
    float den = 2.0f * s_half;
    float core = fabsf(den) < 1e-7f ? whole : s_core / den - 0.5f;
    float wave = core + (harmonics - whole) * c_top;
    return wave * sqrtf(2.0f / harmonics);
}

static float gaussian(uint64_t *state) {     // xorshift64* + Box-Muller (the engine's own noise)
    float u[2];
    for (int i = 0; i < 2; i++) {
        *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
        u[i] = ((float)((*state * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
    }
    return sqrtf(-2.0f * logf(u[0])) * cosf(6.2831853f * u[1]);
}

// ---------------------------------------------------------------- streaming STFT filter
// One branch of the source-filter head: torch.stft (center=True, constant padding) of a source
// followed by fft/2 zeros, frame m multiplied by its response, torch.istft, first S samples.
// Frames are processed in order; padded positions [m*hop, (m+1)*hop) are final after frame m,
// so memory is a few windows long. The arithmetic order equals the batch computation.
#ifndef VOC_BLOCK
#define VOC_BLOCK 8192               // samples per parallel step of the two branches
#endif
#define FIFO_SIZE (VOC_BLOCK + 1024)
typedef struct {
    int fft, hop, bins, frames, S, P;
    int m;                      // next frame
    int pos;                    // padded index of the next source sample to read
    int harmonic;               // 1: pulses + harmonic response, 0: noise + noise response
    float win[SYNTH_FFT], win2[SYNTH_FFT], window[SYNTH_FFT], ola[SYNTH_FFT], env[SYNTH_FFT];
    float re[SYNTH_FFT / 2 + 1], im[SYNTH_FFT / 2 + 1], rr[SYNTH_FFT / 2 + 1], ri[SYNTH_FFT / 2 + 1];
    float seg[SYNTH_FFT], buf[SYNTH_FFT], tr[SYNTH_FFT], ti[SYNTH_FFT];
    float fifo[FIFO_SIZE];
    int count;                  // samples waiting in fifo
    int produced;               // samples ever appended to fifo
} branch;

typedef struct {
    const float *h, *n;         // head outputs [T][98], [T][36]
    int T;
    pulse_gen pulses;
    const float *noise;         // given noise, or NULL for the generator
    uint64_t rng;
    int noise_pos;
} sources;

static void branch_init(branch *b, int fft_n, int hop, int harmonic, int S) {
    memset(b, 0, sizeof *b);
    b->fft = fft_n, b->hop = hop, b->bins = fft_n / 2 + 1, b->S = S, b->P = fft_n / 2, b->harmonic = harmonic;
    b->frames = 1 + (S + fft_n / 2) / hop;
    for (int i = 0; i < fft_n; i++) {
        b->window[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / fft_n));
        b->win2[i] = b->window[i] * b->window[i];
    }
}

static float next_source(branch *b, sources *src) {
    int j = b->pos++;
    int i = j - b->P;                                   // index in the unpadded source
    if (i < 0 || i >= b->S) return 0.0f;                // centre padding and the fft/2 trailing zeros
    if (b->harmonic) return pulse_next(&src->pulses);
    src->noise_pos++;
    return src->noise ? src->noise[i] : gaussian(&src->rng);
}

// ---- harmonic-branch HF tilt, gated on the model's own frame energy -----------------
// The level-gated output lowpass cannot work: measured (tools/ring_eval.py) it removes 2.0 dB of tail
// HF while taking 4.9 dB away from fricatives - a quiet release and a loud sibilant look identical to any
// level follower. What does separate them is which excitation carries the energy: the ringing release is
// periodic (muting the noise branch made it *brighter*), fricative hiss is not. So trim inside the
// harmonic branch only, in the frequency domain, scaled by how far the frame's predicted log-energy has
// fallen below the utterance peak: a 6 dB/octave corner at g_tilt_ref when the gate is fully open.
static float g_tilt_amt = 0.0f, g_tilt_ref = 2000.0f, g_tilt_lo = 6.0f, g_tilt_hi = 20.0f;
static float g_tilt_gate = 0.0f, g_tilt_pk = -1e9f;
static int g_tilt_n = 0;                       // diagnostics: how far the gate actually opens
static float g_tilt_sum = 0.0f, g_tilt_max = 0.0f;
void tv_harm_tilt_stats(int *frames, float *mean_gate, float *max_gate) {
    *frames = g_tilt_n;
    *mean_gate = g_tilt_n ? g_tilt_sum / (float)g_tilt_n : 0.0f;
    *max_gate = g_tilt_max;
}

void tv_set_harm_tilt(float amount, float f_ref_hz, float lo_db, float hi_db) {
    g_tilt_amt = amount > 0.0f ? amount : 0.0f;
    if (f_ref_hz > 0.0f) g_tilt_ref = f_ref_hz;
    if (lo_db > 0.0f && hi_db > lo_db + 1.0f) { g_tilt_lo = lo_db; g_tilt_hi = hi_db; }
    g_tilt_gate = 0.0f; g_tilt_pk = -1e9f;
    g_tilt_n = 0; g_tilt_sum = 0.0f; g_tilt_max = 0.0f;
}

static int response(branch *b, const sources *src, int j) {
    const int T = src->T;
    if (b->harmonic) {
        const int steps = TV_HOP / SYNTH_HOP;
        float causal[CEP_CAUSAL], anti[CEP_ANTI];
        int sub = j < steps * T - 1 ? j : steps * T - 1;
        int here = sub / steps, next = (sub + 1) / steps < T - 1 ? (sub + 1) / steps : T - 1;
        const float *a = src->h + (size_t)here * 98, *c = src->h + (size_t)next * 98;
        for (int i = 0; i < CEP_CAUSAL; i++) causal[i] = 0.5f * (a[i] + c[i]) * lifter(i, 0);
        for (int i = 0; i < CEP_ANTI; i++) anti[i] = 0.5f * (a[CEP_CAUSAL + i] + c[CEP_CAUSAL + i]) * lifter(i, 1);
        causal[0] += src->h[(size_t)(sub / steps) * 98 + CEP_CAUSAL + CEP_ANTI + sub % steps];
        if (cepstrum_response(causal, CEP_CAUSAL, anti, CEP_ANTI, SYNTH_FFT, b->rr, b->ri, b->buf, b->tr, b->ti))
            return -1;
        if (g_tilt_amt > 0.0f) {
            // Gate on the model's own per-frame log-energy (channel 0 of the harmonic mel), which is the
            // signal that actually says "this frame is a release" - no audio-side level guessing.
            const float e = src->h[(size_t)(sub / steps) * 98 + CEP_CAUSAL + CEP_ANTI + sub % steps] * 8.686f;
            if (e > g_tilt_pk) g_tilt_pk = e;
            else g_tilt_pk -= 2.0f * (float)SYNTH_HOP / TV_SAMPLE_RATE;      // 2 dB/s peak memory
            float want = (g_tilt_pk - e - g_tilt_lo) / (g_tilt_hi - g_tilt_lo);
            if (want < 0.0f) want = 0.0f;
            if (want > 1.0f) want = 1.0f;
            g_tilt_gate += 0.233f * (want - g_tilt_gate);                    // 20 ms follower
            g_tilt_n++; g_tilt_sum += g_tilt_gate;
            if (g_tilt_gate > g_tilt_max) g_tilt_max = g_tilt_gate;
            // x_k = f_k / f_ref = k * (SR / fft_n) / f_ref, scaled by amount and gate.
            const float cs = g_tilt_amt * g_tilt_gate * (float)TV_SAMPLE_RATE / ((float)SYNTH_FFT * g_tilt_ref);
            for (int k = 1; k <= SYNTH_FFT / 2; k++) {                       // 1-pole shape, phase kept
                float x = (float)k * cs;
                b->rr[k] /= sqrtf(1.0f + x * x);
                b->ri[k] /= sqrtf(1.0f + x * x);
            }
        }
    } else {
        const int steps = TV_HOP / NOISE_HOP;
        float ncep[NOISE_CEP];
        int sub = j < steps * T - 1 ? j : steps * T - 1;
        const float *a = src->n + (size_t)(sub / steps) * 36;
        for (int i = 0; i < NOISE_CEP; i++) ncep[i] = a[i] * lifter(i, 0);
        ncep[0] += a[NOISE_CEP + sub % steps];
        if (cepstrum_response(ncep, NOISE_CEP, NULL, 0, NOISE_FFT, b->rr, b->ri, b->buf, b->tr, b->ti))
            return -1;
    }
    return 0;
}

// Process the next frame; appends the samples that became final to the fifo.
static int branch_step(branch *b, sources *src) {
    const int fft_n = b->fft, hop = b->hop, m = b->m;
    if (m == 0) {
        for (int i = 0; i < fft_n; i++) b->win[i] = next_source(b, src);
    } else {
        memmove(b->win, b->win + hop, (fft_n - hop) * sizeof(float));
        for (int i = fft_n - hop; i < fft_n; i++) b->win[i] = next_source(b, src);
    }
    uint64_t t0 = tv_time_us();
    if (response(b, src, m)) return -1;
    tv_prof[TV_CORE_ID()][TV_P_VOC_CEP] += tv_time_us() - t0;
    t0 = tv_time_us();
    for (int i = 0; i < fft_n; i++) b->seg[i] = b->win[i] * b->window[i];
    if (rfft(b->seg, fft_n, b->re, b->im, b->tr, b->ti)) return -1;
    for (int k = 0; k < b->bins; k++) {
        float x = b->re[k] * b->rr[k] - b->im[k] * b->ri[k], y = b->re[k] * b->ri[k] + b->im[k] * b->rr[k];
        b->re[k] = x; b->im[k] = y;
    }
    if (irfft(b->re, b->im, fft_n, b->seg, b->tr, b->ti)) return -1;
    for (int i = 0; i < fft_n; i++) {
        b->ola[i] += b->seg[i] * b->window[i];
        b->env[i] += b->win2[i];
    }
    for (int i = 0; i < hop; i++) {                     // padded positions m*hop + i are final
        int out = m * hop + i - b->P;
        if (out < 0 || out >= b->S) continue;
        float e = b->env[i];
        b->fifo[b->count++] = e > 1e-11f ? b->ola[i] / e : b->ola[i];
        b->produced++;
    }
    memmove(b->ola, b->ola + hop, (fft_n - hop) * sizeof(float));
    memmove(b->env, b->env + hop, (fft_n - hop) * sizeof(float));
    memset(b->ola + fft_n - hop, 0, hop * sizeof(float));
    memset(b->env + fft_n - hop, 0, hop * sizeof(float));
    b->m++;
    tv_prof[TV_CORE_ID()][TV_P_VOC_SHAPE] += tv_time_us() - t0;
    return 0;
}

typedef struct {
    branch *b;
    sources *src;
    int target;                 // run until this many samples were produced
    int err;
} branch_job;

static void branch_run(void *arg) {
    branch_job *j = arg;
    while (j->b->produced < j->target && j->b->m < j->b->frames)
        if (branch_step(j->b, j->src)) { j->err = -1; break; }
}

// Trim of the vocoder's explicit noise excitation. The model predicts a noise-branch cepstrum per
// frame; when that branch is over-predicted the voice gains a broadband hiss that reads as
// electronic. 1.0 = as trained. Set before synthesis; it cannot change the harmonic branch.
static float g_noise_gain = 1.0f;
void tv_set_noise_gain(float g) { g_noise_gain = g; }

// Voiced-only trim of the noise branch. Muting the branch everywhere (g_noise_gain = 0) also deletes
// fricatives and breath, which sounds worse than the buzz; but the complaint about "background noise"
// is about what happens *under* the voiced part. So: install the model's own per-frame voicing flag
// (prosody channel 1, T entries) together with the gain to apply on voiced frames only. Unvoiced
// frames keep the trained noise level. The gain is followed with a 3 ms one-pole so frame edges do not
// click. voiced = NULL or gain = 1.0 reproduces the trained signal exactly.
static const uint8_t *g_voiced = NULL;
static float g_noise_voiced = 1.0f;
void tv_set_noise_voiced(float gain) { g_noise_voiced = gain; }
void tv_set_voiced_flag(const uint8_t *voiced) { g_voiced = voiced; }

// ---- de-ringer ---------------------------------------------------------------
// Real recordings also brighten as a syllable releases (measured with tools/tail_probe.py on the
// reference voice files: +6 dB of 2-5 kHz share, +16 dB of 5-11 kHz share), but this vocoder
// overshoots to +13 / +23 dB - the excess is what the ear calls a "machine tail" (user verdict,
// 2026-12-16, after A beat every global denoise variant). So trim HF energy only in frames that have
// fallen well below the utterance's own peak, leaving the vowel body - and fricatives, which are loud
// - alone. Causal 2nd-order lowpass blended by a level follower: no FFT, no extra buffers.
static float g_ring_depth = 0.0f;            // 0 = off (bit-identical to the trained engine)
static float g_ring_lo = 0.2512f;            // power ratio where the trim starts (-6 dB)
static float g_ring_inv = 1.0f / (0.2512f - 0.01f);   // and reaches 1.0 at -20 dB
static float g_b0 = 0.f, g_b1 = 0.f, g_b2 = 0.f, g_a1 = 0.f, g_a2 = 0.f;
void tv_set_deringer(float depth, float fc_hz, float start_db, float end_db) {
    g_ring_depth = depth < 0.0f ? 0.0f : depth > 1.0f ? 1.0f : depth;
    if (start_db < -0.5f && end_db < start_db - 2.0f) {
        g_ring_lo = powf(10.0f, start_db * 0.1f);
        g_ring_inv = 1.0f / (g_ring_lo - powf(10.0f, end_db * 0.1f));
    }
    if (fc_hz <= 0.0f) fc_hz = 3000.0f;
    if (fc_hz > 0.45f * TV_SAMPLE_RATE) fc_hz = 0.45f * TV_SAMPLE_RATE;
    float w = 6.28318531f * fc_hz / TV_SAMPLE_RATE, cw = cosf(w), sw = sinf(w);
    float al = sw / (2.0f * 0.7071f), a0 = 1.0f + al;
    g_b0 = (1.0f - cw) * 0.5f / a0; g_b1 = (1.0f - cw) / a0; g_b2 = g_b0;
    g_a1 = -2.0f * cw / a0; g_a2 = (1.0f - al) / a0;
}

int tv_vocoder_stream(const float *h, const float *n, const float *f0, const float *noise, uint64_t seed, int T,
                      tv_audio_fn sink, void *user) {
    const int S = T * TV_HOP;
    if (!plan_for(SYNTH_FFT) || !plan_for(NOISE_FFT)) {
        fprintf(stderr, "tv: vocoder out of memory (FFT plan tables)\n");
        return -1;
    }
    branch *hb = tv_alloc(sizeof(branch)), *nb = tv_alloc(sizeof(branch));
    float *out = tv_alloc(VOC_BLOCK * sizeof(float));
    // The last allocations of a sentence, on the chip with no PSRAM. Report instead of writing
    // through a NULL pointer (the old behaviour was a StoreProhibited panic mid-utterance).
    // tv_alloc (not libc malloc): the no-PSRAM board routes the engine through the arena; the
    // general heap left after the arena carve cannot serve a contiguous 30 KB block any more.
    if (!hb || !nb || !out) {
        fprintf(stderr, "tv: vocoder out of memory (branch %u x2 + block %u B)\n",
                (unsigned)sizeof(branch), (unsigned)(VOC_BLOCK * sizeof(float)));
        tv_free(hb); tv_free(nb); tv_free(out);
        return -1;
    }
    sources src = {h, n, T, {f0, T, 0, 0, 0, 0}, noise, 0x9E3779B97F4A7C15ULL ^ (seed << 1 | 1), 0};
    branch_init(hb, SYNTH_FFT, SYNTH_HOP, 1, S);
    branch_init(nb, NOISE_FFT, NOISE_HOP, 0, S);
    int emitted = 0;
    float vg = 1.0f;                                   // persists across blocks: no boundary click
    const float vc = 1.0f - expf(-1.0f / (0.003f * (float)TV_SAMPLE_RATE));
    const int gate = (g_voiced != NULL) && (g_noise_voiced != 1.0f);
    const int ring = g_ring_depth > 0.0f;
    // level follower + biquad state, live across blocks so tile boundaries cannot click
    float env = 0.0f, pk = 1e-9f, rr = 0.0f, x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
    // Gate on the POWER envelope, not |x|: a release frame is HF/pulse-peak dominated, so its crest
    // factor is far higher than a vowel's and an amplitude follower sees no dip there (measured: an
    // |x| follower left the 15-25 dB-down frames almost untouched).
    const float aE = 1.0f - expf(-1.0f / (0.008f * (float)TV_SAMPLE_RATE));   // 8 ms power envelope
    const float aR = 1.0f - expf(-1.0f / (0.025f * (float)TV_SAMPLE_RATE));   // 25 ms trim smoothing
    const float aP = 1.0f - expf(-1.0f / (1.500f * (float)TV_SAMPLE_RATE));   // 1.5 s peak memory
    const float r_lo = g_ring_lo, r_inv = g_ring_inv;
    while (emitted < S) {
        // Both branches advance on their own core until they cover the next block.
        int target = emitted + VOC_BLOCK < S ? emitted + VOC_BLOCK : S;
        branch_job jh = {hb, &src, target, 0}, jn = {nb, &src, target, 0};
        tv_parallel2(branch_run, &jh, &jn);
        if (jh.err || jn.err) {
            fprintf(stderr, "tv: vocoder FFT plan failure\n");
            tv_free(hb); tv_free(nb); tv_free(out);
            return -1;
        }
        int k = target - emitted;
        if (!gate) {
            for (int i = 0; i < k; i++) out[i] = hb->fifo[i] + g_noise_gain * nb->fifo[i];
        } else {
            for (int i = 0; i < k; i++) {
                int f = (emitted + i) / TV_HOP;
                float want = (f < T && g_voiced[f]) ? g_noise_voiced : 1.0f;
                vg += vc * (want - vg);
                out[i] = hb->fifo[i] + g_noise_gain * vg * nb->fifo[i];
            }
        }
        if (ring) {
            for (int i = 0; i < k; i++) {
                float y = out[i];
                env += aE * (y * y - env);
                if (env > pk) pk = env; else pk += aP * (env - pk);
                float ratio = env / (pk + 1e-20f);
                float want = ratio < r_lo ? (r_lo - ratio) * r_inv : 0.0f;
                if (want > 1.0f) want = 1.0f;
                rr += aR * (want - rr);
                float lp = g_b0 * y + g_b1 * x1 + g_b2 * x2 - g_a1 * y1 - g_a2 * y2;
                x2 = x1; x1 = y; y2 = y1; y1 = lp;
                out[i] = y - g_ring_depth * rr * (y - lp);
            }
        }
        memmove(hb->fifo, hb->fifo + k, (hb->count - k) * sizeof(float)); hb->count -= k;
        memmove(nb->fifo, nb->fifo + k, (nb->count - k) * sizeof(float)); nb->count -= k;
        sink(user, out, k);
        emitted += k;
    }
    tv_free(hb); tv_free(nb); tv_free(out);
    return 0;
}

typedef struct { float *dst; int n; } collect_state;
static void collect(void *user, const float *x, int n) {
    collect_state *c = user;
    memcpy(c->dst + c->n, x, n * sizeof(float));
    c->n += n;
}

int tv_vocoder(const float *h, const float *n, const float *f0, const float *noise, int T, float *audio) {
    collect_state c = {audio, 0};
    return tv_vocoder_stream(h, n, f0, noise, 0, T, collect, &c);
}
