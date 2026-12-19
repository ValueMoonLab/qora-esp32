// tiny-voca on the ESP32-S3: run the test vector from the `testvec` partition with the
// model from the `model` partition, report timings, and stream prosody + audio back over
// the console as base64 ("TVDUMP" blocks, decoded by esp32/tools/serial_dump.py).
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tv.h"
#include "tv_kernels.h"
#include "tv_arena.h"
#include "tv_budget.h"
#include "i2s_player.h"
#include "board.h"
#include "phonemize.h"
#include "sentences.h"

static const void *map_partition(const char *label, size_t *size) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
    if (!p) { printf("partition %s not found\n", label); return NULL; }
    const void *ptr;
    esp_partition_mmap_handle_t handle;
    if (esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &ptr, &handle) != ESP_OK) {
        printf("mmap of %s failed\n", label);
        return NULL;
    }
    *size = p->size;
    return ptr;
}

static void dump_base64(const char *name, const void *data, size_t n, int rows, int cols) {
    static const char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t *p = data;
    printf("TVDUMP %s %d %d\n", name, rows, cols);
    char line[97];
    int k = 0;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        line[k++] = tab[v >> 18 & 63];
        line[k++] = tab[v >> 12 & 63];
        line[k++] = i + 1 < n ? tab[v >> 6 & 63] : '=';
        line[k++] = i + 2 < n ? tab[v & 63] : '=';
        if (k == 96 || i + 3 >= n) { line[k] = 0; printf("%s\n", line); k = 0; }
    }
    printf("TVDUMP_END %s\n", name);
}

typedef struct {
    int64_t t0;
    const int32_t *golden_durations;
    float *prosody;
    int prosody_rows;
    int oom;
} run_state;

static void on_tensor(void *user, const char *name, int dtype, const void *data, int rows, int cols) {
    run_state *s = user;
    static const char *stages[] = {"encoder.final", "durations", "prosody_stack.final", "acoustic_stack.final", "audio"};
    for (int i = 0; i < 5; i++)
        if (!strcmp(name, stages[i])) printf("  %-22s at %7.1f ms\n", name, (esp_timer_get_time() - s->t0) / 1000.0);
    if (!strcmp(name, "durations") && s->golden_durations) {
        int differ = 0;
        for (int i = 0; i < cols; i++) differ += ((const int32_t *)data)[i] != s->golden_durations[i];
        printf("  durations vs golden: %d of %d differ\n", differ, cols);
    }
    if (!strcmp(name, "prosody")) {
        if (s->prosody) return;
        float *p = tv_alloc((size_t)rows * cols * 4);
        if (!p) { s->oom = 1; return; }
        memcpy(p, data, (size_t)rows * cols * 4);
        s->prosody = p;
        s->prosody_rows = rows;
    }
}

static tv_model model;
static tv_file test;
static int have_test;

static int test_entry(const char *name, const tv_entry **out, uint32_t dtype, uint32_t ndim, int rows) {
    const tv_entry *e = tv_file_find(&test, name);
    if (!e || e->dtype != dtype || e->ndim != ndim || (rows >= 0 && e->shape[0] != (uint32_t)rows) ||
        !e->shape[0] || !tv_file_get(&test, name, dtype, e->shape[0])) {
        printf("test vector incomplete: %s\n", name);
        return -1;
    }
    if (out) *out = e;
    return 0;
}

static void run_test(void) {
    if (!have_test) { printf("no test vector\n"); return; }
    const tv_entry *ids_e = NULL, *noise_e = tv_file_find(&test, "noise");
    if (test_entry("ids", &ids_e, TV_I32, 1, -1)) return;
    int n = (int)ids_e->shape[0];
    if (test_entry("stress", NULL, TV_I32, 1, n) || test_entry("voice", NULL, TV_I32, 1, -1) ||
        test_entry("durations", NULL, TV_I32, 1, n) || test_entry("noise", NULL, TV_F32, 1, -1))
        return;
    const int32_t *ids = tv_file_get(&test, "ids", TV_I32, (uint32_t)n);
    const int32_t *stress = tv_file_get(&test, "stress", TV_I32, (uint32_t)n);
    const int32_t *voice = tv_file_get(&test, "voice", TV_I32, 1);
    const int32_t *golden = tv_file_get(&test, "durations", TV_I32, (uint32_t)n);
    const float *noise = tv_file_get(&test, "noise", TV_F32, noise_e->shape[0]);
    if (!ids || !stress || !voice || !golden || !noise) {
        printf("test vector incomplete: lookup\n");
        return;
    }
    run_state st = {.golden_durations = golden};
    tv_options opt = {.speed = 1.0f, .noise = noise, .debug = on_tensor, .debug_user = &st};
    tv_result r;
    tv_profile_reset();
    st.t0 = esp_timer_get_time();
    int rc = tv_synthesize(&model, ids, stress, n, *voice, &opt, &r);
    double ms = (esp_timer_get_time() - st.t0) / 1000.0;
    if (rc) { printf("synthesize failed: %d\n", rc); return; }
    double audio_ms = 1000.0 * r.n_samples / TV_SAMPLE_RATE;
    tv_profile_report();
    printf("RESULT %d frames, %.0f ms of audio in %.0f ms (%.2fx real time), QACC saturations %ld\n", r.n_frames,
           audio_ms, ms, audio_ms / ms, r.qacc_saturations);
    {   // the production path (no debug hook: fused epilogues) must give the same audio
        tv_options o2 = opt;
        o2.debug = NULL;
        tv_result r2;
        int64_t t1 = esp_timer_get_time();
        if (tv_synthesize(&model, ids, stress, n, *voice, &o2, &r2) == 0) {
            int same = r2.n_samples == r.n_samples && !memcmp(r2.audio, r.audio, (size_t)r.n_samples * 4);
            printf("production path: %.0f ms, audio %s\n", (esp_timer_get_time() - t1) / 1000.0, same ? "bit-identical" : "DIFFERS");
            tv_free(r2.audio); tv_free(r2.durations);
        }
    }
    if (st.oom) printf("  warning: out of memory, dumped tensors may be incomplete\n");
    if (st.prosody) dump_base64("prosody", st.prosody, (size_t)st.prosody_rows * 12, st.prosody_rows, 3);
    dump_base64("audio", r.audio, (size_t)r.n_samples * 4, 1, r.n_samples);
    tv_free(st.prosody);
    tv_free(r.audio); tv_free(r.durations);
    printf("TVDUMP_DONE\n");
}

// SYN <voice> <seed> <n> <id,id,...> <stress,stress,...>
static void run_syn(char *line) {
    int voice, n;
    unsigned seed;
    char *rest;
    if (sscanf(line, "SYN %d %u %d", &voice, &seed, &n) != 3 || n < 1 || n > 512) { printf("ERR bad command\n"); return; }
    rest = line;
    for (int i = 0; i < 4 && rest; i++) rest = strchr(rest + 1, ' ');
    int32_t *ids = tv_alloc(n * 4), *stress = tv_alloc(n * 4);
    if (!ids || !stress) { printf("ERR out of memory\n"); tv_free(ids); tv_free(stress); return; }
    char *tok = rest ? strtok(rest + 1, " ") : NULL;
    char *ids_s = tok, *str_s = tok ? strtok(NULL, " \r\n") : NULL;
    int ok = ids_s && str_s;
    for (int i = 0; ok && i < n; i++) {
        ids[i] = strtol(ids_s, &ids_s, 10); if (*ids_s == ',') ids_s++;
        stress[i] = strtol(str_s, &str_s, 10); if (*str_s == ',') str_s++;
        ok = ids[i] >= 0 && ids[i] < model.vocab_size && stress[i] >= 0 && stress[i] < model.stress_levels;
    }
    if (!ok) { printf("ERR bad tokens\n"); tv_free(ids); tv_free(stress); return; }
    tv_options opt = {.speed = 1.0f, .seed = seed};
    tv_result r;
    tv_profile_reset();
    int64_t t0 = esp_timer_get_time();
    int rc = tv_synthesize(&model, ids, stress, n, voice, &opt, &r);
    double ms = (esp_timer_get_time() - t0) / 1000.0;
    tv_free(ids); tv_free(stress);
    if (rc) { printf("ERR synthesize %d\n", rc); return; }
    printf("RESULT tokens=%d frames=%d audio_ms=%.1f synth_ms=%.1f saturations=%ld free_psram=%u\n", n, r.n_frames,
           1000.0 * r.n_samples / TV_SAMPLE_RATE, ms, r.qacc_saturations, (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    tv_profile_report();
    int16_t *pcm = tv_alloc((size_t)r.n_samples * 2);
    if (!pcm) { printf("ERR out of memory for pcm dump\n"); tv_free(r.audio); tv_free(r.durations); return; }
    for (int i = 0; i < r.n_samples; i++) {
        float v = r.audio[i] * 32767.0f;
        pcm[i] = (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
    }
    dump_base64("pcm", pcm, (size_t)r.n_samples * 2, 1, r.n_samples);
    tv_free(pcm); tv_free(r.audio); tv_free(r.durations);
    printf("DONE\n");
}

// The phase envelopes (TV_TILE_BYTES, TV_FRAME_RAM, TV_TOKEN_RAM, TV_VOC_FIXED, TV_VOC_RAM,
// TV_STREAM_SLOP) and the gates derived from them live in tv_budget.h, shared with the host
// models (engine/host/zhsay.c, engine/host/arenatest.c). They are measured, not estimated:
// engine/host/peak.c over the real allocation sequence of tv_synthesize.

// Frames that fit in the free PSRAM: ~2.7 KB per frame at the peak (tiled stacks, streaming
// vocoder) plus ~0.7 MB of fixed tile and vocoder buffers; the largest single buffer is
// T x 768 bytes. The model itself handles at most 3000 frames.
static int frame_budget(void) {
    if (!heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) {
        // No PSRAM: the budget is whatever the largest internal block can hold for the two
        // phases, and the model must already be loaded for this to be measured honestly.
        // With the arena up, engine scratch lives in one contiguous block, so its largest free
        // run is stable call to call (general-heap fragmentation no longer touches the budget).
        long blk = tv_arena_ready() ? (long)tv_arena_largest_run()
                                    : (long)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
        // Two envelopes must fit: the stack phase (tile + per-frame arrays) and the vocoder
        // phase (fixed branch/block/chunk + per-frame ph and voc arrays), each plus the
        // in-flight stream-chunk slop. Take the tighter (tv_budget.h, the shared model).
        long f = tv_budget_frames(blk);
        printf("frame budget from %s (%u B largest %s, free %u): %ld frames\n",
               tv_arena_ready() ? "arena" : "internal RAM", (unsigned)blk,
               tv_arena_ready() ? "run" : "block",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), f);
        return f > 0 ? (int)f : 0;
    }
    long total = (long)heap_caps_get_free_size(MALLOC_CAP_SPIRAM) - TV_PSRAM_RESERVED_BYTES;
    long largest = (long)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) - TV_PSRAM_LARGEST_RESERVE;
    long frames = total / TV_PSRAM_FRAME_BYTES;
    if (largest / TV_PSRAM_FRAME_LARGEST < frames) frames = largest / TV_PSRAM_FRAME_LARGEST;
    if (frames > TV_PSRAM_MAX_FRAMES) frames = TV_PSRAM_MAX_FRAMES;
    return frames > 0 ? (int)frames : 0;
}

// Streams synthesized audio to the speaker in 0.2 s chunks (clipped at +-0.99).
typedef struct {
    int16_t *chunk;
    int fill;
    float peak;
    int64_t t_first;            // when the first samples arrived
    int oom;                    // a chunk allocation failed: dropped audio
} stream_state;

#define STREAM_CHUNK 4800

static void stream_flush(stream_state *st) {
    if (!st->fill) return;
    // Backpressure: every queued chunk stays a live 9.6 KB arena block until the player task
    // drains it, and the queue is 8 deep — measured on the cardputer, the arena fragments
    // mid-sentence (9,664 B fails with >20 KB free) and the speaker starves anyway. Keep at
    // most one chunk in flight; synthesis of the next one then overlaps its playback.
    while (i2s_player_pending() > 0) vTaskDelay(pdMS_TO_TICKS(20));
    board_play(st->chunk, st->fill);                 // the player frees it
    st->chunk = NULL;
    st->fill = 0;
}

static void on_audio(void *user, const float *x, int n) {
    stream_state *st = user;
    if (st->oom) return;                             // already reported; drop the rest
    if (!st->t_first) st->t_first = esp_timer_get_time();
    for (int i = 0; i < n; i++) {
        if (!st->chunk) {
            st->chunk = tv_alloc(STREAM_CHUNK * 2);
            if (!st->chunk) { st->oom = 1; return; }  // discard this sample and the rest
        }
        float v = x[i];
        if (fabsf(v) > st->peak) st->peak = fabsf(v);
        v = v > 0.99f ? 0.99f : v < -0.99f ? -0.99f : v;
        st->chunk[st->fill++] = (int16_t)lrintf(v * 32767.0f);
        if (st->fill == STREAM_CHUNK) stream_flush(st);
    }
}

static int profiling = 0;

// Matmul placement experiment on a real layer (acoustic block 0 expand: 640 x 192).
static void mmbench(void) {
    // This bench exists to compare weight placement across memory types, so every buffer it
    // needs is PSRAM-specific. On a PSRAM-less chip the allocations return NULL and the memcpy
    // below faults: refuse instead.
    if (!heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) {
        printf("mmbench needs PSRAM (it benchmarks flash vs PSRAM vs SRAM): not available here\n");
        return;
    }
    tv_linear L = model.block_storage[6].expand;
    const int K = L.K, N = L.N, npad = (N + 15) / 16 * 16;
    int8_t *w_ps = heap_caps_aligned_alloc(16, (size_t)npad * K + 64, MALLOC_CAP_SPIRAM);
    if (!w_ps) { printf("mmbench: out of memory for PSRAM weights\n"); return; }
    memcpy(w_ps, L.wq, (size_t)npad * K);
    for (int rows = 16; rows <= 64; rows *= 4) {
        int8_t *x_ps = tv_alloc((size_t)rows * K), *x_in = heap_caps_aligned_alloc(16, (size_t)rows * K + 64, MALLOC_CAP_INTERNAL);
        float *y_ps = tv_alloc((size_t)rows * N * 4), *y_in = rows <= 16 ? heap_caps_malloc((size_t)rows * N * 4, MALLOC_CAP_INTERNAL) : NULL;
        if (!x_ps || !x_in || !y_ps || (rows <= 16 && !y_in)) {
            printf("mmbench: out of memory at %d rows\n", rows);
            tv_free(x_ps); if (x_in) heap_caps_free(x_in);
            tv_free(y_ps); if (y_in) heap_caps_free(y_in);
            break;
        }
        for (int i = 0; i < rows * K; i++) x_ps[i] = x_in[i] = (int8_t)((i * 37) % 127 - 63);
        struct { const char *name; const int8_t *w, *x; float *y; } cfg[] = {
            {"W flash, x PSRAM, y PSRAM", L.wq, x_ps, y_ps}, {"W PSRAM, x PSRAM, y PSRAM", w_ps, x_ps, y_ps},
            {"W flash, x SRAM,  y PSRAM", L.wq, x_in, y_ps}, {"W flash, x SRAM,  y SRAM", L.wq, x_in, y_in},
            {"W PSRAM, x SRAM,  y SRAM", w_ps, x_in, y_in}};
        for (int c = 0; c < 5; c++) {
            if (!cfg[c].y) continue;
            tv_linear l2 = L;
            l2.wq = cfg[c].w;
            int64_t best = INT64_MAX;
            for (int rep = 0; rep < 3; rep++) {
                int64_t t0 = esp_timer_get_time();
                tv_epilogue e = {TV_EPI_STORE, 0, NULL};
                tv_linear_run(&l2, cfg[c].x, rows, cfg[c].y, &e);
                int64_t dt = esp_timer_get_time() - t0;
                if (dt < best) best = dt;
            }
            printf("  rows %2d  %-28s %6lld us  %6.0f MMAC/s\n", rows, cfg[c].name, (long long)best, (double)rows * N * K / best);
        }
        tv_free(x_ps); heap_caps_free(x_in); tv_free(y_ps); if (y_in) heap_caps_free(y_in);
    }
    heap_caps_free(w_ps);
}

static int say_pieces, say_piece_cap;   // pieces produced by one say(); runaway guard (tv_budget.h)

// One piece of text: phonemize, synthesize, queue for playback. Splits at clauses when too long,
// then hard-splits at CJK codepoint boundaries until every chunk fits the frame/token budget.
static int say_piece(char *text, int voice, unsigned seed, int depth) {
    static int32_t ids[512], stress[512];
    if (++say_pieces > say_piece_cap) { printf("  too many pieces (cap %d): %s\n", say_piece_cap, text); return -1; }
    // arena v2: the previous piece's audio tail (player-owned stream chunks) must be freed
    // before this piece's budget is computed, or its largest run collapses mid-paragraph
    // (measured 180176 -> 139360 -> 129664 -> 114240 B, budget 42 -> 20 -> 15 -> 7 frames).
    // Waiting for the audible tail to finish before the next sentence is correct TTS anyway.
    // PSRAM boards keep the old overlap: their budget comes from PSRAM, not the arena.
    if (!heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) i2s_player_drain();
    int n = tvp_phonemize(text, ids, stress, 512);
    if (n == -2 || n > 0) {
        stream_state st = {0};
        st.oom = 0;
        board_show_text(text);
        tv_profile_reset();
        int budget = frame_budget();
        if (budget <= 0) { printf("  out of memory (frame budget %d): %s\n", budget, text); return -1; }
        // The predict phase runs before any frame buffer exists but holds ~5150 B/token; on a
        // PSRAM-less chip it is its own envelope (n*5150 + slop <= run, tv_budget.h), independent
        // of the frame budget. Only the in-flight stream chunks compete with it at that point.
        int tokens_fit = 1;
        if (n > 0 && !heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) {
            long blk = tv_arena_ready() ? (long)tv_arena_largest_run()
                                        : (long)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
            tokens_fit = tv_budget_token_fit(blk, n);
        }
        tv_options opt = {.speed = 1.0f, .seed = seed, .max_frames = budget, .on_audio = on_audio, .audio_user = &st};
        tv_result r = {0};
        int64_t t0 = esp_timer_get_time();
        int rc = (n > 0 && tokens_fit) ? tv_synthesize(&model, ids, stress, n, voice, &opt, &r) : TV_TOO_LONG;
        if (rc == 0) {
            stream_flush(&st);
            double ms = (esp_timer_get_time() - t0) / 1000.0, audio_ms = 1000.0 * r.n_samples / TV_SAMPLE_RATE;
            printf("  [%d phonemes, %d frames, %.2f s audio, first sound after %.2f s, done after %.2f s, peak %.2f] %s\n",
                   n, r.n_frames, audio_ms / 1000, (st.t_first - t0) / 1e6, ms / 1000, st.peak, text);
            if (st.oom) printf("  out of memory while streaming: audio is incomplete\n");
            tv_free(r.durations);
            if (profiling) tv_profile_report();
            return 0;
        }
        if (rc == TV_OOM) { printf("  out of memory, sentence skipped (split it or reboot): %s\n", text); return -1; }
        if (rc != TV_TOO_LONG) { printf("  synthesis failed (%d): %s\n", rc, text); return -1; }
        printf("  TOO_LONG via %s: free %u largest %u\n", tokens_fit ? "frames" : "tokens",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        if (depth >= TV_SPLIT_DEPTH_CAP) { printf("  too long for memory (depth cap, %d frames, budget %d): %s\n", r.n_frames, opt.max_frames, text); return -1; }
        // Split a private copy with slack: CJK splits insert NULs by shifting the tail, and the
        // parts[] pointers below must not move while we recurse (children copy again on failure).
        int len = (int)strlen(text);
        char *copy = malloc((size_t)len + 64);
        if (!copy) { printf("  out of memory splitting: %s\n", text); return -1; }
        memcpy(copy, text, (size_t)len + 1);
        int csize = len + 64, done = 0;
        if (depth == 0) {
            char *parts[32];
            int k = tv_split_clauses(copy, csize, parts, 32);
            if (k > 1) {
                for (int i = 0; i < k; i++) say_piece(parts[i], voice, seed + 101 * i, 1);
                done = 1;
            }
        }
        if (!done) {
            char *halves[2];
            if (tv_split_hard(copy, csize, halves) == 2) {
                for (int i = 0; i < 2; i++) say_piece(halves[i], voice, seed + 101 * i, depth + 1);
                done = 1;
            }
        }
        free(copy);
        if (done) return 0;
        printf("  too long for memory (%d frames, budget %d): %s\n", r.n_frames, opt.max_frames, text);
        return -1;
    }
    printf("  cannot phonemize: %s (%s)\n", tvp_error(), text);
    return -1;
}

#define MAX_VOICE_NAMES 16
static const char *const VOICE_NAMES[] = {"F2", "M2", "M3"};   // qora-voca-zh ships three
static char voice_name_buf[MAX_VOICE_NAMES][9];                 // 8 ASCII bytes + NUL
static int voice_name_count;                                   // container names, 0 = fallback
static int voice_id = 1;      // M2

// Optional voice.names tensor: i8 [num_voices][8], NUL-padded ASCII. The engine does not need it;
// when it is absent or does not match, the old F2/M2/M3 names are used for the first three voices.
static void load_voice_names(void) {
    voice_name_count = 0;
    const tv_entry *e = tv_file_find(&model.file, "voice.names");
    if (!e || e->dtype != TV_I8 || e->ndim != 2 || e->shape[1] != 8 ||
        (int)e->shape[0] != model.num_voices || model.num_voices > MAX_VOICE_NAMES) {
        if (model.num_voices > (int)(sizeof VOICE_NAMES / sizeof *VOICE_NAMES))
            printf("voice.names missing: %d voices, only %u named\n", model.num_voices,
                   (unsigned)(sizeof VOICE_NAMES / sizeof *VOICE_NAMES));
        return;
    }
    const char *p = (const char *)(model.file.base + e->offset);
    for (int i = 0; i < model.num_voices; i++) {
        int len = 0;
        while (len < 8 && p[(size_t)i * 8 + len]) len++;
        memcpy(voice_name_buf[i], p + (size_t)i * 8, (size_t)len);
        voice_name_buf[i][len] = 0;
    }
    voice_name_count = model.num_voices;
}

static const char *voice_name(int i) {
    if (i >= 0 && i < voice_name_count) return voice_name_buf[i];
    if (i >= 0 && i < (int)(sizeof VOICE_NAMES / sizeof *VOICE_NAMES)) return VOICE_NAMES[i];
    return "?";
}

static int voice_find(const char *name) {
    for (int i = 0; i < model.num_voices && i < MAX_VOICE_NAMES; i++)
        if (!strcmp(name, voice_name(i))) return i;
    return -1;
}

static const char *voice_names(void) {
    static char buf[MAX_VOICE_NAMES * 9];
    buf[0] = 0;
    for (int i = 0; i < model.num_voices && i < MAX_VOICE_NAMES; i++) {
        if (i) strcat(buf, "|");
        strcat(buf, voice_name(i));
    }
    return buf;
}

#define SAY_BUF 2048
// Copy a sentence into SAY_BUF, keeping the two bytes of slack tv_finish_text/tv_split_sentences
// expect. Oversized input is cut on a UTF-8 codepoint boundary so no multibyte sequence is split.
static int copy_sentence(char *dst, size_t cap, const char *src) {
    size_t len = strlen(src), max = cap - 3;
    if (len <= max) { memcpy(dst, src, len + 1); return 0; }
    size_t cut = max;
    while (cut > 0 && ((unsigned char)src[cut] & 0xC0) == 0x80) cut--;
    memcpy(dst, src, cut);
    dst[cut] = 0;
    return 1;
}

static void say(char *line) {
    static char buf[SAY_BUF];
    if (copy_sentence(buf, sizeof buf, line))
        printf("sentence too long, truncated at %u bytes\n", (unsigned)(sizeof buf - 3));
    tv_finish_text(buf);
    say_pieces = 0;
    say_piece_cap = tv_split_piece_cap((long)strlen(buf));
    char *parts[64];
    int k = tv_split_sentences(buf, sizeof buf, parts, 64);
    for (int i = 0; i < k; i++) say_piece(parts[i], voice_id, (unsigned)i, 0);
}

// Line input with echo and backspace (works in idf.py monitor and from scripts).
static int read_line(char *buf, int size) {
    int n = 0;
    for (;;) {
        int c = fgetc(stdin);
        if (c == EOF) { vTaskDelay(pdMS_TO_TICKS(10)); continue; }
        if (c == '\r' || c == '\n') {
            if (n == 0) continue;           // second half of CRLF, or an empty line
            putchar('\n'); fflush(stdout);
            buf[n] = 0;
            return n;
        }
        if (c == 0x7f || c == 0x08) {
            if (n) { n--; fputs("\b \b", stdout); fflush(stdout); }
            continue;
        }
        if (n < size - 1 && (c >= 0x20 || c == '\t')) {
            buf[n++] = (char)c;
            putchar(c); fflush(stdout);
        }
    }
}

static void run(void *arg) {
    size_t msize = 0, tsize = 0, psize = 0;
    int have_model = 0;
    // Board-agnostic budget line. On a PSRAM-less chip this is the only number that says how
    // far the engine can get, and it has to print before model init, which is where such boards die.
    printf("heap: internal %u (largest block %u), PSRAM %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    // Engine-dedicated internal-RAM arena, before any tv_alloc (i.e. before model load). Only on
    // PSRAM-less boards: with PSRAM the engine prefers SPIRAM and the arena would waste internal
    // RAM. If init fails the gates below fall back to the largest-free-block basis (today's code).
    if (!heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) {
        if (tv_arena_init(176 * 1024)) {
            tv_arena_selftest();
            printf("arena %u B, largest run %u B\n", (unsigned)tv_arena_size(), (unsigned)tv_arena_largest_run());
        } else printf("arena off\n");
    }
    const void *mdata = map_partition("model", &msize), *tdata = map_partition("testvec", &tsize);
    const void *pdata = map_partition("phonemizer", &psize);
    printf("mapped: model ");
    if (mdata) printf("%u bytes @ %p", (unsigned)msize, mdata); else printf("missing");
    printf(", testvec ");
    if (tdata) printf("%u bytes @ %p", (unsigned)tsize, tdata); else printf("missing");
    printf(", phonemizer ");
    if (pdata) printf("%u bytes @ %p\n", (unsigned)psize, pdata); else printf("missing\n");
    if (!mdata) goto done;
    int64_t t = esp_timer_get_time();
    // Budget line for the acoustic engine. Before the memory work a tile needed ~1 MB of scratch,
    // which no PSRAM-less chip can serve. It now needs 89,600 B of tile (TV_TILE=8 on cardputer) plus
    // ~22 KB of resident tables, so the gate is a floor on the largest internal block, not the
    // presence of PSRAM: below it the audio path is refused, above it the load is attempted and
    // tv_model_init's own error is reported if the arithmetic turns out optimistic.
    unsigned largest_int = tv_arena_ready() ? (unsigned)tv_arena_largest_run()
                                            : (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
    if (!heap_caps_get_free_size(MALLOC_CAP_SPIRAM) && largest_int < 160 * 1024)
        printf("no PSRAM and only %u B largest internal block: model skipped, front end only\n", largest_int);
    else if (tv_model_init(&model, mdata, msize)) {
        printf("model init failed: %s (front end only)\n", model.error);
        tv_model_free(&model);
    } else {
        have_model = 1;
        load_voice_names();
        printf("model ready in %.1f ms; internal free %u (largest %u), PSRAM %u\n",
               (esp_timer_get_time() - t) / 1000.0,
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    }
    t = esp_timer_get_time();
    if (!pdata || tvp_init(pdata, psize)) printf("phonemizer not available: %s\n", pdata ? tvp_error() : "no partition");
    else printf("phonemizer ready in %.1f ms\n", (esp_timer_get_time() - t) / 1000.0);
    printf("board: %s\n", board_name());
    if (board_init(50) == 0) board_beep(880, 120);
    printf("free PSRAM %u (largest block %u), internal %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf("after board_init: internal %u (largest block %u)\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    have_test = tdata && !tv_file_open(&test, tdata, tsize);
    printf("\nType a phrase and press Enter. Commands: voice %s, vol N, beep, TEST\n", voice_names());
    static char line[8192];
    for (;;) {
        printf("READY\ntts> ");
        fflush(stdout);
        read_line(line, sizeof line);
        if (!strncmp(line, "SYN ", 4)) { if (have_model) run_syn(line); else printf("model unavailable\n"); }
        else if (!strcmp(line, "TEST")) { if (have_model) run_test(); else printf("model unavailable\n"); }
        else if (!strcmp(line, "beep")) board_beep(880, 300);
        else if (!strcmp(line, "mmbench")) { if (have_model) mmbench(); else printf("model unavailable\n"); }
        else if (!strcmp(line, "prof")) { profiling = !profiling; printf("profiling %s\n", profiling ? "on" : "off"); }
        else if (!strncmp(line, "voice ", 6)) {
            int v = voice_find(line + 6);                       // F2/M2/M3, whatever the checkpoint has
            if (v < 0) printf("unknown voice (have: %s)\n", voice_names());
            else { voice_id = v; printf("voice %s\n", voice_name(v)); }
        }
        else if (!strncmp(line, "vol ", 4)) {
            char *end = NULL;
            long v = strtol(line + 4, &end, 10);
            if (end != line + 4) while (*end == ' ' || *end == '\t') end++;
            if (end == line + 4 || *end) printf("usage: vol 0..100\n");
            else {
                if (v < 0) v = 0; else if (v > 100) v = 100;
                printf(board_set_volume((int)v) ? "volume: codec not available\n" : "volume %ld%%\n", v);
            }
        }
        else if (!strncmp(line, "PHON ", 5)) {     // debugging: phonemes only
            static int32_t ids[512], st[512];
            int64_t tp = esp_timer_get_time();
            int n = tvp_phonemize(line + 5, ids, st, 512);
            printf("PHON %d in %.1f ms:", n, (esp_timer_get_time() - tp) / 1000.0);
            for (int i = 0; i < n; i++) printf(" %d", (int)ids[i]);
            printf("\n");
        }
        else say(line);
        fflush(stdout);
    }
done:
    if (have_model) tv_model_free(&model);
    printf("tv: finished\n");
    vTaskDelete(NULL);
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(1500));    // let the USB console attach
    usb_serial_jtag_driver_config_t cfg = {.tx_buffer_size = 4096, .rx_buffer_size = 8192};
    usb_serial_jtag_driver_install(&cfg);
    usb_serial_jtag_vfs_use_driver();
    usb_serial_jtag_vfs_set_rx_line_endings(ESP_LINE_ENDINGS_LF);
    setvbuf(stdin, NULL, _IONBF, 0);
    printf("\n#### qora-esp32 firmware ####\n");
    xTaskCreatePinnedToCore(run, "tv_run", 49152, NULL, 5, NULL, 0);
}
