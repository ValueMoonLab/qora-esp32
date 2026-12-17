// zhsay.c — pre-flash acceptance for long Mandarin on the no-PSRAM cardputer. Phonemizes with
// the table-only front end (phonemize_zh.c), splits with the firmware's sentences.c, synthesizes
// each chunk under the firmware's measured phase-aware budget (tv_budget.h, the same model as
// firmware/main/main.c frame_budget()/say_piece(), evaluated against the drained arena run),
// and concatenates int16 PCM into one WAV (writer style of engine/host/main.c). --selftest runs
// the splitter regression table.
//
//   zhsay tvoca.bin phonemizer_zh.bin in.txt out.wav [voice]
//   zhsay --selftest
//
// build (from engine/host):
//   gcc -O2 -std=c11 -include mingw_shim.h -I.. -I../../firmware/main -DTV_TILE=4
//       -o zhsay.exe zhsay.c ../tv.c ../tv_dsp.c ../tv_kernels_ref.c
//       ../../firmware/main/sentences.c ../../firmware/main/phonemize_zh.c clock_shim.c -lm
#include "tv.h"
#include "tv_kernels.h"
#include "phonemize.h"
#include "sentences.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef TV_TILE
#define TV_TILE 4                       // cardputer; pass -DTV_TILE=4 so tv.c matches too
#endif
#include "tv_budget.h"
// The cardputer's drained arena largest run, measured on the board (arena v2). say_piece calls
// i2s_player_drain() before budgeting, so the previous piece's in-flight stream chunks are back
// in the arena and every piece sees this same run. The ~22 KB resident tables use libc malloc
// inside tv.c and stay in the general heap, outside the arena.
#define ZH_BLK 180176

static int frame_budget(void) {
    return (int)tv_budget_frames(ZH_BLK);
}

typedef struct { float *x; int n, cap; } pcm_buf;

static void on_audio(void *user, const float *x, int n) {
    pcm_buf *b = user;
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2;
        b->x = realloc(b->x, (size_t)b->cap * sizeof(float));
        if (!b->x) { fprintf(stderr, "out of memory (audio)\n"); exit(1); }
    }
    memcpy(b->x + b->n, x, (size_t)n * sizeof(float));
    b->n += n;
}

static void write_wav(const char *path, const float *x, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    float peak = 0;
    for (int i = 0; i < n; i++) if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    float gain = peak > 0.99f ? 0.99f / peak : 1.0f;
    uint32_t data = n * 2, riff = 36 + data, rate = TV_SAMPLE_RATE, byte_rate = rate * 2, fmt = 16;
    uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmt, 4, 1, f);
    fwrite(&pcm, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&rate, 4, 1, f); fwrite(&byte_rate, 4, 1, f);
    fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f); fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    for (int i = 0; i < n; i++) {
        float v = x[i] * gain * 32767.0f;
        int16_t s = (int16_t)lrintf(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
        fwrite(&s, 2, 1, f);
    }
    fclose(f);
}

static char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *p = malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(p); return NULL; }
    p[n] = 0; fclose(f); *len = n; return p;
}

static tv_model model;
static pcm_buf pcm;
static int say_pieces, say_piece_cap, chunk_no, max_frames_seen;

// Mirror of firmware/main/main.c say_piece(): clauses first, then hard splits at codepoint
// boundaries, depth cap 6, total pieces cap 64, seed + 101*i per part.
static int say_piece(char *text, int voice, unsigned seed, int depth) {
    static int32_t ids[512], stress[512];
    if (++say_pieces > say_piece_cap) { printf("  too many pieces (cap %d): %s\n", say_piece_cap, text); return -1; }
    int n = tvp_phonemize(text, ids, stress, 512);
    if (n == -2 || n > 0) {
        int budget = frame_budget();
        if (budget <= 0) { printf("  out of memory (frame budget %d): %s\n", budget, text); return -1; }
        int tokens_fit = n <= 0 || tv_budget_token_fit(ZH_BLK, n);
        tv_options opt = {.speed = 1.0f, .seed = seed, .max_frames = budget, .on_audio = on_audio, .audio_user = &pcm};
        tv_result r = {0};
        int rc = (n > 0 && tokens_fit) ? tv_synthesize(&model, ids, stress, n, voice, &opt, &r) : TV_TOO_LONG;
        if (rc == 0) {
            chunk_no++;
            if (r.n_frames > max_frames_seen) max_frames_seen = r.n_frames;
            printf("chunk %2d (depth %d): %3d phonemes, %3d frames (budget %d), %.2f s  %s\n",
                   chunk_no, depth, n, r.n_frames, budget, (double)r.n_samples / TV_SAMPLE_RATE, text);
            tv_free(r.durations);
            return 0;
        }
        if (rc != TV_TOO_LONG) { printf("  synthesis failed (%d): %s\n", rc, text); return -1; }
        if (depth >= TV_SPLIT_DEPTH_CAP) { printf("  too long (depth cap): %s\n", text); return -1; }
        int len = (int)strlen(text);
        char *copy = malloc((size_t)len + 64);
        if (!copy) { printf("  out of memory splitting: %s\n", text); return -1; }
        memcpy(copy, text, (size_t)len + 1);
        int csize = len + 64, done = 0;
        if (depth == 0) {
            char *parts[32];
            int k = tv_split_clauses(copy, csize, parts, 32);
            if (k > 1) {
                printf("  clause split (%d parts): %s\n", k, text);
                for (int i = 0; i < k; i++) say_piece(parts[i], voice, seed + 101 * i, 1);
                done = 1;
            }
        }
        if (!done) {
            char *halves[2];
            if (tv_split_hard(copy, csize, halves) == 2) {
                printf("  hard split: [%s] + [%s]\n", halves[0], halves[1]);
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

// ---- splitter regression table (--selftest). The English expectations were recorded from the
// pre-CJK sentences.c (3 sentence split points -> 4 parts, 2 clause split points -> 3 parts).
typedef struct { const char *text; int n; const char *parts[8]; } split_case;

static int check_split(const char *what, const split_case *c, int mode) {
    char buf[2048];
    snprintf(buf, sizeof buf, "%s", c->text);
    char *parts[8];
    int n = mode == 0 ? tv_split_sentences(buf, sizeof buf, parts, 8)
          : mode == 1 ? tv_split_clauses(buf, sizeof buf, parts, 8)
          : tv_split_hard(buf, sizeof buf, parts);
    int ok = n == c->n;
    for (int i = 0; ok && i < n; i++) ok = !strcmp(parts[i], c->parts[i]);
    printf("%s %-24s %d parts %s\n", ok ? "ok  " : "FAIL", what, n, ok ? "as expected" : "DIFFERS");
    if (!ok) for (int i = 0; i < n; i++) printf("    [%s]\n", parts[i]);
    return ok;
}

static int check_finish(const char *in, const char *want) {
    char buf[2048];
    snprintf(buf, sizeof buf, "%s", in);
    tv_finish_text(buf);
    int ok = !strcmp(buf, want);
    printf("%s finish %-18s -> [%s]\n", ok ? "ok  " : "FAIL", in, buf);
    return ok;
}

static int selftest(void) {
    int ok = 1;
    static const split_case en_sent = {
        "The weather is nice. Mr. Smith lives there! Is he coming? Yes — but later, maybe.", 4,
        {"The weather is nice.", "Mr. Smith lives there!", "Is he coming?", "Yes — but later, maybe."}};
    static const split_case en_clause = {
        "The weather is nice. Mr. Smith lives there! Is he coming? Yes — but later, maybe.", 3,
        {"The weather is nice. Mr. Smith lives there! Is he coming? Yes —", "but later,", "maybe."}};
    static const split_case en_clause_last = {
        "Yes — but later, maybe.", 3, {"Yes —", "but later,", "maybe."}};
    static const split_case zh_sent = {
        "今天天气真不错，我们一起去公园散步吧。路上遇到了很多老朋友！你最近过得怎么样，有没有什么新鲜的事情分享一下？", 3,
        {"今天天气真不错，我们一起去公园散步吧。", "路上遇到了很多老朋友！", "你最近过得怎么样，有没有什么新鲜的事情分享一下？"}};
    static const split_case zh_clause = {
        "今天天气真不错，我们一起去公园散步吧。", 2,
        {"今天天气真不错，", "我们一起去公园散步吧。"}};
    static const split_case zh_closing = {
        "「你好。」后面还有话。再说一句。", 3, {"「你好。」", "后面还有话。", "再说一句。"}};
    static const split_case zh_mixed = {
        "天气不错。Hello there. 再见。", 2, {"天气不错。", "Hello there. 再见。"}};
    static const split_case zh_list = {"苹果、香蕉、橘子。", 3, {"苹果、", "香蕉、", "橘子。"}};
    static const split_case hard_mid = {
        "今天天气真不错我们一起去公园散步吧路上遇到了很多老朋友", 2,
        {"今天天气真不错我们一起去公", "园散步吧路上遇到了很多老朋友"}};
    static const split_case hard_clause = {
        "一二三四五六七八，九十甲乙丙丁戊己庚辛壬癸", 2,
        {"一二三四五六七八，", "九十甲乙丙丁戊己庚辛壬癸"}};
    ok &= check_split("en sentences", &en_sent, 0);
    ok &= check_split("en clauses", &en_clause, 1);
    ok &= check_split("en clauses (last)", &en_clause_last, 1);
    ok &= check_split("zh sentences", &zh_sent, 0);
    ok &= check_split("zh clauses", &zh_clause, 1);
    ok &= check_split("zh closing marks", &zh_closing, 0);
    ok &= check_split("zh+en mixed", &zh_mixed, 0);
    ok &= check_split("zh list clauses", &zh_list, 1);
    ok &= check_split("hard mid", &hard_mid, 2);
    ok &= check_split("hard clause pref", &hard_clause, 2);
    char one[8] = "好";
    char *halves[2];
    int single = tv_split_hard(one, sizeof one, halves) == 0;
    printf("%s hard single codepoint refuses\n", single ? "ok  " : "FAIL");
    ok &= single;
    ok &= check_finish("Hello there", "Hello there.");
    ok &= check_finish("今天天气真不错。", "今天天气真不错。");
    ok &= check_finish("路上遇到了很多老朋友！", "路上遇到了很多老朋友！");
    ok &= check_finish("你最近过得怎么样？", "你最近过得怎么样？");
    ok &= check_finish("等一下…", "等一下…");
    ok &= check_finish("今天天气真不错", "今天天气真不错.");
    ok &= check_finish("「你好。」", "「你好。」");
    printf("selftest: %s\n", ok ? "ALL OK" : "FAILURES");
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--selftest")) return selftest();
    if (argc < 5) {
        fprintf(stderr, "usage: %s tvoca.bin phonemizer_zh.bin in.txt out.wav [voice]\n       %s --selftest\n", argv[0], argv[0]);
        return 2;
    }
    long mlen, plen, tlen;
    char *mdata = slurp(argv[1], &mlen), *pblob = slurp(argv[2], &plen), *text = slurp(argv[3], &tlen);
    if (!mdata || !pblob || !text) return 2;
    for (long i = 0; i < tlen; i++)
        if (text[i] == '\n' || text[i] == '\r' || text[i] == '\t') text[i] = ' ';
    if (tvp_init(pblob, (size_t)plen)) { fprintf(stderr, "tvp_init: %s\n", tvp_error()); return 2; }
    if (tv_model_init(&model, mdata, (size_t)mlen)) { fprintf(stderr, "model: %s\n", model.error); return 1; }
    int voice = argc > 5 ? atoi(argv[5]) : 1;
    int budget = frame_budget();
    printf("zhsay: TV_TILE=%d tile=%d B, drained arena run %d B -> budget %d frames, token cap %d\n",
           TV_TILE, TV_TILE_BYTES, ZH_BLK, budget, (int)tv_budget_tokens(ZH_BLK));
    char *buf = malloc((size_t)tlen + 64);
    strcpy(buf, text);
    tv_finish_text(buf);
    say_piece_cap = tv_split_piece_cap((long)strlen(buf));
    char *parts[64];
    int k = tv_split_sentences(buf, (int)tlen + 64, parts, 64);
    printf("sentence plan: %d part(s)\n", k);
    for (int i = 0; i < k; i++) printf("  %d: %s\n", i + 1, parts[i]);
    int bad = 0;
    for (int i = 0; i < k; i++)
        if (say_piece(parts[i], voice, (unsigned)i, 0)) bad = 1;
    if (pcm.n) write_wav(argv[4], pcm.x, pcm.n);
    printf("%d chunks, %d samples, %.2f s audio, max chunk %d frames (budget %d), failures: %s\n",
           chunk_no, pcm.n, (double)pcm.n / TV_SAMPLE_RATE, max_frames_seen, budget, bad ? "YES" : "none");
    int nsamples = pcm.n;
    free(pcm.x); free(buf); free(mdata); free(pblob); free(text);
    return bad || !nsamples ? 1 : 0;
}
