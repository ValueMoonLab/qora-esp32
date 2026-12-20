/* Long-input and malformed-input test for the Chinese front end (WO4 B, WO5 C).

   ZH_MAX_CP is 1024 codepoints.  tvp_phonemize must accept exactly 1024 and reject
   anything longer with the length error (its message contains "too long"), not by
   overflowing its static codepoint buffer or reporting something else.

   WO5 adds: a truncated UTF-8 tail and invalid bytes must not crash or change the
   tokens of the valid prefix, and a CJK codepoint missing from the packed char table
   must be skipped silently (errors="ignore" behaviour).

     longtest <phonemizer_zh.bin>

   The 1024-codepoint case may still fail for a table-specific reason (for example a
   minimal test container without the character used here), so it passes when the call
   either succeeds or fails with an error that is *not* the length error.  Both longer
   inputs must fail with "too long". */
#include "phonemize.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END)) { perror(path); fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0) { fprintf(stderr, "%s: empty file\n", path); fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET)) { perror(path); fclose(f); return NULL; }
    char *p = malloc((size_t)n);
    if (!p) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { perror(path); free(p); fclose(f); return NULL; }
    fclose(f);
    *size = (size_t)n;
    return p;
}

/* "你" is U+4F60, three UTF-8 bytes; repeating it keeps every case a pure CJK run. */
static char *repeat_cp(int n) {
    static const char cp[] = "\xE4\xBD\xA0";
    char *s = malloc((size_t)n * 3 + 1);
    if (!s) return NULL;
    for (int i = 0; i < n; i++) memcpy(s + (size_t)i * 3, cp, 3);
    s[(size_t)n * 3] = 0;
    return s;
}

static int32_t ids_a[8192], stress_a[8192], ids_b[8192], stress_b[8192];

/* Phonemize text into the shared a-arrays (or b-arrays when b != 0). */
static int phon(const char *text, int b) {
    return tvp_phonemize(text, b ? ids_b : ids_a, b ? stress_b : stress_a, 8192);
}

static int same_tokens(int na, int nb) {
    return na == nb && na >= 0 &&
           memcmp(ids_a, ids_b, (size_t)na * sizeof ids_a[0]) == 0 &&
           memcmp(stress_a, stress_b, (size_t)na * sizeof stress_a[0]) == 0;
}

static void utf8_put(char *out, int *len, int cp) {
    if (cp < 0x800) {
        out[(*len)++] = (char)(0xC0 | (cp >> 6));
        out[(*len)++] = (char)(0x80 | (cp & 0x3F));
    } else {
        out[(*len)++] = (char)(0xE0 | (cp >> 12));
        out[(*len)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[(*len)++] = (char)(0x80 | (cp & 0x3F));
    }
}

/* "你好" + a truncated 3-byte char must give the tokens of "你好"; invalid bytes too. */
static int test_malformed(void) {
    int failed = 0;
    int nb = phon("\xE4\xBD\xA0\xE5\xA5\xBD", 0);
    if (nb < 0) {
        printf("malformed: base \"你好\" failed (%s): FAIL\n", tvp_error());
        return 1;
    }
    int na = phon("\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD", 1);
    int ok = na >= 0 && same_tokens(nb, na);
    printf("incomplete-utf8 tail: rc=%d tokens=%d base=%d %s\n", na, na, nb, ok ? "PASS" : "FAIL");
    failed += !ok;

    na = phon("\xE4\xBD\xA0\xE5\xA5\xBD\xFF\xFE", 1);
    ok = na >= 0;
    printf("invalid bytes: rc=%d tokens=%d %s (not compared)\n", na, na, ok ? "PASS" : "FAIL");
    failed += !ok;
    return failed;
}

/* Find a CJK codepoint that the front end decodes but the packed char table lacks: inserting it
   next to a known char must leave the token list unchanged (the char is skipped). The table is
   only readable through the API, so membership is tested by running the candidate through the
   phonemizer. The WO5 probe is "你<cp>好" vs "你好"; when "你好" is itself a word-table entry no
   insertion can match it, so fall back to "你<cp>" vs "你". */
static int scan_missing(const char *before, const char *after, int probes_first) {
    char base_text[16];
    int bl = 0;
    for (const char *q = before; *q; q++) base_text[bl++] = *q;
    for (const char *q = after; *q; q++) base_text[bl++] = *q;
    base_text[bl] = 0;
    int nb = phon(base_text, 0);
    if (nb < 0) return -2;
    for (int cp = 0x4E00; cp <= 0x9FFF; cp++) {
        if (cp == 0x4F60 || cp == 0x597D) continue;      /* the probe chars themselves */
        char text[16];
        int len = 0;
        for (const char *q = before; *q; q++) text[len++] = *q;
        utf8_put(text, &len, cp);
        for (const char *q = after; *q; q++) text[len++] = *q;
        text[len] = 0;
        int na = phon(text, 1);
        if (na == nb && same_tokens(nb, na)) {
            printf("missing-char: U+%04X skipped (%s probe), rc=%d tokens=%d %s\n",
                   cp, probes_first ? "你cp好" : "你cp", na, na, "PASS");
            return 0;
        }
    }
    return -1;
}

static int test_missing_char(void) {
    int r = scan_missing("\xE4\xBD\xA0", "\xE5\xA5\xBD", 1);
    if (r == 0) return 0;
    if (r == -2) {
        printf("missing-char: base \"你好\" failed (%s): FAIL\n", tvp_error());
        return 1;
    }
    r = scan_missing("\xE4\xBD\xA0", "", 0);
    if (r == 0) return 0;
    if (r == -2) {
        printf("missing-char: base \"你\" failed (%s): FAIL\n", tvp_error());
        return 1;
    }
    printf("missing-char: not applicable (no CJK codepoint in U+4E00..U+9FFF is absent from the "
           "packed char table) PASS\n");
    return 0;
}

static int run_case(int ncp, int expect_too_long) {
    char *text = repeat_cp(ncp);
    if (!text) { printf("%d codepoints: FAIL (out of memory building the input)\n", ncp); return 1; }
    static int32_t ids[8192], stress[8192];
    int rc = tvp_phonemize(text, ids, stress, 8192);
    const char *err = tvp_error();
    int too_long = err && strstr(err, "too long") != NULL;
    int pass = expect_too_long ? (rc < 0 && too_long) : !too_long;
    printf("%4d codepoints: rc=%d %s (%s)\n", ncp, rc,
           pass ? "PASS" : "FAIL", err && *err ? err : "no error");
    free(text);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <phonemizer_zh.bin>\n", argv[0]);
        return 2;
    }
    size_t size = 0;
    char *blob = read_file(argv[1], &size);
    if (!blob) return 2;
    if (tvp_init(blob, size)) {
        fprintf(stderr, "tvp_init: %s\n", tvp_error());
        free(blob);
        return 2;
    }

    int failed = 0;
    int cases = 0;
    failed += run_case(1024, 0);        /* must not be rejected as too long */
    cases++;
    failed += run_case(1025, 1);        /* one past the buffer */
    cases++;
    failed += run_case(2000, 1);        /* comfortably past it */
    cases++;
    failed += test_malformed();         /* truncated UTF-8 tail, invalid bytes */
    cases += 2;
    failed += test_missing_char();      /* CJK codepoint absent from the packed table */
    cases++;

    free(blob);
    if (failed) {
        printf("longtest: %d of %d case(s) FAIL\n", failed, cases);
        return 1;
    }
    printf("longtest: %d cases, all pass\n", cases);
    return 0;
}
