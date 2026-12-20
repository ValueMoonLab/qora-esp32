/* Long-input boundary test for the Chinese front end (WO4 B).

   ZH_MAX_CP is 1024 codepoints.  tvp_phonemize must accept exactly 1024 and reject
   anything longer with the length error (its message contains "too long"), not by
   overflowing its static codepoint buffer or reporting something else.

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
    failed += run_case(1024, 0);        /* must not be rejected as too long */
    failed += run_case(1025, 1);        /* one past the buffer */
    failed += run_case(2000, 1);        /* comfortably past it */

    free(blob);
    if (failed) {
        printf("longtest: %d case(s) FAIL\n", failed);
        return 1;
    }
    printf("longtest: 3 cases, all pass\n");
    return 0;
}
