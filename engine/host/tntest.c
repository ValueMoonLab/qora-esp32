// tv_tn_normalize vector test: reads a TSV of "input<TAB>expected" lines and compares the
// C port with the reference normalisation baked into the file.
//
// usage: tntest <vectors.tsv> [batch]
//   without batch : every line must have a TAB; prints PASS/FAIL and a final summary
//   with batch    : reads the first field of every line, prints the normalised text
//                   (one line per input) so a script can diff C against the Python sim.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zh_tn.h"

#define LINE_MAX_BYTES 32768

static int run_one(const char *in, char *out, size_t cap) {
    if (tv_tn_normalize(in, out, cap) != 0) return -1;
    return 0;
}

static char *read_line(FILE *f, char *buf, int cap) {
    if (!fgets(buf, cap, f)) return NULL;
    size_t n = strlen(buf);
    while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vectors.tsv> [batch]\n", argv[0]);
        return 2;
    }
    int batch = argc > 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "tntest: cannot open %s\n", argv[1]);
        return 2;
    }

    static char line[LINE_MAX_BYTES];
    static char out[LINE_MAX_BYTES * 8];
    int cases = 0, fails = 0;

    while (read_line(f, line, (int)sizeof line)) {
        if (!line[0]) continue;
        if (batch) {
            if (tv_tn_normalize(line, out, sizeof out) != 0) {
                fprintf(stderr, "tntest: normalisation failed for: %s\n", line);
                fclose(f);
                return 2;
            }
            printf("%s\n", out);
            cases++;
            continue;
        }
        char *tab = strrchr(line, '\t');   // last TAB: the input itself may contain one
        if (!tab) {
            fprintf(stderr, "tntest: line %d has no TAB: %s\n", cases + 1, line);
            fails++;
            cases++;
            continue;
        }
        *tab = 0;
        const char *want = tab + 1;
        cases++;
        if (run_one(line, out, sizeof out) != 0) {
            printf("FAIL in=%s got=<overflow> want=%s\n", line, want);
            fails++;
            continue;
        }
        if (strcmp(out, want) != 0) {
            printf("FAIL in=%s got=%s want=%s\n", line, out, want);
            fails++;
            continue;
        }
        printf("PASS %s\n", line);
    }
    fclose(f);

    if (batch) return 0;
    if (fails) {
        printf("tntest: %d cases, %d failed\n", cases, fails);
        return 1;
    }
    printf("tntest: %d cases, all pass\n", cases);
    return 0;
}
