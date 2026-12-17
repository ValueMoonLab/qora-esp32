/* Host harness for the table-only Chinese front end: runs firmware/main/phonemize_zh.c over a
   UTF-8 file of sentences (one per line) and prints "<n> id,id,... tone,tone,..." per line, so
   tools/zh_accept.py can diff it against the PC front end.

   gcc -O2 -std=c11 -I../engine -I../firmware/main -o zhtest.exe zhtest.c ../tv.c \
       ../../firmware/main/phonemize_zh.c -lm
*/
#include "phonemize.h"
#include "tv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(p); return NULL; }
    p[n] = 0;
    fclose(f);
    *len = n;
    return p;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s phonemizer_zh.bin sentences.txt [max_tokens]\n", argv[0]); return 2; }
    long len = 0;
    char *blob = slurp(argv[1], &len);
    if (!blob) return 2;
    if (tvp_init(blob, (size_t)len)) { fprintf(stderr, "tvp_init: %s\n", tvp_error()); return 2; }
    long tlen = 0;
    char *text = slurp(argv[2], &tlen);
    if (!text) return 2;
    int max = argc > 3 ? atoi(argv[3]) : 512;
    if (max > 4096) max = 4096;
    static int32_t ids[4096], stress[4096];

    char *line = text;
    int no = 0;
    for (char *p = text; ; p++) {
        if (*p != '\n' && *p != 0) continue;
        int last = (*p == 0);
        *p = 0;
        no++;
        if (line[0]) {
            int n = tvp_phonemize(line, ids, stress, max);
            if (n < 0) {
                printf("%d ERR %s\n", no, tvp_error());
            } else {
                printf("%d %d ", no, n);
                for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", (int)ids[i]);
                printf(" ");
                for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", (int)stress[i]);
                printf("\n");
            }
        }
        if (last) break;
        line = p + 1;
    }
    free(blob);
    free(text);
    return 0;
}
