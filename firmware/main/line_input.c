#include "line_input.h"
#include <stdio.h>
#include <string.h>

int tv_copy_sentence(char *dst, size_t cap, const char *src) {
    size_t len = strlen(src), max = cap - 3;
    if (len <= max) { memcpy(dst, src, len + 1); return 0; }
    size_t cut = max;
    while (cut > 0 && ((unsigned char)src[cut] & 0xC0) == 0x80) cut--;
    memcpy(dst, src, cut);
    dst[cut] = 0;
    return 1;
}

int tv_read_line(char *buf, int size, int (*getc_fn)(void), int (*putc_fn)(int),
                 void (*idle_fn)(void), int *dropped) {
    int n = 0;
    if (dropped) *dropped = 0;
    for (;;) {
        int c = getc_fn();
        if (c == EOF) { if (idle_fn) idle_fn(); continue; }
        if (c == '\r' || c == '\n') {
            if (n == 0) continue;           // second half of CRLF, or an empty line
            putc_fn('\n');
            buf[n] = 0;
            return n;
        }
        if (c == 0x7f || c == 0x08) {
            if (n) { n--; putc_fn('\b'); putc_fn(' '); putc_fn('\b'); }
            continue;
        }
        if (c >= 0x20 || c == '\t') {
            if (n < size - 1) { buf[n++] = (char)c; putc_fn(c); }
            else if (dropped) (*dropped)++;  // full: swallow the rest of the line, tell the caller
        }
    }
}
