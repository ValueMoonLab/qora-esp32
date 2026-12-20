// Console line input and sentence copying, split out of main.c so the host tests can drive them.
// Device code passes fgetc/putchar/vTaskDelay wrappers; the tests pass string-backed fakes.
#pragma once
#include <stddef.h>

// Copy a sentence into dst, keeping the two bytes of slack tv_finish_text/tv_split_sentences
// expect. Oversized input is cut on a UTF-8 codepoint boundary so no multibyte sequence is split.
// Returns 1 when the input had to be cut, 0 otherwise. Needs cap >= 1.
int tv_copy_sentence(char *dst, size_t cap, const char *src);

// Read one line with echo and backspace. getc_fn returns the next byte or EOF; putc_fn receives
// every echoed byte ('\n' on end of line, "\b \b" on backspace). idle_fn, when non-NULL, is called
// on EOF (the device sleeps 10 ms there). Printable bytes that do not fit are counted in *dropped
// (may be NULL) and, after the line, the buffer holds the first size - 1 bytes. Returns the length.
// A CR or LF with an empty line is skipped (second half of CRLF, or a blank line).
int tv_read_line(char *buf, int size, int (*getc_fn)(void), int (*putc_fn)(int),
                 void (*idle_fn)(void), int *dropped);
