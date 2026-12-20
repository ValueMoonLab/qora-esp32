/* Host test for firmware/main/line_input.c (WO5): sentence-copy boundary rules and the
   read_line overflow/backspace/CRLF behaviour. No device headers are involved: read_line's
   I/O is passed in, so this binary links the production unit unchanged.

     inputtest

   Prints one PASS/FAIL line per case and a summary; exits 1 on any failure. */
#include "line_input.h"
#include <stdio.h>
#include <string.h>

static int fails;

static void check(const char *name, int ok, const char *detail) {
    printf("%-42s %s%s%s\n", name, ok ? "PASS" : "FAIL", detail && *detail ? "  " : "", detail ? detail : "");
    if (!ok) fails++;
}

/* ------------------------------------------------------------------ tv_copy_sentence */

static void copy_case(const char *name, const char *src, size_t cap, int want_rc,
                      const char *want, size_t want_len) {
    char buf[64];
    memset(buf, 0x5A, sizeof buf);                  /* canary */
    int rc = tv_copy_sentence(buf, cap, src);
    int ok = rc == want_rc && strlen(buf) == want_len &&
             memcmp(buf, want, want_len) == 0 && buf[want_len] == 0 && buf[cap] == 0x5A;
    char detail[64];
    snprintf(detail, sizeof detail, "rc=%d len=%u", rc, (unsigned)strlen(buf));
    check(name, ok, detail);
}

static void test_copy(void) {
    char buf[16];
    char want[16];

    copy_case("copy: short string unchanged", "hello", sizeof buf, 0, "hello", 5);
    copy_case("copy: empty string", "", sizeof buf, 0, "", 0);

    memset(want, 'x', 13); want[13] = 0;            /* cap-3 = 13 bytes */
    copy_case("copy: exactly cap-3 bytes", want, sizeof buf, 0, want, 13);

    memset(want, 'x', 14); want[14] = 0;            /* cap-2 = 14 bytes */
    copy_case("copy: cap-2 bytes cut to cap-3", want, sizeof buf, 1, want, 13);

    /* 11 'a' then a 3-byte U+4F60 starting at index 11, then two extra bytes: the cut at 13
       lands inside the character, so it must back up to 11 and NUL-terminate there. */
    char expect[16];
    memset(expect, 'a', 11);
    expect[11] = 0;
    char src[32];
    memset(src, 'a', 11);
    memcpy(src + 11, "\xE4\xBD\xA0xy", 5 + 1);
    char cbuf[32];
    memset(cbuf, 0x5A, sizeof cbuf);
    int rc = tv_copy_sentence(cbuf, 16, src);
    int ok = rc == 1 && strlen(cbuf) == 11 && memcmp(cbuf, expect, 12) == 0 && cbuf[16] == 0x5A;
    char detail[48];
    snprintf(detail, sizeof detail, "rc=%d len=%u", rc, (unsigned)strlen(cbuf));
    check("copy: cut backs up to codepoint", ok, detail);

    /* cap = 8: max 5 bytes. 4 'a' + a 3-byte char would need 7; cut must fall to 4. */
    char tiny[16];
    memset(tiny, 0x5A, sizeof tiny);
    rc = tv_copy_sentence(tiny, 8, "aaaa\xE4\xBD\xA0z");
    ok = rc == 1 && strcmp(tiny, "aaaa") == 0 && tiny[8] == 0x5A;
    check("copy: small cap safe", ok, tiny);
}

/* ------------------------------------------------------------------ tv_read_line */

static const char *fake_in;
static size_t fake_pos;
static char fake_echo[8192];
static size_t echo_len;

static int fake_getc(void) {
    if (!fake_in[fake_pos]) return EOF;
    return (unsigned char)fake_in[fake_pos++];
}

static int fake_putc(int c) {
    if (echo_len + 1 < sizeof fake_echo) fake_echo[echo_len++] = (char)c;
    return c;
}

/* input is a C string; returns n and fills buf/dropped. Canary past buf[cap-1]. */
static int feed(const char *input, char *buf, int cap, int *dropped) {
    fake_in = input;
    fake_pos = 0;
    fake_echo[0] = 0;
    echo_len = 0;
    int n = tv_read_line(buf, cap, fake_getc, fake_putc, NULL, dropped);
    fake_echo[echo_len] = 0;
    return n;
}

static void test_read_line(void) {
    char buf[2049];                          /* cap 2048 plus one canary byte */
    int dropped;

    /* normal line, 6 three-byte chars -> n = 6; echo is the input including the '\n' */
    memset(buf, 0x5A, sizeof buf);
    int n = feed("\xE4\xBD\xA0\xE5\xA5\xBD\n", buf, 2048, &dropped);
    int ok = n == 6 && strcmp(buf, "\xE4\xBD\xA0\xE5\xA5\xBD") == 0 && dropped == 0 &&
             strcmp(fake_echo, "\xE4\xBD\xA0\xE5\xA5\xBD\n") == 0;
    check("read_line: normal line, echo, no drop", ok, "");

    /* "ab", DEL, space, "c" -> "a c" (the DEL removes 'b'; the space is printable) */
    n = feed("ab\x7f c\n", buf, 2048, &dropped);
    ok = n == 3 && strcmp(buf, "a c") == 0 && dropped == 0 &&
         strstr(fake_echo, "\b \b") != NULL;
    check("read_line: backspace edit", ok, buf);

    /* CRLF then a real line: the empty line from CR+LF is skipped, "ok" is returned */
    n = feed("\r\nok\n", buf, 2048, &dropped);
    ok = n == 2 && strcmp(buf, "ok") == 0 && dropped == 0;
    check("read_line: empty/CRLF line skipped", ok, buf);

    /* overflow: 3000 'a' in 2048 bytes -> keep 2047, discard 953, no write past buf */
    static char big[3001 + 1];
    memset(big, 'a', 3000);
    big[3000] = '\n'; big[3001] = 0;
    memset(buf, 0x5A, sizeof buf);
    n = feed(big, buf, 2048, &dropped);
    int all_a = n == 2047 && dropped == 953 && buf[2047] == 0 && buf[2048] == 0x5A;
    for (int i = 0; i < 2047; i++) if (buf[i] != 'a') all_a = 0;
    char detail[64];
    snprintf(detail, sizeof detail, "n=%d dropped=%d", n, dropped);
    check("read_line: overflow counted, buffer whole", all_a, detail);
}

int main(void) {
    test_copy();
    test_read_line();
    if (fails) {
        printf("inputtest: %d case(s) FAIL\n", fails);
        return 1;
    }
    printf("inputtest: all cases pass\n");
    return 0;
}
