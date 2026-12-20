// Mandarin text normalisation for TTS, transcribed from qora-voca-zh's tiny_voca/zh_tn.py.
//
// The Python module is the specification: every stage below runs in the same order and the
// helpers reproduce its integer and string rules.  Unicode data is not compiled in as a general
// normaliser; zh_tn_tables.inc (generated) carries the single-codepoint NFKC map, the kana NFC
// compositions and the kana/unit/magnitude/keyword tables.  NFC is therefore limited to the kana
// pairs that matter here, and NFKC is a per-codepoint map (the device text is already NFC).
//
// No allocation: two fixed codepoint buffers are reused for the ping-pong stages.  The caller's
// buffer receives the final UTF-8, and a result that does not fit returns -1 with an empty out.

#include "zh_tn.h"

#include <stdint.h>
#include <string.h>

#include "zh_tn_tables.inc"

#define TN_MAX_CP 2048
#define TN_MAX_CARDINAL 999999999999ULL

static uint32_t tn_a[TN_MAX_CP];
static uint32_t tn_b[TN_MAX_CP];

/* ------------------------------------------------------------------ text helpers */

static int is_ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }
static int is_alpha_cp(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_alnum_cp(uint32_t c) { return is_ascii_digit(c) || is_alpha_cp(c); }

// Unicode decimal digits (general category Nd): Python's \d matches every Nd codepoint, so the
// rule engine must too.  Every Nd block is a run of ten codepoints whose value is cp - start.
static const uint32_t TN_ND_RUNS[] = {
    0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80,
    0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0,
    0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136,
    0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730,
    0x118E0, 0x11950, 0x11BF0, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16130, 0x16A60,
    0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6,
    0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0
};

// Digit value 0..9 for an Nd codepoint, or -1.
static int cp_digit(uint32_t c) {
    if (c >= 0x30 && c <= 0x39) return (int)(c - 0x30);
    for (unsigned i = 0; i < sizeof TN_ND_RUNS / sizeof TN_ND_RUNS[0]; i++)
        if (c >= TN_ND_RUNS[i] && c < TN_ND_RUNS[i] + 10) return (int)(c - TN_ND_RUNS[i]);
    return -1;
}

static int is_digit_cp(uint32_t c) { return cp_digit(c) >= 0; }
static int is_cjk_cp(uint32_t c) { return c >= 0x4E00 && c <= 0x9FFF; }

static int is_space_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
           c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int utf8_cp_len(uint32_t c) {
    if (c < 0x80) return 1;
    if (c < 0x800) return 2;
    if (c < 0x10000) return 3;
    return 4;
}

static int utf8_encode(uint32_t c, char *d) {
    if (c < 0x80) { d[0] = (char)c; return 1; }
    if (c < 0x800) {
        d[0] = (char)(0xC0 | (c >> 6));
        d[1] = (char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        d[0] = (char)(0xE0 | (c >> 12));
        d[1] = (char)(0x80 | ((c >> 6) & 0x3F));
        d[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    d[0] = (char)(0xF0 | (c >> 18));
    d[1] = (char)(0x80 | ((c >> 12) & 0x3F));
    d[2] = (char)(0x80 | ((c >> 6) & 0x3F));
    d[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

// Decode UTF-8 into codepoints. Invalid bytes become U+FFFD (the device path never feeds
// invalid UTF-8; this only keeps the scanner well defined). Returns -1 if it does not fit.
static int utf8_decode_cps(const char *s, size_t n, uint32_t *d, int cap) {
    int m = 0;
    size_t i = 0;
    while (i < n) {
        uint32_t c;
        unsigned char b = (unsigned char)s[i];
        int len;
        if (b < 0x80) { c = b; len = 1; }
        else if ((b & 0xE0) == 0xC0 && i + 1 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
            c = ((uint32_t)(b & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            len = 2;
            if (c < 0x80) c = 0xFFFD;
        } else if ((b & 0xF0) == 0xE0 && i + 2 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80 &&
                   ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
            c = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                ((unsigned char)s[i + 2] & 0x3F);
            len = 3;
            if (c < 0x800 || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
        } else if ((b & 0xF8) == 0xF0 && i + 3 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80 &&
                   ((unsigned char)s[i + 2] & 0xC0) == 0x80 && ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
            c = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            len = 4;
            if (c < 0x10000 || c > 0x10FFFF) c = 0xFFFD;
        } else {
            c = 0xFFFD;
            len = 1;
        }
        if (m >= cap) return -1;
        d[m++] = c;
        i += (size_t)len;
    }
    return m;
}

typedef struct {
    uint32_t *d;
    int n, cap, ovf;
} obuf;

static void ob_put(obuf *o, uint32_t c) {
    if (o->n >= o->cap) { o->ovf = 1; return; }
    o->d[o->n++] = c;
}

static void ob_str(obuf *o, const char *s) {
    size_t n = strlen(s);
    size_t i = 0;
    while (i < n) {
        unsigned char b = (unsigned char)s[i];
        uint32_t c;
        int len;
        if (b < 0x80) { c = b; len = 1; }
        else if ((b & 0xE0) == 0xC0) {
            c = ((uint32_t)(b & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            len = 2;
        } else if ((b & 0xF0) == 0xE0) {
            c = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                ((unsigned char)s[i + 2] & 0x3F);
            len = 3;
        } else {
            c = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
            len = 4;
        }
        ob_put(o, c);
        i += (size_t)len;
    }
}

static void ob_span(obuf *o, const uint32_t *s, int a, int b) {
    for (int i = a; i < b; i++) ob_put(o, s[i]);
}

// Decimal digits of a codepoint span, read one by one (commas are ignored).
static void ob_digits_zh(obuf *o, const uint32_t *s, int a, int b) {
    for (int i = a; i < b; i++) {
        uint32_t c = s[i];
        if (cp_digit(c) >= 0) ob_put(o, TN_DIGIT[cp_digit(c)]);
    }
}

// A decimal digit string (ASCII) read one by one.
static void ob_digits_ascii(obuf *o, const char *d, int n) {
    for (int i = 0; i < n; i++) ob_put(o, TN_DIGIT[d[i] - '0']);
}

/* ------------------------------------------------------------------ integers */

static const char *const TN_GROUP_UNITS[3] = {"", "万", "亿"};

static void ob_group_zh(obuf *o, uint32_t group, int number_start) {
    static const uint32_t value[4] = {1000, 100, 10, 1};
    static const char *const unit[4] = {"千", "百", "十", ""};
    int any = 0, pending_zero = 0;
    for (int k = 0; k < 4; k++) {
        uint32_t digit = (group / value[k]) % 10;
        if (digit == 0) {
            if (any) pending_zero = 1;
            continue;
        }
        if (pending_zero) {
            ob_put(o, TN_DIGIT[0]);
            pending_zero = 0;
        }
        if (number_start && !any && k == 2 && digit == 1) {
            ob_str(o, "十");
        } else {
            ob_put(o, TN_DIGIT[digit]);
            ob_str(o, unit[k]);
        }
        any = 1;
    }
}

// _int_zh on a value that is known to be <= 999,999,999,999 when possible.
static void ob_int_value(obuf *o, uint64_t value) {
    if (value == 0) { ob_put(o, TN_DIGIT[0]); return; }
    if (value > TN_MAX_CARDINAL) {
        char tmp[24];
        int n = 0;
        while (value) { tmp[n++] = (char)('0' + (value % 10)); value /= 10; }
        for (int i = n - 1; i >= 0; i--) ob_put(o, TN_DIGIT[tmp[i] - '0']);
        return;
    }
    uint32_t groups[3];
    int ng = 0;
    uint64_t v = value;
    while (v) { groups[ng++] = (uint32_t)(v % 10000); v /= 10000; }
    int any = 0, pending_zero = 0;
    for (int i = ng - 1; i >= 0; i--) {
        uint32_t g = groups[i];
        if (g == 0) {
            if (any) pending_zero = 1;
            continue;
        }
        if (any && (pending_zero || g < 1000)) ob_put(o, TN_DIGIT[0]);
        ob_group_zh(o, g, !any);
        ob_str(o, TN_GROUP_UNITS[i]);
        pending_zero = 0;
        any = 1;
    }
}

// _int_zh over an ASCII digit span (commas ignored), including its 30-digit / MAX_CARDINAL
// fallbacks. The span may contain leading zeros.
static void ob_int_span(obuf *o, const uint32_t *s, int a, int b) {
    int count = 0, first = -1, sig = 0, nonzero = 0;
    for (int i = a; i < b; i++) {
        uint32_t c = s[i];
        if (!is_digit_cp(c)) continue;
        count++;
        if (first < 0) first = i;
        if (!nonzero) {
            if (cp_digit(c) != 0) { nonzero = 1; sig = 1; }
        } else {
            sig++;
        }
    }
    if (count == 0) return;
    if (count > 30) { ob_digits_zh(o, s, a, b); return; }
    if (!nonzero) { ob_put(o, TN_DIGIT[0]); return; }
    if (sig > 12) { ob_digits_zh(o, s, a, b); return; }
    uint64_t value = 0;
    for (int i = a; i < b; i++) {
        uint32_t c = s[i];
        if (cp_digit(c) >= 0) value = value * 10 + (uint64_t)cp_digit(c);
    }
    if (value > TN_MAX_CARDINAL) { ob_digits_zh(o, s, a, b); return; }
    ob_int_value(o, value);
    (void)first;
}

// Signed, comma-grouped integer or decimal -> Mandarin cardinal text.
static void ob_cardinal_decimal(obuf *o, const uint32_t *s, int a, int b) {
    int sign = 0;
    if (a < b && (s[a] == '-' || s[a] == '+')) { sign = s[a] == '-' ? -1 : 1; a++; }
    int dot = -1;
    for (int i = a; i < b; i++) if (s[i] == '.') { dot = i; break; }
    if (dot >= 0) {
        if (sign < 0) ob_str(o, "负");
        else if (sign > 0) ob_str(o, "正");
        ob_int_span(o, s, a, dot);
        ob_str(o, "点");
        ob_digits_zh(o, s, dot + 1, b);
    } else {
        if (sign < 0) ob_str(o, "负");
        else if (sign > 0) ob_str(o, "正");
        ob_int_span(o, s, a, b);
    }
}

// Parse a small unsigned number (<= 9 digits) from a digit span.
static uint64_t span_u64(const uint32_t *s, int a, int b) {
    uint64_t v = 0;
    for (int i = a; i < b; i++) if (cp_digit(s[i]) >= 0) v = v * 10 + (uint64_t)cp_digit(s[i]);
    return v;
}

/* ------------------------------------------------------------------ table lookups */

static int nfkc_find(uint32_t cp) {
    int lo = 0, hi = TN_NFKC_N - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (TN_NFKC[mid].cp == cp) return mid;
        if (TN_NFKC[mid].cp < cp) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int nfc_pair_find(uint32_t a, uint32_t b) {
    for (int i = 0; i < TN_NFC_N; i++)
        if (TN_NFC[i].base == a && TN_NFC[i].out == b) return (int)TN_NFC[i].mark;
    return -1;
}

static const char *kana_find(uint32_t cp) {
    for (int i = 0; i < TN_KANA_N; i++) if (TN_KANA[i].cp == cp) return TN_KANA[i].rep;
    return NULL;
}

static int lit_match(const uint32_t *s, int n, int p, const char *u) {
    int q = p;
    size_t i = 0, len = strlen(u);
    while (i < len) {
        unsigned char b = (unsigned char)u[i];
        uint32_t c;
        int l;
        if (b < 0x80) { c = b; l = 1; }
        else if ((b & 0xE0) == 0xC0) {
            c = ((uint32_t)(b & 0x1F) << 6) | ((unsigned char)u[i + 1] & 0x3F); l = 2;
        } else if ((b & 0xF0) == 0xE0) {
            c = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)((unsigned char)u[i + 1] & 0x3F) << 6) |
                ((unsigned char)u[i + 2] & 0x3F); l = 3;
        } else {
            c = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)((unsigned char)u[i + 1] & 0x3F) << 12) |
                ((uint32_t)((unsigned char)u[i + 2] & 0x3F) << 6) | ((unsigned char)u[i + 3] & 0x3F);
            l = 4;
        }
        if (q >= n || s[q] != c) return 0;
        q++;
        i += (size_t)l;
    }
    return q - p;
}

static int lit_search(const uint32_t *s, int a, int b, const char *kw) {
    for (int p = a; p < b; p++) if (lit_match(s, b, p, kw)) return 1;
    return 0;
}

/* ------------------------------------------------------------------ _PATTERN matchers */

enum {
    R_NONE = 0, R_DATE, R_TIME, R_SCORE, R_IPV4, R_MONEY_SYM, R_MONEY_SUF, R_MATH,
    R_COMPARE, R_POWER, R_PERCENT, R_UNIT, R_MOBILE, R_CODE, R_MAG, R_ROMAN,
    R_LEADZERO, R_FRACTION, R_HASH_AFTER, R_HASH_BEFORE, R_PLUSMINUS, R_DEGREE,
    R_PP, R_AMP, R_RANGE, R_NUMBER
};

typedef struct {
    int start;
    int end;
    int sp[4][2];       // capture spans, meaning documented per rule
    int nsp;
    uint32_t c0, c1;    // operator codepoints
    int idx;            // unit/magnitude table index
} hit;

static int at_digits(const uint32_t *s, int n, int p, int len) {
    if (p < 0 || p + len > n) return 0;
    for (int i = 0; i < len; i++) if (!is_digit_cp(s[p + i])) return 0;
    return 1;
}

static int digit_run(const uint32_t *s, int n, int p) {
    int q = p;
    while (q < n && is_digit_cp(s[q])) q++;
    return q - p;
}

// (?:\d{1,3}(?:,\d{3})+|\d+): the comma form wins whenever it matches.
static int whole_parse(const uint32_t *s, int n, int p, int *end) {
    int d = digit_run(s, n, p);
    if (d > 3) d = 3;
    for (int k = d; k >= 1; k--) {
        int q = p + k, groups = 0;
        while (q + 3 < n && s[q] == ',' && is_digit_cp(s[q + 1]) && is_digit_cp(s[q + 2]) &&
               is_digit_cp(s[q + 3])) {
            q += 4;
            groups++;
        }
        if (groups) { *end = q; return 1; }
    }
    int q = p + digit_run(s, n, p);
    if (q == p) return 0;
    *end = q;
    return 1;
}

// _NUMBER: optional sign (without a digit or % in front), integer, optional decimal part.
static int num_parse(const uint32_t *s, int n, int p, int *end) {
    int q = p;
    if (q < n && (s[q] == '+' || s[q] == '-')) {
        if (q > 0 && (is_digit_cp(s[q - 1]) || s[q - 1] == '%')) {
            /* lookbehind failed: the sign is not part of the number */
        } else {
            q++;
        }
    }
    int e;
    if (!whole_parse(s, n, q, &e)) return 0;
    q = e;
    if (q + 1 < n && s[q] == '.' && is_digit_cp(s[q + 1])) {
        q++;
        while (q < n && is_digit_cp(s[q])) q++;
    }
    *end = q;
    return 1;
}

static int m_date(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    if (!at_digits(s, n, p, 4)) return 0;
    int q = p + 4;
    if (q >= n || (s[q] != '-' && s[q] != '/' && s[q] != '.')) return 0;
    int sep1 = q++;
    for (int l1 = 2; l1 >= 1; l1--) {
        if (!at_digits(s, n, q, l1)) continue;
        int q2 = q + l1;
        if (q2 >= n || (s[q2] != '-' && s[q2] != '/' && s[q2] != '.')) continue;
        int sep2 = q2++;
        for (int l2 = 2; l2 >= 1; l2--) {
            if (!at_digits(s, n, q2, l2)) continue;
            int q3 = q2 + l2;
            if (q3 < n && is_digit_cp(s[q3])) continue;
            h->end = q3;
            h->nsp = 3;
            h->sp[0][0] = p; h->sp[0][1] = p + 4;
            h->sp[1][0] = q; h->sp[1][1] = q + l1;
            h->sp[2][0] = q2; h->sp[2][1] = q2 + l2;
            (void)sep1; (void)sep2;
            return R_DATE;
        }
    }
    return 0;
}

static int m_time(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    for (int l1 = 2; l1 >= 1; l1--) {
        if (!at_digits(s, n, p, l1)) continue;
        int q = p + l1;
        if (q >= n || (s[q] != ':' && s[q] != 0xFF1A)) continue;
        q++;
        if (!at_digits(s, n, q, 2)) continue;
        int q2 = q + 2;
        if (q2 + 2 < n && (s[q2] == ':' || s[q2] == 0xFF1A) && at_digits(s, n, q2 + 1, 2)) {
            int q3 = q2 + 3;
            if (q3 >= n || !is_digit_cp(s[q3])) {
                h->end = q3;
                h->nsp = 3;
                h->sp[0][0] = p; h->sp[0][1] = p + l1;
                h->sp[1][0] = q; h->sp[1][1] = q + 2;
                h->sp[2][0] = q2 + 1; h->sp[2][1] = q2 + 3;
                return R_TIME;
            }
        }
        if (q2 >= n || !is_digit_cp(s[q2])) {
            h->end = q2;
            h->nsp = 2;
            h->sp[0][0] = p; h->sp[0][1] = p + l1;
            h->sp[1][0] = q; h->sp[1][1] = q + 2;
            h->sp[2][0] = h->sp[2][1] = -1;
            return R_TIME;
        }
    }
    return 0;
}

static int m_score(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    for (int l1 = 3; l1 >= 1; l1--) {
        if (!at_digits(s, n, p, l1)) continue;
        int q = p + l1;
        if (q >= n || s[q] != ':') continue;
        q++;
        for (int l2 = 3; l2 >= 1; l2--) {
            if (!at_digits(s, n, q, l2)) continue;
            int q2 = q + l2;
            if (q2 < n && is_digit_cp(s[q2])) continue;
            h->end = q2;
            h->nsp = 2;
            h->sp[0][0] = p; h->sp[0][1] = p + l1;
            h->sp[1][0] = q; h->sp[1][1] = q + l2;
            return R_SCORE;
        }
    }
    return 0;
}

static int m_ipv4(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int q = p;
    int sp[4][2];
    for (int g = 0; g < 4; g++) {
        int found = 0;
        for (int l = 3; l >= 1; l--) {
            if (!at_digits(s, n, q, l)) continue;
            int q2 = q + l;
            if (g < 3) {
                if (q2 < n && s[q2] == '.') { found = 1; sp[g][0] = q; sp[g][1] = q2; q = q2 + 1; break; }
            } else if (q2 >= n || (!is_digit_cp(s[q2]) && s[q2] != '.')) {
                found = 1; sp[g][0] = q; sp[g][1] = q2; q = q2; break;
            }
        }
        if (!found) return 0;
    }
    h->end = q;
    h->nsp = 4;
    for (int g = 0; g < 4; g++) { h->sp[g][0] = sp[g][0]; h->sp[g][1] = sp[g][1]; }
    return R_IPV4;
}

static int currency_cp(uint32_t c) { return c == 0xA5 || c == '$' || c == 0x20AC || c == 0xA3; }

static int m_money_sym(const uint32_t *s, int n, int p, hit *h) {
    if (p >= n || !currency_cp(s[p])) return 0;
    int q, e;
    if (!whole_parse(s, n, p + 1, &e)) return 0;
    q = e;
    int frac_a = -1, frac_b = -1;
    for (int l = 2; l >= 1; l--) {
        if (q + 1 + l <= n && s[q] == '.' && at_digits(s, n, q + 1, l)) {
            int q2 = q + 1 + l;
            if (q2 >= n || (!is_digit_cp(s[q2]) && s[q2] != '.')) { frac_a = q + 1; frac_b = q2; q = q2; break; }
        }
    }
    if (frac_a < 0) {
        if (q < n && (is_digit_cp(s[q]) || s[q] == '.')) return 0;
    }
    h->end = q;
    h->nsp = 3;
    h->sp[0][0] = p; h->sp[0][1] = p + 1;
    h->sp[1][0] = p + 1; h->sp[1][1] = frac_a >= 0 ? (frac_a - 1) : q;
    h->sp[2][0] = frac_a; h->sp[2][1] = frac_b;
    return R_MONEY_SYM;
}

static int m_money_suf(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int q, e;
    if (!whole_parse(s, n, p, &e)) return 0;
    q = e;
    if (q >= n || s[q] != '.') return 0;
    q++;
    for (int l = 2; l >= 1; l--) {
        if (!at_digits(s, n, q, l)) continue;
        int q2 = q + l;
        while (q2 < n && is_space_cp(s[q2])) q2++;
        if (q2 >= n || (s[q2] != 0x5143 && s[q2] != 0x5757)) continue;   // 元 / 块
        int q3 = q2 + 1;
        if (q3 < n && is_digit_cp(s[q3])) continue;
        h->end = q3;
        h->nsp = 3;
        h->sp[0][0] = p; h->sp[0][1] = e;
        h->sp[1][0] = q; h->sp[1][1] = q + l;
        h->sp[2][0] = q2; h->sp[2][1] = q3;
        return R_MONEY_SUF;
    }
    return 0;
}

static int is_math_op(uint32_t c) { return c == '+' || c == '*' || c == 0xD7 || c == 0xF7; }

static int m_math(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    int left_a = p, left_b = e;
    int q = e;
    while (q < n && is_space_cp(s[q])) q++;
    int op = 0, right_a, right_b;
    if (q < n && is_math_op(s[q])) {
        op = (int)s[q];
        q++;
        while (q < n && is_space_cp(s[q])) q++;
        if (!num_parse(s, n, q, &right_b)) return 0;
        right_a = q;
    } else if (q < n && s[q] == '-') {
        op = '-';
        q++;
        while (q < n && is_space_cp(s[q])) q++;
        if (!num_parse(s, n, q, &right_b)) return 0;
        right_a = q;
        int r = right_b;
        while (r < n && is_space_cp(s[r])) r++;
        if (r >= n || (s[r] != '=' && s[r] != 0x2248)) return 0;
    } else {
        return 0;
    }
    int end = right_b;
    int rel = 0, result_a = -1, result_b = -1;
    int r = right_b;
    while (r < n && is_space_cp(s[r])) r++;
    if (r < n && (s[r] == '=' || s[r] == 0x2248)) {
        int r2 = r + 1;
        while (r2 < n && is_space_cp(s[r2])) r2++;
        if (num_parse(s, n, r2, &result_b)) {
            rel = (int)s[r];
            result_a = r2;
            end = result_b;
        }
    }
    if (end < n && is_digit_cp(s[end])) return 0;
    h->end = end;
    h->nsp = rel ? 3 : 2;
    h->sp[0][0] = left_a; h->sp[0][1] = left_b;
    h->sp[1][0] = right_a; h->sp[1][1] = right_b;
    h->sp[2][0] = result_a; h->sp[2][1] = result_b;
    h->c0 = (uint32_t)op;
    h->c1 = (uint32_t)rel;
    return R_MATH;
}

static int m_compare(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    int left_a = p, left_b = e;
    int q = e;
    while (q < n && is_space_cp(s[q])) q++;
    static const char *const ops[] = {"≈", "≠", "<=", "≤", ">=", "≥", "<", ">"};
    int which = -1;
    for (int k = 0; k < 8; k++) if (lit_match(s, n, q, ops[k])) { which = k; break; }
    if (which < 0) return 0;
    int oplen = lit_match(s, n, q, ops[which]);
    q += oplen;
    while (q < n && is_space_cp(s[q])) q++;
    if (!num_parse(s, n, q, &e)) return 0;
    if (e < n && is_digit_cp(s[e])) return 0;
    h->end = e;
    h->nsp = 2;
    h->sp[0][0] = left_a; h->sp[0][1] = left_b;
    h->sp[1][0] = q; h->sp[1][1] = e;
    h->idx = which;
    return R_COMPARE;
}

static int m_power(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    int left_a = p, left_b = e;
    int q = e;
    while (q < n && is_space_cp(s[q])) q++;
    if (q >= n || s[q] != '^') return 0;
    q++;
    while (q < n && is_space_cp(s[q])) q++;
    if (!num_parse(s, n, q, &e)) return 0;
    if (e < n && is_digit_cp(s[e])) return 0;
    h->end = e;
    h->nsp = 2;
    h->sp[0][0] = left_a; h->sp[0][1] = left_b;
    h->sp[1][0] = q; h->sp[1][1] = e;
    return R_POWER;
}

static int m_percent(const uint32_t *s, int n, int p, hit *h) {
    int q = p;
    if (q < n && (s[q] == '+' || s[q] == '-')) {
        if (q > 0 && (is_digit_cp(s[q - 1]) || s[q - 1] == '%')) return 0;
        q++;
    }
    int q0 = q;
    while (q < n && is_digit_cp(s[q])) q++;
    if (q == q0) return 0;
    if (q + 1 < n && s[q] == '.' && is_digit_cp(s[q + 1])) {
        q++;
        while (q < n && is_digit_cp(s[q])) q++;
    }
    int num_b = q;
    while (q < n && is_space_cp(s[q])) q++;
    if (q >= n || (s[q] != '%' && s[q] != 0x2030)) return 0;
    h->end = q + 1;
    h->nsp = 2;
    h->sp[0][0] = p; h->sp[0][1] = num_b;
    h->sp[1][0] = q; h->sp[1][1] = q + 1;
    return R_PERCENT;
}

static int m_unit(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    for (int k = 0; k < TN_UNITS_N; k++) {
        int l = lit_match(s, n, e, TN_UNITS[k].u);
        if (!l) continue;
        int q = e + l;
        if (q < n && is_alnum_cp(s[q])) continue;
        h->end = q;
        h->nsp = 2;
        h->sp[0][0] = p; h->sp[0][1] = e;
        h->sp[1][0] = e; h->sp[1][1] = q;
        h->idx = k;
        return R_UNIT;
    }
    return 0;
}

static int m_mobile(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    if (p + 11 > n || s[p] != '1' || s[p + 1] < '3' || s[p + 1] > '9') return 0;
    for (int i = p + 2; i < p + 11; i++) if (!is_digit_cp(s[i])) return 0;
    if (p + 11 < n && is_digit_cp(s[p + 11])) return 0;
    h->end = p + 11;
    h->nsp = 1;
    h->sp[0][0] = p; h->sp[0][1] = p + 11;
    return R_MOBILE;
}

static int code_tail(const uint32_t *s, int n, int q, int groups, int *end) {
    if (groups < 3) {
        for (int l = 8; l >= 3; l--) {
            if (q + l <= n && s[q] == '-' && at_digits(s, n, q + 1, l)) {
                int e;
                if (code_tail(s, n, q + l + 1, groups + 1, &e)) { *end = e; return 1; }
            }
        }
    }
    if (q >= n || !is_digit_cp(s[q])) {
        if (groups <= 1) return 0;      // the regex requires at least one -group
        *end = q;
        return 1;
    }
    return 0;
}

static int m_code(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    for (int l = 4; l >= 3; l--) {
        if (!at_digits(s, n, p, l)) continue;
        int e;
        if (code_tail(s, n, p + l, 1, &e)) {
            h->end = e;
            h->nsp = 1;
            h->sp[0][0] = p; h->sp[0][1] = e;
            return R_CODE;
        }
    }
    return 0;
}

static int m_mag(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    for (int k = 0; k < TN_MAGS_N; k++) {
        int l = lit_match(s, n, e, TN_MAGS[k].u);
        if (!l) continue;
        h->end = e + l;
        h->nsp = 2;
        h->sp[0][0] = p; h->sp[0][1] = e;
        h->sp[1][0] = e; h->sp[1][1] = e + l;
        h->idx = k;
        return R_MAG;
    }
    return 0;
}

static int is_roman_cp(uint32_t c) {
    return c == 'I' || c == 'V' || c == 'X' || c == 'L' || c == 'C' || c == 'D' || c == 'M';
}

static int roman_follow(uint32_t c) {
    return c == 0x671F || c == 0x578B || c == 0x7EA7 || c == 0x4EE3 || c == 0x4E16 || c == 0x7C7B;
}

static int m_roman(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_alpha_cp(s[p - 1])) return 0;
    int q = p;
    while (q < n && is_roman_cp(s[q])) q++;
    if (q - p < 2 || q >= n || !roman_follow(s[q])) return 0;
    h->end = q;
    h->nsp = 1;
    h->sp[0][0] = p; h->sp[0][1] = q;
    return R_ROMAN;
}

static int m_leadzero(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && (is_digit_cp(s[p - 1]) || s[p - 1] == '.')) return 0;
    if (p >= n || cp_digit(s[p]) != 0) return 0;
    int q = p + 1;
    if (q >= n || !is_digit_cp(s[q])) return 0;
    while (q < n && is_digit_cp(s[q])) q++;
    if (q < n && (is_digit_cp(s[q]) || s[q] == '.')) return 0;
    h->end = q;
    h->nsp = 1;
    h->sp[0][0] = p; h->sp[0][1] = q;
    return R_LEADZERO;
}

static int dec_parse(const uint32_t *s, int n, int p, int *end) {
    int q = p;
    while (q < n && is_digit_cp(s[q])) q++;
    if (q == p) return 0;
    if (q + 1 < n && s[q] == '.' && is_digit_cp(s[q + 1])) {
        q++;
        while (q < n && is_digit_cp(s[q])) q++;
    }
    *end = q;
    return 1;
}

static int m_fraction(const uint32_t *s, int n, int p, hit *h) {
    int e;
    if (!dec_parse(s, n, p, &e)) return 0;
    int num_a = p, num_b = e;
    int q = e;
    while (q < n && is_space_cp(s[q])) q++;
    if (q >= n || s[q] != '/') return 0;
    q++;
    while (q < n && is_space_cp(s[q])) q++;
    if (!dec_parse(s, n, q, &e)) return 0;
    h->end = e;
    h->nsp = 2;
    h->sp[0][0] = num_a; h->sp[0][1] = num_b;
    h->sp[1][0] = q; h->sp[1][1] = e;
    return R_FRACTION;
}

static int m_hash_after(const uint32_t *s, int n, int p, hit *h) {
    if (p >= n || s[p] != '#') return 0;
    int q = p + 1;
    if (q >= n || !is_digit_cp(s[q])) return 0;
    while (q < n && is_digit_cp(s[q])) q++;
    h->end = q;
    h->nsp = 1;
    h->sp[0][0] = p + 1; h->sp[0][1] = q;
    return R_HASH_AFTER;
}

static int m_hash_before(const uint32_t *s, int n, int p, hit *h) {
    int q = p;
    while (q < n && is_digit_cp(s[q])) q++;
    if (q == p || q >= n || s[q] != '#') return 0;
    h->end = q + 1;
    h->nsp = 1;
    h->sp[0][0] = p; h->sp[0][1] = q;
    return R_HASH_BEFORE;
}

static int m_plusminus(const uint32_t *s, int n, int p, hit *h) {
    if (p + 1 >= n || s[p] != 0xB1 || !is_digit_cp(s[p + 1])) return 0;
    h->end = p + 1;
    return R_PLUSMINUS;
}

static int m_degree(const uint32_t *s, int n, int p, hit *h) {
    if (p == 0 || !is_digit_cp(s[p - 1]) || s[p] != 0xB0) return 0;
    if (p + 1 < n && (s[p + 1] == 'C' || s[p + 1] == 'F')) return 0;
    h->end = p + 1;
    return R_DEGREE;
}

static int m_pp(const uint32_t *s, int n, int p, hit *h) {
    if (!is_alpha_cp(s[p]) || p + 2 >= n || s[p + 1] != '+' || s[p + 2] != '+') return 0;
    h->end = p + 3;
    h->c0 = s[p];
    return R_PP;
}

static int m_amp(const uint32_t *s, int n, int p, hit *h) {
    (void)n;
    if (s[p] != '&') return 0;
    h->end = p + 1;
    return R_AMP;
}

static int m_range(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    int first_a = p, first_b = e;
    int q = e;
    while (q < n && is_space_cp(s[q])) q++;
    if (q >= n || (s[q] != '-' && s[q] != '~' && s[q] != 0xFF5E)) return 0;
    q++;
    while (q < n && is_space_cp(s[q])) q++;
    if (!num_parse(s, n, q, &e)) return 0;
    if (e < n && is_digit_cp(s[e])) return 0;
    h->end = e;
    h->nsp = 2;
    h->sp[0][0] = first_a; h->sp[0][1] = first_b;
    h->sp[1][0] = q; h->sp[1][1] = e;
    return R_RANGE;
}

static int m_number(const uint32_t *s, int n, int p, hit *h) {
    if (p > 0 && is_digit_cp(s[p - 1])) return 0;
    int e;
    if (!num_parse(s, n, p, &e)) return 0;
    h->end = e;
    h->nsp = 1;
    h->sp[0][0] = p; h->sp[0][1] = e;
    return R_NUMBER;
}

static int pattern_at(const uint32_t *s, int n, int p, hit *h) {
    int r;
    h->start = p;
    h->nsp = 0;
    h->c0 = h->c1 = 0;
    h->idx = -1;
    (r = m_date(s, n, p, h)); if (r) return r;
    (r = m_time(s, n, p, h)); if (r) return r;
    (r = m_score(s, n, p, h)); if (r) return r;
    (r = m_ipv4(s, n, p, h)); if (r) return r;
    (r = m_money_sym(s, n, p, h)); if (r) return r;
    (r = m_money_suf(s, n, p, h)); if (r) return r;
    (r = m_math(s, n, p, h)); if (r) return r;
    (r = m_compare(s, n, p, h)); if (r) return r;
    (r = m_power(s, n, p, h)); if (r) return r;
    (r = m_percent(s, n, p, h)); if (r) return r;
    (r = m_unit(s, n, p, h)); if (r) return r;
    (r = m_mobile(s, n, p, h)); if (r) return r;
    (r = m_code(s, n, p, h)); if (r) return r;
    (r = m_mag(s, n, p, h)); if (r) return r;
    (r = m_roman(s, n, p, h)); if (r) return r;
    (r = m_leadzero(s, n, p, h)); if (r) return r;
    (r = m_fraction(s, n, p, h)); if (r) return r;
    (r = m_hash_after(s, n, p, h)); if (r) return r;
    (r = m_hash_before(s, n, p, h)); if (r) return r;
    (r = m_plusminus(s, n, p, h)); if (r) return r;
    (r = m_degree(s, n, p, h)); if (r) return r;
    (r = m_pp(s, n, p, h)); if (r) return r;
    (r = m_amp(s, n, p, h)); if (r) return r;
    (r = m_range(s, n, p, h)); if (r) return r;
    (r = m_number(s, n, p, h)); if (r) return r;
    return R_NONE;
}

/* ------------------------------------------------------------------ _replace helpers */

static uint64_t roman_to_int(const uint32_t *s, int a, int b) {
    uint64_t total = 0;
    uint64_t previous = 0;
    for (int i = b - 1; i >= a; i--) {
        uint64_t value;
        switch (s[i]) {
        case 'I': value = 1; break;
        case 'V': value = 5; break;
        case 'X': value = 10; break;
        case 'L': value = 50; break;
        case 'C': value = 100; break;
        case 'D': value = 500; break;
        default: value = 1000; break;   // 'M'
        }
        if (value < previous) total -= value;
        else { total += value; previous = value; }
    }
    return total;
}

// ^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$
static int roman_valid(const uint32_t *s, int a, int b) {
    int i = a, k = 0;
    while (i < b && s[i] == 'M' && k < 4) { i++; k++; }
    if (i + 1 < b && s[i] == 'C' && (s[i + 1] == 'M' || s[i + 1] == 'D')) {
        i += 2;
    } else {
        if (i < b && s[i] == 'D') i++;
        k = 0;
        while (i < b && s[i] == 'C' && k < 3) { i++; k++; }
    }
    if (i + 1 < b && s[i] == 'X' && (s[i + 1] == 'C' || s[i + 1] == 'L')) {
        i += 2;
    } else {
        if (i < b && s[i] == 'L') i++;
        k = 0;
        while (i < b && s[i] == 'X' && k < 3) { i++; k++; }
    }
    if (i + 1 < b && s[i] == 'I' && (s[i + 1] == 'X' || s[i + 1] == 'V')) {
        i += 2;
    } else {
        if (i < b && s[i] == 'V') i++;
        k = 0;
        while (i < b && s[i] == 'I' && k < 3) { i++; k++; }
    }
    return i == b;
}

// _int_zh over a plain decimal string (no commas, no sign).
static void ob_int_decstr(obuf *o, const char *d, int n) {
    if (n > 30) { ob_digits_ascii(o, d, n); return; }
    int nonzero = 0;
    for (int i = 0; i < n; i++) if (d[i] != '0') { nonzero = 1; break; }
    if (!nonzero) { ob_put(o, TN_DIGIT[0]); return; }
    int sig = 0;
    for (int i = 0; i < n; i++) if (d[i] != '0') sig++;
    if (sig > 12) { ob_digits_ascii(o, d, n); return; }
    uint64_t value = 0;
    for (int i = 0; i < n; i++) value = value * 10 + (uint64_t)(d[i] - '0');
    ob_int_value(o, value);
}

// Decimal digit string times a 64-bit magnitude; out is NUL-terminated. Returns its length.
static int dec_mul(const char *d, int n, uint64_t m, char *out, int cap) {
    while (n > 1 && d[0] == '0') { d++; n--; }
    if (n == 1 && d[0] == '0') {
        if (cap < 2) return -1;
        out[0] = '0';
        out[1] = 0;
        return 1;
    }
    char tmp[96];
    int t = 0;
    uint64_t carry = 0;
    for (int i = n - 1; i >= 0; i--) {
        uint64_t cur = (uint64_t)(d[i] - '0') * m + carry;
        tmp[t++] = (char)('0' + (int)(cur % 10));
        carry = cur / 10;
    }
    while (carry) {
        tmp[t++] = (char)('0' + (int)(carry % 10));
        carry /= 10;
    }
    if (t >= cap) return -1;
    for (int i = 0; i < t; i++) out[i] = tmp[t - 1 - i];
    out[t] = 0;
    return t;
}

// _currency_zh. fraction span is (fa,fb); fa < 0 means none.
static void ob_currency(obuf *o, const uint32_t *s, int wa, int wb, int fa, int fb,
                        const char *unit) {
    int nonzero = 0;
    for (int i = wa; i < wb; i++) if (cp_digit(s[i]) > 0) { nonzero = 1; break; }
    if (fa < 0) {
        ob_int_span(o, s, wa, wb);
        ob_str(o, unit);
        return;
    }
    int first = cp_digit(s[fa]);
    int second = fb > fa + 1 ? cp_digit(s[fa + 1]) : 0;
    if (!(!nonzero && (first || second))) {
        ob_int_span(o, s, wa, wb);
        ob_str(o, unit);
    }
    if (first) {
        ob_put(o, TN_DIGIT[first]);
        ob_str(o, "角");
    }
    if (second) {
        if (first == 0 && nonzero) ob_put(o, TN_DIGIT[0]);
        ob_put(o, TN_DIGIT[second]);
        ob_str(o, "分");
    }
}

// _magnitude_zh: exact decimal integer arithmetic, no floats.
static void ob_magnitude(obuf *o, const uint32_t *s, int a, int b, int idx) {
    int sign = 0;
    if (a < b && (s[a] == '-' || s[a] == '+')) { sign = s[a] == '-' ? -1 : 1; a++; }
    if (sign < 0) ob_str(o, "负");
    else if (sign > 0) ob_str(o, "正");
    int dot = -1;
    for (int i = a; i < b; i++) if (s[i] == '.') { dot = i; break; }
    int whole_b = dot >= 0 ? dot : b;
    int frac_a = dot >= 0 ? dot + 1 : b;
    int wc = 0, fc = 0;
    for (int i = a; i < whole_b; i++) if (is_digit_cp(s[i])) wc++;
    for (int i = frac_a; i < b; i++) if (is_digit_cp(s[i])) fc++;
    if (wc + fc > 30) {
        ob_digits_zh(o, s, a, whole_b);
        if (fc) {
            ob_put(o, TN_CN_DIAN);
            ob_digits_zh(o, s, frac_a, b);
        }
        ob_str(o, TN_MAGS[idx].u);
        return;
    }
    char dig[64];
    int dn = 0;
    for (int i = a; i < whole_b; i++) if (cp_digit(s[i]) >= 0) dig[dn++] = (char)('0' + cp_digit(s[i]));
    for (int i = frac_a; i < b; i++) if (cp_digit(s[i]) >= 0) dig[dn++] = (char)('0' + cp_digit(s[i]));
    if (dn == 0) dig[dn++] = '0';
    char prod[96];
    int pn = dec_mul(dig, dn, TN_MAGS[idx].v, prod, (int)sizeof prod);
    if (pn < 0) { prod[0] = '0'; pn = 0; }
    int k = fc;
    if (k == 0 || k >= pn) {
        if (k >= pn) {
            ob_put(o, TN_DIGIT[0]);
        } else {
            ob_int_decstr(o, prod, pn);
        }
    } else {
        ob_int_decstr(o, prod, pn - k);
    }
    if (k > 0) {
        char rem[64];
        int rn = 0;
        if (k >= pn) {
            for (int i = 0; i < k - pn; i++) rem[rn++] = '0';
            for (int i = 0; i < pn; i++) rem[rn++] = prod[i];
        } else {
            for (int i = pn - k; i < pn; i++) rem[rn++] = prod[i];
        }
        while (rn > 0 && rem[rn - 1] == '0') rn--;
        if (rn) {
            ob_put(o, TN_CN_DIAN);
            ob_digits_ascii(o, rem, rn);
        }
    }
}

// _number_zh.
static void ob_number(obuf *o, const uint32_t *s, int n, const hit *h) {
    int a = h->sp[0][0], b = h->sp[0][1];
    int sign = 0;
    if (a < b && (s[a] == '-' || s[a] == '+')) { sign = s[a] == '-' ? -1 : 1; a++; }
    if (sign < 0) ob_str(o, "负");
    else if (sign > 0) ob_str(o, "正");
    int dot = -1;
    for (int i = a; i < b; i++) if (s[i] == '.') { dot = i; break; }
    if (dot >= 0) {
        ob_int_span(o, s, a, dot);
        ob_put(o, TN_CN_DIAN);
        ob_digits_zh(o, s, dot + 1, b);
        return;
    }
    int count = 0, first = -1;
    for (int i = a; i < b; i++) if (is_digit_cp(s[i])) {
        if (first < 0) first = i;
        count++;
    }
    if (count == 0) return;
    if (count > 1 && cp_digit(s[first]) == 0) { ob_digits_zh(o, s, a, b); return; }
    if (count == 4 && h->end < n && s[h->end] == TN_CN_NIAN) {
        ob_digits_zh(o, s, a, b);
        return;
    }
    int wa = h->start - 6;
    if (wa < 0) wa = 0;
    for (int i = 0; i < TN_KEYWORDS_N; i++) {
        if (lit_search(s, wa, h->start, TN_KEYWORDS[i])) { ob_digits_zh(o, s, a, b); return; }
    }
    if (count == 8 || count > 12) { ob_digits_zh(o, s, a, b); return; }
    ob_int_span(o, s, a, b);
}

static const char *currency_word(uint32_t c) {
    switch (c) {
    case 0xA5: return "元";
    case '$': return "美元";
    case 0x20AC: return "欧元";
    case 0xA3: return "英镑";
    default: return "";
    }
}

static void apply_hit(obuf *o, const uint32_t *s, int n, const hit *h, int rule) {
    switch (rule) {
    case R_DATE: {
        int y0 = h->sp[0][0], y1 = h->sp[0][1];
        int m0 = h->sp[1][0], m1 = h->sp[1][1];
        int d0 = h->sp[2][0], d1 = h->sp[2][1];
        uint64_t mo = span_u64(s, m0, m1), da = span_u64(s, d0, d1);
        if (mo < 1 || mo > 12 || da < 1 || da > 31) { ob_span(o, s, h->start, h->end); return; }
        ob_digits_zh(o, s, y0, y1);
        ob_str(o, "年");
        ob_int_value(o, mo);
        ob_str(o, "月");
        ob_int_value(o, da);
        ob_str(o, "日");
        return;
    }
    case R_TIME: {
        int h0 = h->sp[0][0], h1 = h->sp[0][1];
        int m0 = h->sp[1][0], m1 = h->sp[1][1];
        uint64_t hr = span_u64(s, h0, h1), mi = span_u64(s, m0, m1);
        int has_sec = h->nsp == 3 && h->sp[2][0] >= 0;
        uint64_t se = has_sec ? span_u64(s, h->sp[2][0], h->sp[2][1]) : 0;
        if (hr > 23 || mi > 59 || (has_sec && se > 59)) {
            ob_span(o, s, h->start, h->end);
            return;
        }
        ob_int_value(o, hr);
        ob_str(o, "点");
        if (mi) {
            if (mi < 10) ob_put(o, TN_DIGIT[0]);
            ob_int_value(o, mi);
            ob_str(o, "分");
        }
        if (has_sec) {
            ob_int_value(o, se);
            ob_str(o, "秒");
        }
        return;
    }
    case R_SCORE:
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        ob_str(o, "比");
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        return;
    case R_IPV4:
        for (int g = 0; g < 4; g++) {
            if (g) ob_put(o, TN_CN_DIAN);
            ob_int_span(o, s, h->sp[g][0], h->sp[g][1]);
        }
        return;
    case R_MONEY_SYM: {
        int unit_cp = (int)s[h->sp[0][0]];
        int fa = h->sp[2][0], fb = h->sp[2][1];
        ob_currency(o, s, h->sp[1][0], h->sp[1][1], fa, fb, currency_word((uint32_t)unit_cp));
        return;
    }
    case R_MONEY_SUF: {
        int fa = h->sp[1][0], fb = h->sp[1][1];
        uint32_t u = s[h->sp[2][0]];
        ob_currency(o, s, h->sp[0][0], h->sp[0][1], fa, fb, u == 0x5143 ? "元" : "块");
        return;
    }
    case R_MATH: {
        const char *op;
        switch (h->c0) {
        case '+': op = "加"; break;
        case '-': op = "减"; break;
        case '*': op = "乘"; break;
        case 0xD7: op = "乘"; break;
        default: op = "除以"; break;     // 0xF7
        }
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        ob_str(o, op);
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        if (h->c1) {
            ob_str(o, h->c1 == (uint32_t)'=' ? "等于" : "约等于");
            ob_cardinal_decimal(o, s, h->sp[2][0], h->sp[2][1]);
        }
        return;
    }
    case R_COMPARE: {
        static const char *const words[8] = {
            "约等于", "不等于", "小于等于", "小于等于", "大于等于", "大于等于", "小于", "大于"
        };
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        if (h->idx >= 0 && h->idx < 8) ob_str(o, words[h->idx]);
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        return;
    }
    case R_POWER:
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        ob_str(o, "的");
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        ob_str(o, "次方");
        return;
    case R_PERCENT: {
        int a = h->sp[0][0], b = h->sp[0][1];
        if (a < b && (s[a] == '-' || s[a] == '+')) {
            ob_str(o, s[a] == '-' ? "负" : "正");
            a++;
        }
        ob_str(o, s[h->sp[1][0]] == '%' ? "百分之" : "千分之");
        ob_cardinal_decimal(o, s, a, b);
        return;
    }
    case R_UNIT:
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        if (h->idx >= 0 && h->idx < TN_UNITS_N) ob_str(o, TN_UNITS[h->idx].zh);
        return;
    case R_MOBILE:
    case R_CODE:
    case R_LEADZERO:
        ob_digits_zh(o, s, h->sp[0][0], h->sp[0][1]);
        return;
    case R_MAG:
        if (h->idx >= 0 && h->idx < TN_MAGS_N)
            ob_magnitude(o, s, h->sp[0][0], h->sp[0][1], h->idx);
        return;
    case R_ROMAN: {
        int a = h->sp[0][0], b = h->sp[0][1];
        if (!roman_valid(s, a, b)) { ob_span(o, s, a, b); return; }
        ob_int_value(o, roman_to_int(s, a, b));
        return;
    }
    case R_FRACTION:
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        ob_str(o, "分之");
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        return;
    case R_HASH_AFTER:
    case R_HASH_BEFORE:
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        ob_str(o, "号");
        return;
    case R_PLUSMINUS:
        ob_str(o, "正负");
        return;
    case R_DEGREE:
        ob_put(o, 0x5EA6);               // 度
        return;
    case R_PP: {
        uint32_t c = h->c0;
        int idx = (c >= 'a' && c <= 'z') ? (int)(c - 'a') : (int)(c - 'A');
        if (idx >= 0 && idx < 26) ob_str(o, TN_LETTERS[idx]);
        ob_str(o, "加加");
        return;
    }
    case R_AMP:
        ob_str(o, "和");
        return;
    case R_RANGE:
        ob_cardinal_decimal(o, s, h->sp[0][0], h->sp[0][1]);
        ob_str(o, "到");
        ob_cardinal_decimal(o, s, h->sp[1][0], h->sp[1][1]);
        return;
    default:
        ob_number(o, s, n, h);
        return;
    }
}

/* ------------------------------------------------------------------ stages */

static int is_held_punct(uint32_t c) {
    return c == 0xFF0C || c == 0xFF1F || c == 0xFF01 || c == 0xFF1B ||
           c == 0xFF1A || c == 0x2026 || c == 0xFF08 || c == 0xFF09;
}

static int is_rate_cp(uint32_t c) {
    for (int i = 0; i < TN_RATE_N; i++) if (TN_RATE[i] == c) return 1;
    return 0;
}

static int is_alnum_dot_cp(uint32_t c) {
    if (is_alnum_cp(c)) return 1;
    for (int i = 0; i < 10; i++) if (c == TN_DIGIT[i]) return 1;
    return c == TN_CN_SHI || c == TN_CN_BAI || c == TN_CN_QIAN ||
           c == TN_CN_WAN || c == TN_CN_YI;
}

// NFC limited to the kana compositions that the reference's NFC actually performs here.
static int stage_nfc(const uint32_t *s, int n, uint32_t *d, int cap) {
    int m = 0;
    for (int i = 0; i < n;) {
        if (i + 1 < n) {
            int c = nfc_pair_find(s[i], s[i + 1]);
            if (c >= 0) {
                if (m >= cap) return -1;
                d[m++] = (uint32_t)c;
                i += 2;
                continue;
            }
        }
        if (m >= cap) return -1;
        d[m++] = s[i++];
    }
    return m;
}

static void ob_ascii_uint(obuf *o, unsigned value) {
    char tmp[10];
    int n = 0;
    if (!value) tmp[n++] = '0';
    while (value) { tmp[n++] = (char)('0' + value % 10); value /= 10; }
    for (int i = n - 1; i >= 0; i--) ob_put(o, (uint32_t)tmp[i]);
}

static void ob_roman_cardinal(obuf *o, int idx) {
    if (idx < 9) { ob_put(o, TN_DIGIT[idx + 1]); return; }
    ob_put(o, TN_CN_SHI);
    if (idx > 9) ob_put(o, TN_DIGIT[idx - 9]);      // 十一 / 十二
}

// _PRE_TRANSLATION; returns 1 when it handled the codepoint.
static int pre_emit(obuf *o, uint32_t c) {
    if (c >= 0x2160 && c <= 0x216B) { ob_roman_cardinal(o, (int)(c - 0x2160)); return 1; }
    if (c >= 0x2170 && c <= 0x217B) { ob_roman_cardinal(o, (int)(c - 0x2170)); return 1; }
    if (c >= 0x2460 && c <= 0x2473) { ob_ascii_uint(o, (unsigned)(c - 0x2460 + 1)); ob_put(o, ' '); return 1; }
    if (c >= 0x2474 && c <= 0x2487) { ob_ascii_uint(o, (unsigned)(c - 0x2474 + 1)); ob_put(o, ' '); return 1; }
    if (c >= 0x2488 && c <= 0x249B) { ob_ascii_uint(o, (unsigned)(c - 0x2488 + 1)); ob_put(o, ' '); return 1; }
    if (c >= 0x24B6 && c <= 0x24CF) { ob_put(o, (uint32_t)('A' + (c - 0x24B6))); ob_put(o, ' '); return 1; }
    if (c >= 0x24D0 && c <= 0x24E9) { ob_put(o, (uint32_t)('A' + (c - 0x24D0))); ob_put(o, ' '); return 1; }
    if (c == 0x301C) { ob_put(o, '~'); return 1; }
    return 0;
}

// _prepass: kana combinations, kana table, then the pre-translation table.
static int stage_prepass(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    for (int i = 0; i < n;) {
        if (i + 1 < n) {
            const char *rep = NULL;
            for (int k = 0; k < TN_KANA_COMBO_N; k++) {
                if (TN_KANA_COMBO[k].a == s[i] && TN_KANA_COMBO[k].b == s[i + 1]) {
                    rep = TN_KANA_COMBO[k].rep;
                    break;
                }
            }
            if (rep) { ob_str(&o, rep); i += 2; if (o.ovf) return -1; continue; }
        }
        const char *k = kana_find(s[i]);
        if (k) { ob_str(&o, k); i++; if (o.ovf) return -1; continue; }
        if (!pre_emit(&o, s[i])) ob_put(&o, s[i]);
        i++;
        if (o.ovf) return -1;
    }
    return o.n;
}

static void ob_pool(obuf *o, const char *p, int len) {
    int i = 0;
    while (i < len) {
        unsigned char b = (unsigned char)p[i];
        uint32_t c;
        int l;
        if (b < 0x80) { c = b; l = 1; }
        else if ((b & 0xE0) == 0xC0) {
            c = ((uint32_t)(b & 0x1F) << 6) | ((unsigned char)p[i + 1] & 0x3F);
            l = 2;
        } else if ((b & 0xF0) == 0xE0) {
            c = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)((unsigned char)p[i + 1] & 0x3F) << 6) |
                ((unsigned char)p[i + 2] & 0x3F);
            l = 3;
        } else {
            c = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)((unsigned char)p[i + 1] & 0x3F) << 12) |
                ((uint32_t)((unsigned char)p[i + 2] & 0x3F) << 6) |
                ((unsigned char)p[i + 3] & 0x3F);
            l = 4;
        }
        ob_put(o, c);
        i += l;
    }
}

// NFKC as a per-codepoint map, with ,?!;:...() held across the fold.
static int stage_nfkc(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    static const uint32_t held[8] = {0xFF0C, 0xFF1F, 0xFF01, 0xFF1B, 0xFF1A, 0x2026, 0xFF08, 0xFF09};
    for (int i = 0; i < n; i++) {
        uint32_t c = s[i];
        if (is_held_punct(c)) { ob_put(&o, c); continue; }
        // The reference holds punctuation at U+E000..U+E007 and restores every such codepoint,
        // so private-use input in that range becomes the punctuation as well.
        if (c >= 0xE000 && c <= 0xE007) { ob_put(&o, held[c - 0xE000]); continue; }
        int k = nfkc_find(c);
        if (k >= 0) ob_pool(&o, TN_NFKC_POOL + TN_NFKC[k].off, TN_NFKC[k].len);
        else ob_put(&o, c);
        if (o.ovf) return -1;
    }
    return o.n;
}

static void stage_latin_dot(uint32_t *s, int n) {
    for (int i = 1; i + 1 < n; i++) {
        if (s[i] != '.') continue;
        if ((is_alpha_cp(s[i - 1]) && is_alnum_cp(s[i + 1])) ||
            (is_alnum_cp(s[i - 1]) && is_alpha_cp(s[i + 1])))
            s[i] = TN_CN_DIAN;
    }
}

static int stage_pattern(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    int i = 0;
    while (i < n) {
        hit h;
        int rule = pattern_at(s, n, i, &h);
        if (rule != R_NONE && h.end > i) {
            apply_hit(&o, s, n, &h, rule);
            i = h.end;
        } else {
            ob_put(&o, s[i]);
            i++;
        }
        if (o.ovf) return -1;
    }
    return o.n;
}

static int stage_cjk_slash(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    for (int i = 0; i < n; i++) {
        if (s[i] == '/' && i > 0 && i + 1 < n && is_cjk_cp(s[i - 1]) && is_cjk_cp(s[i + 1])) {
            if (is_rate_cp(s[i - 1]) || is_rate_cp(s[i + 1])) ob_put(&o, 0x6BCF);   // 每
            else ob_str(&o, "斜线");
        } else {
            ob_put(&o, s[i]);
        }
        if (o.ovf) return -1;
    }
    return o.n;
}

static int stage_cjk_dash(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    for (int i = 0; i < n; i++) {
        if ((s[i] == '-' || s[i] == '~' || s[i] == 0xFF5E) && i > 0 && i + 1 < n &&
            is_cjk_cp(s[i - 1]) && is_cjk_cp(s[i + 1]))
            ob_put(&o, 0x5230);           // 到
        else
            ob_put(&o, s[i]);
        if (o.ovf) return -1;
    }
    return o.n;
}

static int stage_residual(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    for (int i = 0; i < n; i++) {
        const char *rep = NULL;
        for (int k = 0; k < TN_RESIDUAL_N; k++)
            if (TN_RESIDUAL[k].cp == s[i]) { rep = TN_RESIDUAL[k].rep; break; }
        if (rep) ob_str(&o, rep);
        else ob_put(&o, s[i]);
        if (o.ovf) return -1;
    }
    return o.n;
}

static void stage_latin_dash(uint32_t *s, int n) {
    for (int i = 1; i + 1 < n; i++)
        if (s[i] == '-' && is_alpha_cp(s[i - 1]) && is_alpha_cp(s[i + 1])) s[i] = 0x5230;
}

static int stage_upper_latin(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    int i = 0;
    while (i < n) {
        if (s[i] >= 'A' && s[i] <= 'Z' &&
            (i == 0 || !is_alpha_cp(s[i - 1]))) {
            int j = i;
            while (j < n && s[j] >= 'A' && s[j] <= 'Z') j++;
            if (j == n || !is_alpha_cp(s[j])) {
                for (int k = i; k < j; k++) ob_str(&o, TN_LETTERS[s[k] - 'A']);
                i = j;
                if (o.ovf) return -1;
                continue;
            }
        }
        ob_put(&o, s[i++]);
        if (o.ovf) return -1;
    }
    return o.n;
}

static int stage_latin_run(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    int i = 0;
    while (i < n) {
        if (is_alpha_cp(s[i])) {
            int j = i;
            while (j < n && is_alpha_cp(s[j])) j++;
            for (int k = i; k < j; k++) {
                int idx = (s[k] >= 'a' && s[k] <= 'z') ? (int)(s[k] - 'a') : (int)(s[k] - 'A');
                ob_str(&o, TN_LETTERS[idx]);
            }
            i = j;
            if (o.ovf) return -1;
            continue;
        }
        ob_put(&o, s[i++]);
        if (o.ovf) return -1;
    }
    return o.n;
}

static void stage_alnum_dot(uint32_t *s, int n) {
    for (int i = 1; i + 1 < n; i++)
        if (s[i] == '.' && is_alnum_dot_cp(s[i - 1]) && is_alnum_dot_cp(s[i + 1]))
            s[i] = TN_CN_DIAN;
}

static int stage_final(const uint32_t *s, int n, uint32_t *d, int cap) {
    obuf o = {d, 0, cap, 0};
    for (int i = 0; i < n; i++) {
        const char *rep = NULL;
        for (int k = 0; k < TN_FINAL_N; k++)
            if (TN_FINAL[k].cp == s[i]) { rep = TN_FINAL[k].rep; break; }
        if (rep) ob_str(&o, rep);
        else ob_put(&o, s[i]);
        if (o.ovf) return -1;
    }
    return o.n;
}

/* ------------------------------------------------------------------ entry point */

int tv_tn_normalize(const char *in, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (!in) return -1;
    int n = utf8_decode_cps(in, strlen(in), tn_a, TN_MAX_CP);
    if (n < 0) return -1;

    uint32_t *cur = tn_a, *nxt = tn_b;
    int m;

    m = stage_nfc(cur, n, nxt, TN_MAX_CP);       if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_prepass(cur, n, nxt, TN_MAX_CP);   if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_nfkc(cur, n, nxt, TN_MAX_CP);      if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    // NFKC also composes the kana pairs it has just split (halfwidth kana + marks).
    m = stage_nfc(cur, n, nxt, TN_MAX_CP);       if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    for (int i = 0; i < n; i++) if (cur[i] == 0xB7) cur[i] = ' ';   // · -> space

    stage_latin_dot(cur, n);

    m = stage_pattern(cur, n, nxt, TN_MAX_CP);   if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_cjk_slash(cur, n, nxt, TN_MAX_CP); if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_cjk_dash(cur, n, nxt, TN_MAX_CP);  if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_residual(cur, n, nxt, TN_MAX_CP);  if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;

    stage_latin_dash(cur, n);
    m = stage_upper_latin(cur, n, nxt, TN_MAX_CP); if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;
    m = stage_latin_run(cur, n, nxt, TN_MAX_CP);   if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;

    stage_latin_dash(cur, n);        // _finalize_symbols
    stage_alnum_dot(cur, n);
    m = stage_final(cur, n, nxt, TN_MAX_CP);       if (m < 0) return -1;
    { uint32_t *t = cur; cur = nxt; nxt = t; } n = m;

    int a = 0, b = n;
    while (a < b && is_space_cp(cur[a])) a++;
    while (b > a && is_space_cp(cur[b - 1])) b--;

    size_t need = 0;
    for (int i = a; i < b; i++) need += (size_t)utf8_cp_len(cur[i]);
    if (need + 1 > cap) { if (cap) out[0] = 0; return -1; }
    size_t p = 0;
    for (int i = a; i < b; i++) p += (size_t)utf8_encode(cur[i], out + p);
    out[p] = 0;
    return 0;
}
