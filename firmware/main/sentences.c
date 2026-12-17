// Port of tiny_voca.infer.sentences/finished (ASCII rules; "..." as U+2026 is treated as a mark).
// CJK sentence marks (。！？) and clause marks (，、；：) split with no following space; the
// ASCII rules are unchanged.
#include "sentences.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int is_ellipsis(const char *p, const char *start) {     // U+2026 ends at p
    return p - start >= 2 && (unsigned char)p[-2] == 0xE2 && (unsigned char)p[-1] == 0x80 && (unsigned char)p[0] == 0xA6;
}

static int is_mark(const char *p, const char *start) {
    return *p == '.' || *p == '!' || *p == '?' || is_ellipsis(p, start);
}

static int is_closing(char c) { return c == '"' || c == '\'' || c == ')' || c == ']'; }

// UTF-8 is self-synchronizing: a lead byte (0xE3/0xEF) never occurs inside another sequence,
// so matching the three bytes ending at p is always codepoint-aligned.
static int is_cjk_end(const char *p, const char *start) {         // 。！？ end at p
    if (p - start < 2) return 0;
    const unsigned char *u = (const unsigned char *)p;
    return (u[-2] == 0xE3 && u[-1] == 0x80 && u[0] == 0x82) ||
           (u[-2] == 0xEF && u[-1] == 0xBC && (u[0] == 0x81 || u[0] == 0x9F));
}

static int is_cjk_clause(const char *p, const char *start) {      // ，、；： end at p
    if (p - start < 2) return 0;
    const unsigned char *u = (const unsigned char *)p;
    return (u[-2] == 0xEF && u[-1] == 0xBC && (u[0] == 0x8C || u[0] == 0x9B || u[0] == 0x9A)) ||
           (u[-2] == 0xE3 && u[-1] == 0x80 && u[0] == 0x81);
}

static int is_cjk_closing(const char *p, const char *start) {     // 」』》） end at p
    if (p - start < 2) return 0;
    const unsigned char *u = (const unsigned char *)p;
    return (u[-2] == 0xE3 && u[-1] == 0x80 && (u[0] == 0x8D || u[0] == 0x8F || u[0] == 0x8B)) ||
           (u[-2] == 0xEF && u[-1] == 0xBC && u[0] == 0x89);
}

// Skips closing marks (」』》） and ASCII quotes) and spaces after a CJK mark.
static const char *skip_closing_cjk(const char *p) {
    for (;;) {
        const unsigned char *u = (const unsigned char *)p;
        if (u[0] == '"' || u[0] == '\'' || u[0] == ' ') { p++; continue; }
        if (u[0] && u[1] && u[2] && is_cjk_closing(p + 2, p)) { p += 3; continue; }
        return p;
    }
}

// CJK marks leave no space to overwrite: insert the separator NUL by shifting the tail right
// one byte. Returns 0 when the buffer (capacity `size`, current end `*end`) has no room.
static int insert_nul(char *q, char **end, int size, char *text) {
    if (*end - text + 1 >= size) return 0;
    memmove(q + 1, q, (size_t)(*end - q) + 1);
    *q = 0;
    (*end)++;
    return 1;
}

static int utf8_width(unsigned char lead) {
    if (lead >= 0xF0) return 4;
    if (lead >= 0xE0) return 3;
    if (lead >= 0xC0) return 2;
    return 1;
}

// The segment [start, end) ends with an abbreviation or an initial followed by "."
static int not_an_end(const char *start, const char *end) {
    static const char *const abbrev[] = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no",
                                         "inc", "ltd", "co", "e.g", "i.e", "a.m", "p.m"};
    if (end - start < 2 || end[-1] != '.') return 0;
    const char *w = end - 1;
    while (w > start && (isalpha((unsigned char)w[-1]) || w[-1] == '.')) w--;
    size_t len = (size_t)(end - 1 - w);
    if (len == 1 && isalpha((unsigned char)*w)) return 1;
    for (size_t i = 0; i < sizeof abbrev / sizeof *abbrev; i++)
        if (strlen(abbrev[i]) == len && !strncasecmp(w, abbrev[i], len)) return 1;
    return 0;
}

static int has_alnum(const char *s) {
    // UTF-8 bytes (>= 0x80) are content, not punctuation: Chinese text has no ASCII alnum at all,
    // and without this the splitter returned 0 segments for a bare Chinese phrase.
    for (; *s; s++) if (isalnum((unsigned char)*s) || (unsigned char)*s >= 0x80) return 1;
    return 0;
}

static void collapse_spaces(char *text) {
    char *w = text;
    int space = 1;
    for (char *r = text; *r; r++) {
        if (isspace((unsigned char)*r)) { if (!space) *w++ = ' '; space = 1; }
        else { *w++ = *r; space = 0; }
    }
    if (w > text && w[-1] == ' ') w--;
    *w = 0;
}

int tv_split_sentences(char *text, int size, char **out, int max) {
    collapse_spaces(text);
    int n = 0;
    char *seg = text;
    char *end = text + strlen(text);
    for (char *p = text; *p && n < max - 1; p++) {
        if (is_cjk_end(p, text)) {
            char *q = (char *)skip_closing_cjk(p + 1);
            unsigned char nx = (unsigned char)*q;
            if (!(nx >= 0xE0 || isupper(nx) || isdigit(nx))) continue;
            if (!insert_nul(q, &end, size, text)) break;
            if (has_alnum(seg)) out[n++] = seg;
            seg = q + 1;
            p = q;                              // the loop's p++ lands on the new segment
            continue;
        }
        if (*p != ' ' || p == text) continue;
        const char *q = p - 1;
        if (is_closing(*q) && q > text) q--;
        if (!is_mark(q, text)) continue;
        const char *next = p + 1;
        if (*next == '"' || *next == '\'' || *next == '(' || *next == '[') next++;
        if (!isupper((unsigned char)*next) && !isdigit((unsigned char)*next)) continue;
        if (not_an_end(seg, p)) continue;
        *p = 0;
        if (has_alnum(seg)) out[n++] = seg;
        seg = p + 1;
    }
    if (*seg && has_alnum(seg) && n < max) out[n++] = seg;
    return n;
}

int tv_split_clauses(char *text, int size, char **out, int max) {
    int n = 0;
    char *seg = text;
    char *end = text + strlen(text);
    for (char *p = text; *p && n < max - 1; p++) {
        if (is_cjk_clause(p, text)) {
            char *q = (char *)skip_closing_cjk(p + 1);
            if (!*q) continue;
            if (!insert_nul(q, &end, size, text)) break;
            if (has_alnum(seg)) out[n++] = seg;
            seg = q + 1;
            p = q;
            continue;
        }
        if (*p != ' ' || p == text) continue;
        char c = p[-1];
        int dash = p - text >= 3 && (unsigned char)p[-3] == 0xE2 && (unsigned char)p[-2] == 0x80 && (unsigned char)p[-1] == 0x94;
        if (c != ',' && c != ';' && c != ':' && !dash) continue;
        *p = 0;
        if (has_alnum(seg)) out[n++] = seg;
        seg = p + 1;
    }
    if (*seg && has_alnum(seg) && n < max) out[n++] = seg;
    return n;
}

int tv_split_hard(char *text, int size, char **out) {
    size_t len = strlen(text);
    long half = (long)len / 2;
    char *mid = NULL, *clause = NULL;
    for (size_t i = 0; i < len; ) {
        size_t w = (size_t)utf8_width((unsigned char)text[i]);
        if (i + w > len) break;
        size_t after = i + w;
        if (after < len) {
            long d = (long)after - half;
            if (d < 0) d = -d;
            if (!mid || d < labs((long)(mid - text) - half)) mid = text + after;
            int is_clause = (w == 1 && (text[i] == ',' || text[i] == ';' || text[i] == ':')) ||
                            (w == 3 && is_cjk_clause(text + i + 2, text));
            if (is_clause && after >= len / 4 && after <= len - len / 4 &&
                (!clause || d < labs((long)(clause - text) - half)))
                clause = text + after;
        }
        i = after;
    }
    char *cut = clause ? clause : mid;
    if (!cut) return 0;
    cut = (char *)skip_closing_cjk(cut);
    if (cut == text || !*cut) return 0;
    char *end = text + len;
    if (!insert_nul(cut, &end, size, text)) return 0;
    out[0] = text;
    out[1] = cut + 1;
    return 2;
}

void tv_finish_text(char *text) {
    size_t len = strlen(text);
    while (len && isspace((unsigned char)text[len - 1])) text[--len] = 0;
    if (!len) return;
    const char *last = strrchr(text, ' ');
    last = last ? last + 1 : text;
    int alnum = has_alnum(last);
    size_t i = len;
    while (i > (size_t)(last - text)) {                                       // closing marks after the word
        if (strchr("\"')]", text[i - 1])) { i--; continue; }
        if (i >= 3 && i - 3 >= (size_t)(last - text) && is_cjk_closing(text + i - 1, text)) { i -= 3; continue; }
        break;
    }
    char end = i ? text[i - 1] : 0;
    int ellipsis = i >= 3 && is_ellipsis(text + i - 1, text);
    int cjk = i >= 3 && is_cjk_end(text + i - 1, text);
    int marked = alnum ? (strchr(".!?,;:", end) != NULL && end) || ellipsis || cjk
                       : (strpbrk(last, ".!?") != NULL || !strcmp(last, ",") || !strcmp(last, ";") || !strcmp(last, ":"));
    if (!marked) { text[len] = '.'; text[len + 1] = 0; }
}
