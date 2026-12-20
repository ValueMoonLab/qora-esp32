// Table-only Chinese front end behind the same tvp_* seam as the English (dizione) phonemizer.
//
// Why a second implementation: the PC front end uses pypinyin (3.7 MB of dictionaries) plus jieba
// (43 MB), which cannot go into a 16 MB flash, and the pronunciation has to run on the board.
// tools/build_zh_front.py replaces both with two baked tables (verified against the PC front end on
// the whole training corpus: 99.97% of tokens identical, 98.9% of sentences identical) and this file
// is the C mirror of that algorithm:
//
//   normalize (ASCII -> fullwidth punctuation, "。。。" -> "…", collapse spaces)
//   -> split at pause punctuation and at CJK/latin boundaries  (zh_text.chunks)
//   -> longest match in the word table, single chars as fallback, latin runs -> one <unk> each,
//      <sp> between words                                        (zh_text.tokenize/_piece_words)
//
// Data comes from the phonemizer partition as a TVQ1 container written by tools/pack_zh_front.py:
// zh.meta, zh.words.{key,koff,tok,toff}, zh.chars.{key,koff,tok,toff}, zh.trans, zh.punct. Keys are
// NUL-terminated UTF-8, sorted by bytes, so lookup is a binary search and nothing is allocated:
// the tables stay memory-mapped in flash (about 1 MB, versus 5.4 MB for the English data).
//
// Gold order is text normalisation first: tv_tn_normalize (zh_tn.c) expands numbers, units,
// currency, dates, times, Latin runs and symbols into Chinese, then the punctuation normalisation
// below runs on its output.  zh_tn also folds fullwidth/compatibility characters (NFKC), so the
// ASCII punctuation translation here remains for anything it leaves behind.
#include "phonemize.h"
#include "zh_tn.h"
#include "tv.h"
#include <stdio.h>
#include <string.h>

#define ZH_MAX_CP     1024        // codepoints per utterance (512 tokens max, tokens >= chars)
#define ZH_MAX_PAIRS  32
#define ZH_MAX_ENTRY  32          // bytes in a table key (8 chars x 3)

typedef struct {
    const char *keys;             // NUL-terminated, byte-sorted
    const int32_t *koff;          // [n+1] byte offsets into keys
    const int32_t *tok;           // (id | tone << 16)
    const int32_t *toff;          // [n+1] token offsets
    int n;
} zh_table;

static struct {
    int ready;
    char err[160];
    int id_bos, id_eos, id_sp, id_unk, first_phone;
    int cjk_lo, cjk_hi;
    int trans_from[ZH_MAX_PAIRS], trans_to[ZH_MAX_PAIRS], n_trans;
    int punct_cp[ZH_MAX_PAIRS], punct_id[ZH_MAX_PAIRS], n_punct;
    zh_table words, chars;
    int max_word;
} Z;

static const int32_t *blob_i32_n(const tv_file *f, const char *name, int *count, size_t *bytes) {
    const tv_entry *e = tv_file_find(f, name);
    if (!e || e->dtype != TV_I32) return NULL;
    if (count) *count = (int)(e->nbytes / sizeof(int32_t));
    if (bytes) *bytes = e->nbytes;
    return (const int32_t *)(f->base + e->offset);
}

static const int32_t *blob_i32(const tv_file *f, const char *name, int *count) {
    return blob_i32_n(f, name, count, NULL);
}

static const char *blob_u8_n(const tv_file *f, const char *name, size_t *bytes) {
    const tv_entry *e = tv_file_find(f, name);
    if (!e || e->dtype != TV_I8) return NULL;
    if (bytes) *bytes = e->nbytes;
    return (const char *)(f->base + e->offset);
}

// Validate a NUL-terminated, byte-sorted key table. Used for the word/char tables and also for an
// optional zh.seg.* table, which the shipped container does not need: a frequency-word segmentation
// table measurably LOWERED agreement with the PC reference (exact 98.93% -> 93.07% on 10696
// sentences), because greedy longest-match over a top-N list is not jieba's DAG+HMM. The optional
// blobs are still checked when present, but they take no part in tokenization.
static int validate_keys(const char *prefix, const char *keys, size_t keys_bytes,
                         const int32_t *koff, int nk) {
    if (!keys || !koff || nk < 2) {
        snprintf(Z.err, sizeof Z.err, "%s key table incomplete", prefix);
        return -1;
    }
    int n = nk - 1;
    if (koff[0] < 0 || (uint64_t)koff[n] > keys_bytes) {
        snprintf(Z.err, sizeof Z.err, "%s.koff outside key blob", prefix);
        return -1;
    }
    for (int i = 1; i <= n; i++)
        if (koff[i] < koff[i - 1]) {
            snprintf(Z.err, sizeof Z.err, "%s.koff not monotonic at %d", prefix, i);
            return -1;
        }
    for (int i = 0; i < n; i++) {
        int32_t a = koff[i], b = koff[i + 1];
        if (a < 0 || b <= a) {
            snprintf(Z.err, sizeof Z.err, "%s.koff empty range at %d", prefix, i);
            return -1;
        }
        size_t len = (size_t)(b - a);
        if (len < 2 || len > ZH_MAX_ENTRY) {
            snprintf(Z.err, sizeof Z.err, "%s key %d has unreasonable length %u", prefix, i, (unsigned)len);
            return -1;
        }
        if (keys[b - 1] != '\0' || memchr(keys + a, '\0', len - 1)) {
            snprintf(Z.err, sizeof Z.err, "%s key %d is not a single NUL-terminated string", prefix, i);
            return -1;
        }
    }
    return 0;
}

static int validate_tokens(const char *prefix, const int32_t *tok, size_t tok_bytes,
                           const int32_t *toff, int nt, int n) {
    size_t tok_count = tok_bytes / sizeof(int32_t);
    if (!tok || !toff || nt < n + 1) {
        snprintf(Z.err, sizeof Z.err, "%s token offsets incomplete", prefix);
        return -1;
    }
    if (toff[0] < 0 || (uint64_t)toff[n] > tok_count) {
        snprintf(Z.err, sizeof Z.err, "%s.toff outside token blob", prefix);
        return -1;
    }
    for (int i = 1; i <= n; i++)
        if (toff[i] < toff[i - 1]) {
            snprintf(Z.err, sizeof Z.err, "%s.toff not monotonic at %d", prefix, i);
            return -1;
        }
    return 0;
}

static int validate_optional_keys(tv_file *f, const char *prefix) {
    char name[64];
    size_t keys_bytes = 0, tok_bytes = 0;
    int nk = 0, nt = 0;
    snprintf(name, sizeof name, "%s.key", prefix);
    const char *keys = blob_u8_n(f, name, &keys_bytes);
    snprintf(name, sizeof name, "%s.koff", prefix);
    const int32_t *koff = blob_i32(f, name, &nk);
    snprintf(name, sizeof name, "%s.tok", prefix);
    const int32_t *tok = blob_i32_n(f, name, NULL, &tok_bytes);
    snprintf(name, sizeof name, "%s.toff", prefix);
    const int32_t *toff = blob_i32(f, name, &nt);
    if (!keys && !koff && !tok && !toff) return 0;   // absent: fine, not used
    if (!keys || !koff) {
        snprintf(Z.err, sizeof Z.err, "%s key table incomplete", prefix);
        return -1;
    }
    if (validate_keys(prefix, keys, keys_bytes, koff, nk)) return -1;
    // pack_zh_front.py writes only key+koff for the optional hints; tok/toff are optional extras.
    if ((tok || toff) && validate_tokens(prefix, tok, tok_bytes, toff, nt, nk - 1)) return -1;
    return 0;
}

static int load_table(tv_file *f, const char *prefix, zh_table *t) {
    char name[64];
    size_t keys_bytes = 0, tok_bytes = 0;
    int nk = 0, nt = 0;
    snprintf(name, sizeof name, "%s.key", prefix);
    t->keys = blob_u8_n(f, name, &keys_bytes);
    snprintf(name, sizeof name, "%s.koff", prefix);
    t->koff = blob_i32(f, name, &nk);
    snprintf(name, sizeof name, "%s.tok", prefix);
    t->tok = blob_i32_n(f, name, NULL, &tok_bytes);
    snprintf(name, sizeof name, "%s.toff", prefix);
    t->toff = blob_i32(f, name, &nt);
    if (!t->keys || !t->koff || !t->tok || !t->toff || nk < 2) {
        snprintf(Z.err, sizeof Z.err, "%s table incomplete", prefix);
        return -1;
    }
    t->n = nk - 1;                      // koff/toff hold n+1 entries
    if (validate_keys(prefix, t->keys, keys_bytes, t->koff, nk)) return -1;
    if (validate_tokens(prefix, t->tok, tok_bytes, t->toff, nt, t->n)) return -1;
    return 0;
}

int tvp_init(const void *container, size_t size) {
    tv_file f;
    Z.ready = 0;
    Z.err[0] = 0;
    if (tv_file_open(&f, container, size)) {
        snprintf(Z.err, sizeof Z.err, "phonemizer partition is not a TVQ1 file");
        return -1;
    }
    int meta_n = 0;
    const int32_t *meta = blob_i32(&f, "zh.meta", &meta_n);
    if (!meta || meta_n < 14) {
        snprintf(Z.err, sizeof Z.err, "zh.meta missing or too short (%d)", meta_n);
        return -1;
    }
    if (meta[0] != 1) {
        snprintf(Z.err, sizeof Z.err, "zh front end format %d unsupported", (int)meta[0]);
        return -1;
    }
    Z.id_bos = meta[4]; Z.id_eos = meta[5]; Z.id_sp = meta[6]; Z.id_unk = meta[7];
    Z.cjk_lo = meta[9]; Z.cjk_hi = meta[10]; Z.first_phone = meta[12];
    Z.max_word = meta[3] > ZH_MAX_ENTRY / 3 ? ZH_MAX_ENTRY / 3 : meta[3];
    int np = meta[11], nt = meta[8];
    if (np > ZH_MAX_PAIRS) np = ZH_MAX_PAIRS;
    if (nt > ZH_MAX_PAIRS) nt = ZH_MAX_PAIRS;
    const int32_t *pc = blob_i32(&f, "zh.punct", NULL);
    const int32_t *tr = blob_i32(&f, "zh.trans", NULL);
    if (!pc || !tr) { snprintf(Z.err, sizeof Z.err, "zh.punct/zh.trans missing"); return -1; }
    for (int i = 0; i < np; i++) { Z.punct_cp[i] = pc[2 * i]; Z.punct_id[i] = pc[2 * i + 1]; }
    Z.n_punct = np;
    for (int i = 0; i < nt; i++) { Z.trans_from[i] = tr[2 * i]; Z.trans_to[i] = tr[2 * i + 1]; }
    Z.n_trans = nt;
    if (load_table(&f, "zh.words", &Z.words) || load_table(&f, "zh.chars", &Z.chars) ||
        validate_optional_keys(&f, "zh.seg"))
        return -1;                          // the validators write the specific reason to Z.err
    if ((int)Z.words.n != meta[1] || (int)Z.chars.n != meta[2]) {
        snprintf(Z.err, sizeof Z.err, "zh table size mismatch (words %d/%d chars %d/%d)",
                 Z.words.n, (int)meta[1], Z.chars.n, (int)meta[2]);
        return -1;
    }
    Z.ready = 1;
    return 0;
}

const char *tvp_error(void) { return Z.err; }

// ---------------------------------------------------------------- UTF-8

static int utf8_decode(const char *s, size_t len, int *cps, int max) {
    size_t i = 0;
    int n = 0;
    while (i < len && n < max) {
        unsigned char c = (unsigned char)s[i];
        int cp, extra;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
        else { i++; continue; }                       // stray continuation byte
        if (i + (size_t)extra >= len) break;                   // truncated sequence
        int ok = 1;
        for (int k = 1; k <= extra; k++) {
            unsigned char x = (unsigned char)s[i + (size_t)k];
            if ((x & 0xC0) != 0x80) { ok = 0; break; }
            cp = (cp << 6) | (x & 0x3F);
        }
        i += (size_t)extra + 1;
        if (ok) cps[n++] = cp;
    }
    if (n == max && i < len) return -1;               // more codepoints than the static buffer holds
    return n;
}

static int utf8_encode(int cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F)); return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[3] = (char)(0x80 | (cp & 0x3F)); return 4;
}

static int is_space(int cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x3000; }
static int is_cjk(int cp) { return cp >= Z.cjk_lo && cp <= Z.cjk_hi; }
static int punct_of(int cp) {
    for (int i = 0; i < Z.n_punct; i++) if (Z.punct_cp[i] == cp) return Z.punct_id[i];
    return -1;
}

// ---------------------------------------------------------------- lookup
// Entry i is keys[koff[i] .. koff[i+1]) including its NUL. Sorted by bytes, so a plain binary
// search against the candidate works; tie-breaking on length handles a prefix being a real entry.
static int table_find(const zh_table *t, const char *key, int klen) {
    int lo = 0, hi = t->n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const char *e = t->keys + t->koff[mid];
        int elen = t->koff[mid + 1] - t->koff[mid] - 1;
        int m = elen < klen ? elen : klen;
        int c = memcmp(e, key, (size_t)m);
        if (c == 0) c = (elen == klen) ? 0 : (elen < klen ? -1 : 1);
        if (c < 0) lo = mid + 1;
        else if (c > 0) hi = mid - 1;
        else return mid;
    }
    return -1;
}

// ---------------------------------------------------------------- emit

typedef struct {
    int32_t *ids;
    int32_t *stress;
    int max, n;
    int overflow;
} out_t;

static void push(out_t *o, int id, int tone) {
    if (o->n >= o->max) { o->overflow = 1; return; }
    o->ids[o->n] = id;
    o->stress[o->n] = tone;
    o->n++;
}

static void begin_word(out_t *o) {                      // <sp> between words
    if (o->n > 0) {
        int last = o->ids[o->n - 1];
        if (last == Z.id_unk || last >= Z.first_phone) push(o, Z.id_sp, 0);
    }
}

static void push_entry(out_t *o, const zh_table *t, int entry) {
    for (int k = t->toff[entry]; k < t->toff[entry + 1]; k++) {
        int v = t->tok[k];
        push(o, v & 0xFFFF, (v >> 16) & 0xFF);
    }
}

static void push_word(out_t *o, const zh_table *t, int entry) {
    begin_word(o);
    push_entry(o, t, entry);
}

// One non-punctuation piece: longest match over WORDS, CHARS as fallback, latin runs -> <unk>.
static void emit_piece(out_t *o, const int *cps, int a, int b, char *keybuf) {
    int has_cjk = 0;
    for (int i = a; i < b; i++) if (is_cjk(cps[i])) { has_cjk = 1; break; }
    if (!has_cjk) return;                              // the gold drops pure latin/digit pieces
    int i = a;
    while (i < b) {
        if (!is_cjk(cps[i])) {
            int j = i;
            while (j < b && !is_cjk(cps[j]) && !is_space(cps[j])) j++;
            if (j > i) {                               // one <unk> per letter, as one word
                if (o->n > 0) {
                    int last = o->ids[o->n - 1];
                    if (last == Z.id_unk || last >= Z.first_phone) push(o, Z.id_sp, 0);
                }
                for (int k = i; k < j; k++) push(o, Z.id_unk, 0);
            }
            i = j > i ? j : i + 1;
            continue;
        }
        int hit = -1, span = 1;
        int longest = b - i < Z.max_word ? b - i : Z.max_word;
        for (int L = longest; L >= 2; L--) {
            int kb = 0;
            for (int k = 0; k < L; k++) kb += utf8_encode(cps[i + k], keybuf + kb);
            int e = table_find(&Z.words, keybuf, kb);
            if (e >= 0) { hit = e; span = L; break; }
        }
        if (hit >= 0) {
            push_word(o, &Z.words, hit);
        } else {
            int kb = utf8_encode(cps[i], keybuf);
            int e = table_find(&Z.chars, keybuf, kb);
            if (e >= 0) push_word(o, &Z.chars, e);     // unreadable char: skipped, like errors="ignore"
        }
        i += span;
    }
}

int tvp_phonemize(const char *text, int32_t *ids, int32_t *stress, int max) {
    if (!Z.ready) { snprintf(Z.err, sizeof Z.err, "phonemizer not initialized"); return -1; }
    if (!text || !*text) { snprintf(Z.err, sizeof Z.err, "text must not be empty"); return -1; }
    // Number/symbol normalisation on the raw text, exactly as the PC pipeline does
    // (zh_tn.normalize -> zh_text.normalize).  Digits expand (say "12" -> "十二"), so this needs
    // a larger buffer than the utterance itself: 6144 B holds 2048 three-byte codepoints.
    static char tbuf[6144];
    if (tv_tn_normalize(text, tbuf, sizeof tbuf) != 0) {
        snprintf(Z.err, sizeof Z.err, "text too long after number normalisation");
        return -1;
    }
    text = tbuf;
    static int cps[ZH_MAX_CP];
    static char keybuf[ZH_MAX_ENTRY];
    int n = utf8_decode(text, strlen(text), cps, ZH_MAX_CP);
    if (n < 0) { snprintf(Z.err, sizeof Z.err, "text too long (>%d codepoints)", ZH_MAX_CP); return -1; }

    // normalize: ASCII -> fullwidth punctuation, 3+ dots -> ellipsis, collapse whitespace
    int m = 0;
    for (int i = 0; i < n; ) {
        int cp = cps[i];
        for (int k = 0; k < Z.n_trans; k++) if (Z.trans_from[k] == cp) { cp = Z.trans_to[k]; break; }
        if (is_space(cp)) {
            int j = i;
            while (j < n && is_space(cps[j])) j++;
            if (m > 0 && j < n) cps[m++] = ' ';            // strip ends, collapse the middle
            i = j;
            continue;
        }
        if (cp == '.' || cp == 0x3002) {
            int j = i;
            while (j < n && (cps[j] == '.' || cps[j] == 0x3002)) j++;
            if (j - i >= 3) { cps[m++] = 0x2026; i = j; }
            else { cps[m++] = cp; i++; }
            continue;
        }
        cps[m++] = cp;
        i++;
    }
    n = m;

    out_t o = { ids, stress, max, 0, 0 };
    push(&o, Z.id_bos, 0);
    int start = 0, mode = -1;                              // 0 cjk, 1 space, 2 other
    for (int i = 0; i <= n; i++) {
        int cp = i < n ? cps[i] : -1;
        int pid = cp >= 0 ? punct_of(cp) : -1;
        if (pid >= 0 || cp < 0) {
            if (i > start) emit_piece(&o, cps, start, i, keybuf);
            if (cp >= 0) {
                if (o.n == 0 || o.ids[o.n - 1] != pid) push(&o, pid, 0);   // no doubled pause
                start = i + 1;
                mode = -1;
            }
            continue;
        }
        int kind = is_cjk(cp) ? 0 : (is_space(cp) ? 1 : 2);
        if (mode >= 0 && kind != mode && kind != 1 && mode != 1) {
            emit_piece(&o, cps, start, i, keybuf);
            start = i;
        }
        if (kind != 1) mode = kind;
    }
    push(&o, Z.id_eos, 0);
    if (o.overflow) { snprintf(Z.err, sizeof Z.err, "too many tokens (>%d)", max); return -2; }
    if (o.n <= 2) { snprintf(Z.err, sizeof Z.err, "the text has nothing to pronounce"); return -1; }
    return o.n;
}
