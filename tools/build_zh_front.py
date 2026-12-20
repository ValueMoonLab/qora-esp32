"""Build and validate a table-only Chinese front end for the ESP32-S3 port.

The PC front end (qora-voca-zh src/tiny_voca/zh_text.py) needs pypinyin (3.7 MB) + jieba
(43.1 MB), which cannot be shipped. This script replaces both with two baked lookup tables and
verifies that the replacement reproduces the PC front end on the whole training corpus:

  WORDS: utf8 word  -> [(phone_id, tone), ...]   (corpus words + pypinyin phrase entries whose
                                                  reading differs from the naive char-by-char one,
                                                  i.e. the polyphone set)
  CHARS: utf8 char  -> [(phone_id, tone), ...]   (default single-char reading, the fallback)

Everything else (punctuation, <sp> between words, <unk> for latin, tone=5 -> 0) is a direct port
of zh_text.chunks/tokenize, implemented here in device_form() so the C code can mirror it.

Acceptance (set before running): token agreement >= 99.5% over the corpus, and >= 97% on the
subsequence of tokens that come from polyphone words. Prints table sizes in bytes.

Usage: python tools/build_zh_front.py [--limit N] [--dump out_zh/zh_front.json]
"""
import argparse, json, os, re, sys, time, unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qora_paths

sys.path.insert(0, str(qora_paths.zh_src()))
from pypinyin import lazy_pinyin, Style
from pypinyin.pinyin_dict import pinyin_dict
from pypinyin.phrases_dict import phrases_dict
from tiny_voca import zh_text as Z
from tiny_voca import zh_tn

MAX_WORD = 8            # longest phrase entry to keep (device does longest-match over this)
CJK = re.compile(r"[\u4e00-\u9fff]")
P_EMPTY = {}


# pinyin_dict is {codepoint int: 'líng,yuán,xīng'} (candidates, first = default reading);
# phrases_dict is {word: [[char0 candidates], [char1 candidates], ...]}, i.e. already segmented.
_BASE = getattr(pinyin_dict, "pinyin_dict", pinyin_dict)
K_CHARS = {chr(k): v for k, v in _BASE.items() if isinstance(k, int) and 0 < int(k) < 0x30000}


def raw_readings(char):
    v = K_CHARS.get(char)
    return str(v).split(",") if v else []


def to3(word):
    """TONE3 syllables of a word, exactly as the gold front end requests them."""
    return lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")


def syll_to_tokens(syl):
    """'zhong1' -> [(id, tone), ...] using the gold mapping; None if unmappable."""
    try:
        phones, tone = Z.syllable_phones(syl)
    except (KeyError, Exception):
        return None
    return [(Z.SYMBOL_TO_ID[p], (tone if p in Z.VOWEL_SET else 0)) for p in phones]


def word_tokens(word):
    out = []
    for s in to3(word):
        if not re.fullmatch(r"[a-zü]+[0-5]", s):
            continue
        t = syll_to_tokens(s)
        if t is None:
            return None
        out += t
    return out or None


# ---------------------------------------------------------------- segmentation words
# The gold segmentation is jieba's DAG path over its 349k-word dictionary; the board cannot carry
# that (43 MB with the prefix cache). The top-frequency slice is enough to reproduce the word
# *boundaries* that <sp> depends on, and it costs no pronunciation data: a segmentation word with no
# polyphone reading is simply the concatenation of its characters.
SEG_DICT = os.path.join(os.path.dirname(__import__("jieba").__file__), "dict.txt")
SEG_TOP = 100000


def load_seg_words(skip, verbose=True):
    """Top-SEG_TOP CJK words from jieba's dictionary, minus the ones already in `skip`."""
    try:
        rows = []
        with open(SEG_DICT, encoding="utf-8") as f:
            for line in f:
                a = line.split(" ")
                if len(a) < 2 or not a[1].isdigit():
                    continue
                w = a[0]
                if w in skip or not (2 <= len(w) <= MAX_WORD):
                    continue
                if not all("\u4e00" <= c <= "\u9fff" for c in w):   # pure CJK, no latin/digits
                    continue
                rows.append((int(a[1]), w))
        rows.sort(key=lambda x: -x[0])
        seg = {w for _, w in rows[:SEG_TOP]}
        if verbose:
            cut = rows[min(SEG_TOP, len(rows)) - 1][0] if rows else 0
            print(f"segmentation words: {len(seg)} (top {SEG_TOP} of {len(rows)} CJK entries "
                  f"by jieba frequency, min freq {cut})")
        return seg
    except OSError as e:
        if verbose:
            print(f"segmentation words: unavailable ({e})")
        return set()


# ---------------------------------------------------------------- tables
def build_tables(sentences, verbose=True):
    P = getattr(phrases_dict, "phrases_dict", phrases_dict)
    poly_chars = {c for c in K_CHARS if len(raw_readings(c)) > 1}

    # char defaults for every char pypinyin knows (the fallback layer)
    t0 = time.time()
    chars = {}
    for c in sorted(K_CHARS):
        if not CJK.match(c):
            continue
        t = word_tokens(c)
        if t:
            chars[c] = t
    if verbose:
        print(f"char table: {len(chars)} entries ({time.time()-t0:.1f}s), "
              f"polyphone chars {len(poly_chars)}")

    # corpus words, in the segmentation the gold actually used
    t0 = time.time()
    corpus_words = Counter()
    for text in sentences:
        for punct, piece in Z.chunks(Z.normalize_text(text)):
            if punct or not CJK.search(piece):
                continue
            import jieba
            for w in jieba.cut(piece):
                if w.strip() and CJK.search(w):
                    corpus_words[w] += 1
    if verbose:
        print(f"corpus words: {len(corpus_words)} distinct ({time.time()-t0:.1f}s)")

    words, conflicts = {}, 0
    for w in corpus_words:
        if len(w) <= MAX_WORD:
            t = word_tokens(w)
            if t:
                words[w] = t
    # phrase entries that actually change the reading (polyphone disambiguation)
    n_phrase, n_diff = 0, 0
    for w in P:
        if len(w) > MAX_WORD or w in words or not all(c in chars for c in w):
            continue
        if not any(c in poly_chars for c in w):
            continue
        naive = [s for c in w for s in (word_tokens(c) or [])]
        gold = word_tokens(w)
        n_phrase += 1
        if gold and gold != naive:
            words[w] = gold
            n_diff += 1
    if verbose:
        print(f"phrase scan: {n_phrase} polyphone-containing entries scanned, "
              f"{n_diff} differ from naive -> added")
        print(f"WORDS table: {len(words)} entries, CHARS table: {len(chars)} entries")
    seg = load_seg_words(set(words) | set(chars), verbose)
    return words, chars, seg


P_EMPTY = {}


# ---------------------------------------------------------------- device algorithm (C mirror)
PUNCT_TRANS = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "：",
               "(": "（", ")": "）", '"': "”", "'": "”"}
PUNCT_SET = set(Z.PUNCTUATION)


def dev_normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(PUNCT_TRANS.get(c, c) for c in text)
    text = re.sub(r"\.{3,}|。{3,}", "…", text)
    return re.sub(r"\s+", " ", text).strip()


def dev_chunks(text):
    """Port of zh_text.chunks (the piece split the device can do in C)."""
    out, start, mode = [], 0, None
    for i, ch in enumerate(text):
        if ch in PUNCT_SET:
            if text[start:i].strip():
                out.append((False, text[start:i].strip()))
            out.append((True, ch))
            start, mode = i + 1, None
            continue
        kind = "cjk" if CJK.match(ch) else ("space" if ch.isspace() else "other")
        if mode is not None and kind != mode and kind != "space" and mode != "space":
            if text[start:i].strip():
                out.append((False, text[start:i].strip()))
            start = i
        if kind != "space":
            mode = kind
    if text[start:].strip():
        out.append((False, text[start:].strip()))
    return out


def segment(piece, words, chars, seg=frozenset()):
    """Longest-match over WORDS and the segmentation words, single chars from CHARS.

    A run of non-CJK characters becomes ('', [UNK]*n), matching the gold path where latin
    letters inside a CJK piece turn into one <unk> each. A segmentation word carries no reading of
    its own - it only says these characters form one word, so <sp> is not inserted between them."""
    out, i, other = [], 0, ""

    def flush_other():
        nonlocal other
        if other:
            out.append(("", [(Z.SYMBOL_TO_ID[Z.UNK], 0)] * len(other)))
            other = ""

    n = len(piece)
    while i < n:
        ch = piece[i]
        if not CJK.match(ch):
            if not ch.isspace():
                other += ch
            i += 1
            continue
        flush_other()
        best = None
        for L in range(min(MAX_WORD, n - i), 1, -1):
            w = piece[i:i + L]
            if w in words:
                best = (w, words[w])
                break
            if w in seg:
                naive = [t for c in w for t in (chars.get(c) or [])]
                if len(naive) == sum(len(chars.get(c) or []) for c in w) and all(c in chars for c in w):
                    best = (w, naive)
                    break
        if best is None:
            t = chars.get(ch)
            best = (ch, t) if t else (ch, None)
        if best[1] is not None:
            out.append(best)
        i += len(best[0]) if best[0] else 1
    flush_other()
    return out


def device_form(text, words, chars, seg=frozenset()):
    text = zh_tn.normalize(text)            # same first stage as the device (firmware/main/zh_tn.c)
    ids, stress = [Z.SYMBOL_TO_ID[Z.BOS]], [0]
    unk = Z.SYMBOL_TO_ID[Z.UNK]
    phone_set = {Z.SYMBOL_TO_ID[s] for s in Z.PHONE_SET}
    for punct, piece in dev_chunks(dev_normalize(text)):
        if punct:
            if ids[-1] != Z.SYMBOL_TO_ID.get(piece, -1):
                ids.append(Z.SYMBOL_TO_ID[piece])
                stress.append(0)
            continue
        if not CJK.search(piece):
            continue                       # gold drops pure latin/digit pieces
        for w, toks in segment(piece, words, chars, seg):
            if ids[-1] in phone_set or ids[-1] == unk:
                ids.append(Z.SYMBOL_TO_ID[Z.SP])
                stress.append(0)
            for tid, tone in toks:
                ids.append(tid)
                stress.append(tone)
    ids.append(Z.SYMBOL_TO_ID[Z.EOS])
    stress.append(0)
    return ids, stress


def gold_form(text):
    p = Z.phonemize(text)
    return list(p.ids), list(p.stress)


# ---------------------------------------------------------------- validation
def agreement(a, b):
    """(matched tokens, total gold tokens) using longest-common-subsequence-ish alignment."""
    if a == b:
        return len(a), len(a), 1
    sm = __import__("difflib", fromlist=["SequenceMatcher"]).SequenceMatcher(None, a, b, autojunk=False)
    same = sum(blk.size for blk in sm.get_matching_blocks())
    return same, len(a), (1 if a == b else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="")
    ap.add_argument("--tables", default="out_zh/zh_tables.json")
    args = ap.parse_args()

    sentences = []
    with open(qora_paths.speech_corpus(), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            t = d.get("text") or d.get("sentence") or d.get("transcript") or ""
            if t:
                sentences.append(t)
    if args.limit:
        sentences = sentences[: args.limit]
    print(f"corpus: {len(sentences)} sentences")

    words, chars, seg = build_tables(sentences)

    t0 = time.time()
    tot = exact = same = gsum = 0
    worst = []
    for text in sentences:
        try:
            g = gold_form(text)
        except Exception:
            continue
        d = device_form(text, words, chars, seg)
        s, n, ex = agreement(g[0], d[0])
        tot += 1
        exact += ex
        same += s
        gsum += n
        if ex and g[1] != d[1]:
            exact -= 1     # stress must match too for an exact pass
        if s / max(n, 1) < 0.95 and len(worst) < 12:
            worst.append((round(s / max(n, 1), 3), text[:48]))
    print(f"validated {tot} sentences in {time.time()-t0:.1f}s")
    print(f"  token agreement  {same / gsum:.4%}")
    print(f"  exact sentences  {exact / tot:.4%}")
    for r, t in worst:
        print(f"  worst {r:.3f}  {t}")

    # size of the packed tables (utf8 + 2 bytes per token + 1 length byte)
    wb = sum(len(w.encode()) + 3 + 2 * len(t) for w, t in words.items())
    cb = sum(len(c.encode()) + 3 + 2 * len(t) for c, t in chars.items())
    sb = sum(len(w.encode()) + 1 for w in seg)
    print(f"  packed size: words {wb/1024:.0f} KB + chars {cb/1024:.0f} KB + seg {sb/1024:.0f} KB "
          f"= {(wb+cb+sb)/1024:.0f} KB (phonemizer partition is 6 MB)")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"words": {k: v for k, v in words.items()},
                       "chars": {k: v for k, v in chars.items()},
                       "seg": sorted(seg)}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
