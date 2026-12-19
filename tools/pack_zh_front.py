"""Pack the table-only Chinese front end into a TVQ1 phonemizer partition.

Reads out_zh/zh_tables.json (tools/build_zh_front.py --dump) and writes out_zh/phonemizer_zh.bin
with the blobs firmware/main/phonemize_zh.c expects. Parallel arrays, all little-endian:

  zh.meta       i32[16]  version, n_words, n_chars, max_word_chars, id_bos, id_eos, id_sp, id_unk,
                         n_trans, cjk_lo, cjk_hi, n_punct, first_phone, n_seg, pad x2
  zh.words.key  i8[]     concatenated NUL-terminated utf-8 words, sorted by bytes (UTF-8 order ==
                         codepoint order, so the C binary search compares memcmp-style)
  zh.words.koff i32[]    n+1 byte offsets into zh.words.key
  zh.words.tok  i32[]    concatenated tokens, id | tone << 16
  zh.words.toff i32[]    n+1 token offsets
  zh.chars.*    the same four arrays for the single-char default reading (the fallback)
  zh.trans      i32[]    ascii/fullwidth punctuation translate pairs (from_cp, to_cp)
  zh.punct      i32[]    (cp, id) pairs for the pause tokens
  zh.seg.key    i8[]     optional, only when --seg-limit > 0: NUL-terminated utf-8 words
  zh.seg.koff   i32[]    n+1 byte offsets into zh.seg.key

The shipped container has no zh.seg.* (the default --seg-limit is 0): a top-frequency segmentation
table measured WORSE than no table, see PORTING-ZH.md. Keys are stored as int8 only because the
TVQ1 writer knows f32/i8/i32; the bytes are raw text, not numeric samples.

Usage: python tools/pack_zh_front.py [--tables out_zh/zh_tables.json] [--out out_zh/phonemizer_zh.bin]
"""
import argparse, json, struct, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qora_paths
import numpy as np
from export_zh import write_container            # same TVQ1 writer as the model container
sys.path.insert(0, str(qora_paths.zh_src()))
from tiny_voca import zh_text as Z

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default=str(qora_paths.OUT_ZH / "zh_tables.json"))
ap.add_argument("--out", default=str(qora_paths.OUT_ZH / "phonemizer_zh.bin"))
ap.add_argument("--max-word", type=int, default=8)
ap.add_argument("--seg-limit", type=int, default=0,
                help="pack at most N segmentation-hint words into zh.seg.* (0 = none, the shipped "
                     "default; a frequency list measured worse than nothing, see PORTING-ZH.md)")
args = ap.parse_args()

tabs = json.loads(Path(args.tables).read_text(encoding="utf-8"))
words = {w: t for w, t in tabs["words"].items() if len(w) <= args.max_word}
chars = tabs["chars"]

UNK = Z.SYMBOL_TO_ID[Z.UNK]
meta_expect = {"bos": Z.SYMBOL_TO_ID[Z.BOS], "eos": Z.SYMBOL_TO_ID[Z.EOS],
               "sp": Z.SYMBOL_TO_ID[Z.SP], "unk": UNK}


def pack(entries):
    """entries: dict name -> (sorted utf8 string -> list of (id,tone)) -> the four arrays."""
    keys, koff, toks, toff = bytearray(), [0], [], [0]
    for w in sorted(entries, key=lambda s: s.encode("utf-8")):
        b = w.encode("utf-8") + b"\0"
        keys += b
        koff.append(len(keys))
        for tid, tone in entries[w]:
            toks.append(int(tid) | (int(tone) << 16))
        toff.append(len(toks))
    # int8 because the TVQ1 writer only knows f32/i8/i32; these blobs are raw bytes
    return (np.frombuffer(bytes(keys), dtype=np.int8), np.array(koff, dtype=np.int32),
            np.array(toks, dtype=np.int32), np.array(toff, dtype=np.int32))


# segmentation-only words (opt-in, see --seg-limit): they carry no reading, they just say "these
# chars are one word". A top-frequency table measured WORSE than nothing (exact 98.93% -> 93.07%
# on 10696 sentences) because greedy longest-match is not jieba's DAG+HMM, so the default is off.
seg = [w for w in tabs.get("seg", []) if 2 <= len(w) <= args.max_word][: args.seg_limit]


def pack_keys(strings):
    keys, koff = bytearray(), [0]
    for w in sorted(strings, key=lambda s: s.encode("utf-8")):
        keys += w.encode("utf-8") + b"\0"
        koff.append(len(keys))
    return np.frombuffer(bytes(keys), dtype=np.int8), np.array(koff, dtype=np.int32)


wkey, wkoff, wtok, wtoff = pack(words)
ckey, ckoff, ctok, ctoff = pack(chars)
skey, koff_seg = pack_keys(seg) if seg else (None, None)

# punctuation: ASCII/fullwidth translate + the pause token ids
trans = []
for a, b in {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "：",
             "(": "（", ")": "）", '"': "”", "'": "”"}.items():
    trans += [ord(a), ord(b)]
punct = []
for p in Z.PUNCTUATION:
    punct += [ord(p), Z.SYMBOL_TO_ID[p]]

max_word_chars = max(len(w) for w in words)
first_phone = min(Z.SYMBOL_TO_ID[x] for x in Z.PHONES)
meta = np.array([1, len(words), len(chars), max_word_chars,
                 meta_expect["bos"], meta_expect["eos"], meta_expect["sp"], meta_expect["unk"],
                 len(trans) // 2, 0x4E00, 0x9FFF, len(punct) // 2,
                 first_phone, len(seg), 0, 0], dtype=np.int32)

tensors = {
    "zh.meta": meta,
    "zh.words.key": wkey, "zh.words.koff": wkoff, "zh.words.tok": wtok, "zh.words.toff": wtoff,
    "zh.chars.key": ckey, "zh.chars.koff": ckoff, "zh.chars.tok": ctok, "zh.chars.toff": ctoff,
    "zh.trans": np.array(trans, dtype=np.int32),
    "zh.punct": np.array(punct, dtype=np.int32),
}
if skey is not None:          # segmentation hints only exist when --seg-limit > 0; the C front end
    tensors["zh.seg.key"] = skey
    tensors["zh.seg.koff"] = koff_seg
size = write_container(args.out, tensors)
raw = {k: int(v.nbytes) for k, v in tensors.items()}
print(f"{args.out}: {size/1024:.0f} KB")
print("  words %d entries / %.0f KB keys / %.0f KB tokens" % (len(words), len(wkey)/1024, len(wtok)*4/1024))
print("  chars %d entries / %.0f KB keys / %.0f KB tokens" % (len(chars), len(ckey)/1024, len(ctok)*4/1024))
print("  seg %d entries / %.0f KB keys" % (len(seg), (len(skey) if skey is not None else 0) / 1024))
print("  meta", list(map(int, meta)), "| max_word_chars", max_word_chars)
print("  blob bytes:", {k: round(v/1024, 1) for k, v in raw.items()})
