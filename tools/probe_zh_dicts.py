"""Explore pypinyin's dictionaries to size a table-only Chinese front end.

Questions:
1. what do pinyin_dict / phrases_dict values look like?
2. how many phrase entries differ from the naive char-by-char default reading?
3. do those differ ONLY for phrases containing a char with multiple readings (polyphone)?
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qora_paths
sys.path.insert(0, str(qora_paths.zh_src()))
from pypinyin import lazy_pinyin, Style
from pypinyin.pinyin_dict import pinyin_dict
from pypinyin.phrases_dict import phrases_dict

K = dict(pinyin_dict.pinyin_dict if hasattr(pinyin_dict, "pinyin_dict") else pinyin_dict)
P = dict(phrases_dict.phrases_dict if hasattr(phrases_dict, "phrases_dict") else phrases_dict)
print("types", type(K).__name__, len(K), "|", type(P).__name__, len(P))
print("sample K", list(K.items())[:3])
print("sample P", list(P.items())[:3])

def num(char):
    """numeric TONE3 readings for one char (default first)."""
    v = K.get(char)
    if v is None:
        return []
    return v if isinstance(v, list) else str(v).split()

poly = {c for c in K if len(num(c)) > 1}
print("chars with >1 raw reading:", len(poly), "of", len(K))

t0 = time.time()
DCACHE = {c: lazy_pinyin(c, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")[0] for c in K}
def default(char):
    return DCACHE.get(char, char)

print(f"default readings cached for {len(DCACHE)} chars in {time.time()-t0:.1f}s")

diff, diff_nopoly, checked = 0, 0, 0
examples = []
for w, v in list(P.items()):
    if any(c not in DCACHE for c in w):
        continue
    naive = [default(c) for c in w]
    gold = [x if isinstance(x, str) else str(x) for x in (v if isinstance(v, list) else str(v).split())]
    checked += 1
    # compare only on ascii body + tone digit present in both
    if len(gold) == len(naive) and any(g != n for g, n in zip(gold, naive)):
        diff += 1
        if not any(c in poly for c in w):
            diff_nopoly += 1
            if len(examples) < 6:
                examples.append((w, gold, naive))
    if checked > 40000:
        break
print(f"phrases checked {checked}, readings differ from naive: {diff}, "
      f"of which WITHOUT any polyphone char: {diff_nopoly} ({time.time()-t0:.1f}s)")
for e in examples:
    print("  no-poly diff:", e)
