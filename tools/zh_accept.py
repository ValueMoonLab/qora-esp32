"""Acceptance test for the on-device Chinese front end.

Runs three implementations over corpus sentences and compares them token by token:
  gold  - the PC front end (pypinyin + jieba), i.e. what the model was trained on
  sim   - the table algorithm in tools/build_zh_front.py (device_form)
  C     - firmware/main/phonemize_zh.c compiled for the host (engine/host/zhtest.exe)

  C vs sim   must be identical (this proves the port)
  sim vs gold  is the table quality (tools/build_zh_front.py reports ~99.97% tokens)
  C vs gold    is the real acceptance number for the device

Usage: python tools/zh_accept.py [--n 3000] [--seed 7]
"""
import argparse, json, random, subprocess, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qora_paths                                          # noqa: E402
sys.path.insert(0, str(qora_paths.zh_src()))
from build_zh_front import device_form, gold_form           # noqa: E402
from tiny_voca import zh_text as Z                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--bin", default=str(qora_paths.OUT_ZH / "phonemizer_zh.bin"))
ap.add_argument("--exe", default=str(qora_paths.ROOT / "engine/host/zhtest.exe"))
args = ap.parse_args()

texts = []
with open(qora_paths.speech_corpus(), encoding="utf-8") as f:
    for line in f:
        t = json.loads(line).get("text", "")
        if t:
            texts.append(t)
random.seed(args.seed)
sample = random.sample(texts, min(args.n, len(texts)))

tabs = json.loads((qora_paths.OUT_ZH / "zh_tables.json").read_text(encoding="utf-8"))
words = {w: [(int(a), int(b)) for a, b in t] for w, t in tabs["words"].items()}
chars = {c: [(int(a), int(b)) for a, b in t] for c, t in tabs["chars"].items()}
# The shipped container packs no zh.seg.* (pack_zh_front.py --seg-limit 0): a top-frequency
# segmentation table measured WORSE than nothing (exact 98.93% -> 93.07% over 10696 sentences), so
# the sim must not use one either or "C vs table-sim" would compare two different algorithms.
seg = frozenset()

src = qora_paths.OUT_ZH / "zh_accept_input.txt"
src.write_text("\n".join(sample), encoding="utf-8")
out = subprocess.run([args.exe, args.bin, str(src)], capture_output=True, text=True,
                     encoding="utf-8", errors="replace", timeout=600).stdout

# hard cases: the corpus is mostly template text, so add the awkward things the device will see
EXTRA = ["2026年了，AI越来越强。", "请播放周杰伦的《稻香》。", "温度是25.5摄氏度，湿度60%。",
         "你好，世界！今天天气不错——真的吗？", "请把音量调到50%，然后安静一会儿。",
         "Chrome打开网页很慢，WiFi信号不好。", "他一边说'你好'，一边挥手。", "张三丰，慕容雪，欧阳娜娜。",
         "人工智能、机器学习、深度学习——它们有什么区别？", "3.14159乘以2等于6.28318。",
         "重庆的银行很多，行长的儿子很行。", "他还了钱，还说对不起。", "六十六岁的老刘买了一个6。",
         "C盘还有多少空间？", "李师傅在做_license_的事。",
         "2026年12月19日 8:30", "¥1299.50", "60km/h", "3/4", "第二期", "5G",
         "ABC123", "10~20", "-5℃", "10:05:30", "100.50元", "0.05", "第Ⅲ期",
         "#12", "50%", "AI"]
src2 = qora_paths.OUT_ZH / "zh_accept_extra.txt"
src2.write_text("\n".join(EXTRA), encoding="utf-8")
out2 = subprocess.run([args.exe, args.bin, str(src2)], capture_output=True, text=True,
                      encoding="utf-8", errors="replace", timeout=600).stdout

def parse(blob):
    res = {}
    for ln in blob.splitlines():
        p = ln.split(" ")
        if p[1] == "ERR":
            res[int(p[0])] = ("ERR", p[2] if len(p) > 2 else "")
            continue
        n = int(p[1])
        res[int(p[0])] = ([int(x) for x in p[2].split(",")], [int(x) for x in p[3].split(",")])
        assert len(res[int(p[0])][0]) == n
    return res

C = parse(out)
C2 = parse(out2)

def agree(a, b):
    if a == b:
        return len(a), len(a)
    sm = __import__("difflib", fromlist=["SequenceMatcher"]).SequenceMatcher(None, a, b, autojunk=False)
    return sum(x.size for x in sm.get_matching_blocks()), len(a)

tot = ex_cs = ex_cg = 0
same_cs = sum_cs = same_cg = sum_cg = 0
bad = []
for i, t in enumerate(sample, 1):
    try:
        g = gold_form(t)
    except Exception:
        continue
    s = device_form(t, words, chars, seg)
    c = C.get(i)
    if not c or c[0] == "ERR":
        bad.append(("C-err", t, c))
        continue
    tot += 1
    a, b = agree(s[0], c[0]), agree(g[0], c[0])
    same_cs += a[0]; sum_cs += a[1]
    same_cg += b[0]; sum_cg += b[1]
    ex_cs += int(s[0] == c[0] and s[1] == c[1])
    ex_cg += int(g[0] == c[0] and g[1] == c[1])
    if g[0] != c[0] and len(bad) < 10:
        sm = __import__("difflib", fromlist=["SequenceMatcher"]).SequenceMatcher(None, g[0], c[0])
        op = [o for o in sm.get_opcodes() if o[0] != "equal"][:2]
        bad.append(("diff", t, op))

print(f"corpus sample: {tot} sentences")
print(f"  C vs table-sim : tokens {same_cs/max(sum_cs,1):.4%}, exact {ex_cs/max(tot,1):.4%}")
print(f"  C vs PC gold   : tokens {same_cg/max(sum_cg,1):.4%}, exact {ex_cg/max(tot,1):.4%}")
for kind, t, d in bad[:8]:
    print(f"  {kind}: {t[:36]}  {str(d)[:90]}")

print("\nhard cases (not in the training corpus):")
for i, t in enumerate(EXTRA, 1):
    c = C2.get(i)
    if not c or c[0] == "ERR":
        print(f"  ERR   {t[:30]} -> {c}")
        continue
    try:
        g = gold_form(t)
        ok = "OK " if g[0] == c[0] else "DIF"
    except Exception as e:
        ok, g = "n/a", None
    known = sum(1 for ch in t if unicodedata.category(ch).startswith("L") and not (0x4E00 <= ord(ch) <= 0x9FFF))
    print(f"  {ok}  ids={len(c[0]):3d}  {t[:34]}" + (f"  [{len(g[0])} vs {len(c[0])} tokens]" if g and ok=='DIF' else ""))
    if ok == "DIF":
        print(f"        gold {g[0][:18]}")
        print(f"        C    {c[0][:18]}")
