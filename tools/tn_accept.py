"""Acceptance test: firmware/main/zh_tn.c against tiny_voca.zh_tn.normalize.

Feeds corpus sentences to `tntest <inputs.txt> batch` (one input per line) and compares every
output line with the Python reference exactly.  Needs the PC that has qora-voca-zh installed.

Usage: python tools/tn_accept.py [--n 500] [--seed 7] [--bin engine/host/tntest.exe]
"""
import argparse, json, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qora_paths
sys.path.insert(0, str(qora_paths.zh_src()))
from tiny_voca.zh_tn import normalize

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500, help="sentences to test (0 = all)")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--bin", default=str(qora_paths.ROOT / "engine/host/tntest.exe"))
ap.add_argument("--vectors", default=str(qora_paths.ROOT / "engine/host/tn_vectors.tsv"))
args = ap.parse_args()

# 1. the baked-in vectors first: these are the ones the port was tuned on
vec = subprocess.run([args.bin, args.vectors], capture_output=True, text=True,
                     encoding="utf-8", errors="replace", timeout=300)
summary = [line for line in (vec.stdout or "").splitlines() if line.strip()]
print(summary[-1] if summary else "vectors: no output")
if vec.returncode:
    sys.exit(f"vectors: tntest exited {vec.returncode}")

texts = []
with open(qora_paths.speech_corpus(), encoding="utf-8") as f:
    for line in f:
        t = json.loads(line).get("text", "")
        if t:
            texts.append(t)
random.seed(args.seed)
sample = random.sample(texts, min(args.n, len(texts)) if args.n else len(texts))
sample = [t for t in sample if "\n" not in t and "\r" not in t]

src = qora_paths.OUT_ZH / "tn_accept_input.txt"
src.parent.mkdir(parents=True, exist_ok=True)
src.write_text("\n".join(sample) + "\n", encoding="utf-8")
run = subprocess.run([args.bin, str(src), "batch"], capture_output=True, text=True,
                     encoding="utf-8", errors="replace", timeout=600)
if run.returncode:
    sys.exit(f"batch: tntest exited {run.returncode}: {run.stderr.strip()[:300]}")
got = run.stdout.splitlines()
if len(got) != len(sample):
    sys.exit(f"batch: {len(sample)} inputs, {len(got)} output lines")

bad = []
for t, c in zip(sample, got):
    try:
        p = normalize(t)
    except Exception as e:
        bad.append((t, f"<normalize raised {e}>", c))
        continue
    if p != c:
        bad.append((t, p, c))

n = len(sample)
print(f"tn: {n} sentences, {n - len(bad)} exact equal ({100.0 * (n - len(bad)) / max(n, 1):.2f}%), "
      f"first {min(10, len(bad))} diffs")
for t, p, c in bad[:10]:
    print(f"  in  {ascii(t)[:90]}")
    print(f"  py  {ascii(p)[:90]}")
    print(f"  c   {ascii(c)[:90]}")
