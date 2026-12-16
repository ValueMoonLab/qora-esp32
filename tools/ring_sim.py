"""Replicate the C de-ringer follower in numpy to see what the gate actually does on the real signal."""
import sys
import wave

import numpy as np

with wave.open(sys.argv[1]) as w:
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768.0

aE = 1 - np.exp(-1 / (0.008 * sr))
aR = 1 - np.exp(-1 / (0.025 * sr))
aP = 1 - np.exp(-1 / (1.5 * sr))
env = np.zeros(len(x))
pk = np.zeros(len(x))
want = np.zeros(len(x))
e, p = 0.0, 1e-20
for i in range(len(x)):
    y = x[i]
    e += aE * (y * y - e)
    p = e if e > p else p + aP * (e - p)
    r = e / (p + 1e-20)
    want[i] = min(max((0.1 - r) / (0.1 - 0.004), 0.0), 1.0)
    env[i], pk[i] = e, p
rr = np.zeros(len(x))
g = 0.0
for i in range(len(x)):
    g += aR * (want[i] - g)
    rr[i] = g

t = np.arange(len(x)) / sr
pe = pk.max()
zone = (env > pe * 0.000158) & (env < pe * 0.025)          # -38..-16 dB of the follower
print(f"follower peak power {10 * np.log10(pe):+.1f} dB; tail-zone samples {zone.sum()} = {zone.sum() / sr:.2f} s")
for lo, hi in [(-38, -30), (-30, -24), (-24, -18), (-18, -12), (-12, 0)]:
    m = (env > pe * 10 ** (lo / 10)) & (env < pe * 10 ** (hi / 10))
    if m.sum():
        print(f"  env {lo:+3d}..{hi:+3d} dB: n={m.sum():6d} ({m.sum() * 3 / sr:.2f} s)  want mean {want[m].mean():.3f}  rr mean {rr[m].mean():.3f}")
print(f"overall rr: mean {rr.mean():.3f}  p90 {np.percentile(rr, 90):.3f}  max {rr.max():.3f}")
print("first 12 transitions of want crossing 0.5:", np.round(t[(want > 0.5) & ~(np.roll(want > 0.5, 1))][:12], 3))
