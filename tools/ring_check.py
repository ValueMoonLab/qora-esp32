"""Absolute (not share-normalised) check of what the de-ringer removed: same frame set, band energy before vs after."""
import sys
import wave

import numpy as np
from scipy.signal import stft


def ld(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768.0, w.getframerate()


def bandpow(x, sr, lo, hi, nperseg=1024):
    f, t, Z = stft(x, sr, nperseg=nperseg, noverlap=nperseg // 2)
    P = np.abs(Z) ** 2 / nperseg ** 2
    m = (f >= lo) & (f < hi)
    return P[m].sum(axis=0), P.sum(axis=0), t


a, sr = ld(sys.argv[1])
b, _ = ld(sys.argv[2])
n = min(len(a), len(b))
pa, tot, t = bandpow(a[:n], sr, 2000, 11000)
pb, _, _ = bandpow(b[:n], sr, 2000, 11000)
pl_a, _, _ = bandpow(a[:n], sr, 2000, 5000)
pl_b, _, _ = bandpow(b[:n], sr, 2000, 5000)
ph_a, _, _ = bandpow(a[:n], sr, 5000, 11000)
ph_b, _, _ = bandpow(b[:n], sr, 5000, 11000)
# frame set = the tail zone defined on the ORIGINAL signal
env_db = 10 * np.log10(tot + 1e-20)
pk = env_db.max()
zone = (env_db > pk - 38) & (env_db < pk - 16)
r = 10 * np.log10((pb[zone].sum() + 1e-24) / (pa[zone].sum() + 1e-24))
r2 = 10 * np.log10((pl_b[zone].sum() + 1e-24) / (pl_a[zone].sum() + 1e-24))
r3 = 10 * np.log10((ph_b[zone].sum() + 1e-24) / (ph_a[zone].sum() + 1e-24))
out = (env_db >= pk - 12)
o2 = 10 * np.log10((pb[out].sum() + 1e-24) / (pa[out].sum() + 1e-24))
print(f"tail zone: {zone.sum()} stft frames ({zone.sum() * (1024 // 2) / sr:.2f} s)")
print(f"  2-11 kHz removed: {r:+.2f} dB   (2-5k {r2:+.2f}, 5-11k {r3:+.2f})")
print(f"loud zone (within 12 dB of peak) 2-11 kHz change: {o2:+.2f} dB  <- must stay near 0")
for f in sys.argv[3:]:
    pass
