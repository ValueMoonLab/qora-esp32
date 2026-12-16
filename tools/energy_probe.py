"""Does the model's own harmonic-branch energy channel drop when a syllable releases?

The engine can only gate a release trim on something it knows per frame. If channel 96/97 of the
harmonic mel tensor (the log-energy slots that response() adds to cepstrum c0) stays flat while the
AUDIO falls 20 dB, then no frame-domain gate exists and the tail has to be handled downstream.
Usage: python tools/energy_probe.py out_zh/test0.bin out_zh/ring/t0b.wav
"""
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
from debuzz import read_wav  # noqa: E402
from dump_golden import get  # noqa: E402

h = get(Path(sys.argv[1]), "harmonic")
if h.ndim == 1:
    h = h.reshape(-1, 98)
T = h.shape[0]
e = h[:, 96] + 0.0
e2 = h[:, 97]
en = 0.5 * (e + e2)
edb = en * 8.686
print(f"harmonic tensor {h.shape}, energy channel dB: min {edb.min():.1f} max {edb.max():.1f} spread {edb.max() - edb.min():.1f}")

x, sr = read_wav(Path(sys.argv[2]))
hop = 256
n = min(T, len(x) // hop)
ae = np.array([10 * np.log10(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-20) for i in range(n)])
print(f"audio envelope dB:            min {ae.min():.1f} max {ae.max():.1f} spread {ae.max() - ae.min():.1f}")
print(f"corr(model energy, audio dB) = {np.corrcoef(edb[:n] - edb[:n].max(), ae - ae.max())[0, 1]:.3f}")
rel = ae < ae.max() - 16            # frames that ARE an audible release
print(f"release frames (audio > 16 dB down): {rel.sum()} of {n}")
if rel.sum():
    print(f"  model energy there: {edb[rel].max() - edb[rel].min():.1f} dB below-peak range, "
          f"mean drop from peak {edb.max() - edb[rel].mean():.1f} dB")
print("  first 12 (model dB, audio dB):", " ".join(f"{a:.0f}/{b:.0f}" for a, b in zip(edb[:12], ae[:12])))
