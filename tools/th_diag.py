"""Why does tail_harmonic find 0 voiced frames in the engine output but 112 in a real recording?

Prints the raw pitch_track() distributions for each file so the coordinate/argument bug is visible
instead of guessed at.
"""
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
from debuzz import pitch_track, read_wav  # noqa: E402

for p in sys.argv[1:]:
    x, sr = read_wav(Path(p))
    print(f"\n{p}  n={len(x)} sr={sr} dur={len(x) / sr:.2f} s peak={np.abs(x).max():.4f}")
    for nfft, hop in ((1024, 256), (2048, 256), (512, 256)):
        starts, f0s, confs, *_ = pitch_track(x, sr, nfft, hop)
        s = np.asarray(starts, float)
        c = np.asarray(confs, float)
        f = np.asarray(f0s, float)
        print(f"  nfft={nfft:5d}: {len(c)} frames, starts {s.min():.0f}..{s.max():.0f} "
              f"({(s - nfft).min() / sr:.2f}..{(s - nfft).max() / sr:.2f} s unpadded), "
              f"conf max {c.max():.2f} mean {c.mean():.2f} n>0.5 {int((c > 0.5).sum())}, "
              f"f0@voiced median {np.median(f[c > 0.5]) if (c > 0.5).any() else 0:.0f}")
    env = np.array([np.mean(x[i:i + 480] ** 2) for i in range(0, len(x) - 480, 240)])
    edb = 10 * np.log10(env + 1e-20)
    print(f"  envelope: peak {edb.max():.1f} dB, frames > -12 dB {int((edb > edb.max() - 12).sum())}, "
          f"in -38..-16 dB {int(((edb > edb.max() - 38) & (edb < edb.max() - 16)).sum())}")
