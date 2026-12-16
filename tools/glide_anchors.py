"""Write pitch-glide anchors so the comb metrics can be checked for a known failure mode:
if a steady harmonic stack measures a deep noise floor but the same stack with 6 % vibrato does
not, the "inter-harmonic noise" numbers are measuring glide, not buzz, and must not be trusted.

    python tools/glide_anchors.py [outdir]
"""
import sys
import wave
from pathlib import Path

import numpy as np

SR = 24000


def save(path: Path, x):
    x = (np.clip(x / np.abs(x).max(), -1, 1) * 32000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "out_zh")
    out.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(3 * SR)) / SR
    for pct, rate, tag in ((0.0, 0.0, "g000"), (0.02, 3.0, "g002"), (0.06, 3.0, "g006"), (0.12, 4.0, "g012")):
        f0 = 230.0 * (1 + pct * np.sin(2 * np.pi * rate * t))
        phase = np.cumsum(f0) / SR
        x = sum(np.sin(2 * np.pi * n * phase) / (n ** 1.1) for n in range(1, 40))
        p = out / f"ref_{tag}.wav"
        save(p, x)
        print(f"{p.name}: glide {pct * 100:.0f}% at {rate:.0f} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
