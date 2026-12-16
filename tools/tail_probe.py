"""Is there a metallic *tail* after each syllable? Compare the spectrum of the decaying release zone
against the loud vowel body, and time the decay.

The complaint (2026-12-16) is: "还是A最像人，就是拖了一丢丢的机器尾音" - A is the most human of all
variants, but drags a slight machine tail. If the release zone carries proportionally more 2-11 kHz
energy than the vowel body, that is a ringing filter/source tail rather than room noise, and the fix is
a per-frame release trim inside the vocoder, not a global de-noiser.
"""
import wave
from pathlib import Path

import numpy as np
from scipy.signal import welch

SR_DEFAULT = 24000


def load(p):
    with wave.open(str(p)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768.0
    return x, sr


def bands(sig, sr, nperseg=1024):
    f, P = welch(sig, sr, nperseg=min(nperseg, len(sig)))
    P = P / (P.sum() + 1e-20)
    pick = lambda a, b: 10 * np.log10(P[(f >= a) & (f < b)].sum() + 1e-12)
    cen = float((f * P).sum())
    return dict(lf=pick(80, 800), mid=pick(800, 2000), hi=pick(2000, 5000), vhf=pick(5000, 11000), centroid=cen)


def main():
    import sys

    paths = [Path(p) for p in sys.argv[1:]] or [Path("out_zh/ng/g100.wav"), Path("out_zh/golden.wav")]
    for path in paths:
        if not path.exists():
            print(f"missing: {path}")
            continue
        x, sr = load(path)
        hop, win = 120, 480
        e = np.array([20 * np.log10(np.sqrt(np.mean(x[i:i + win] ** 2)) + 1e-12) for i in range(0, len(x) - win, hop)])
        t = np.arange(len(e)) * hop / sr
        pk = e.max()
        loud = e > pk - 10
        tail = np.zeros(len(e), dtype=bool)
        for i in np.where((e > pk - 40) & (e < pk - 18))[0]:
            back = e[max(0, i - 30):i]                     # within 150 ms before, was it loud?
            tail[i] = back.size and back.max() > pk - 8 and e[i] < back.max() - 4
        body = np.concatenate([x[int(t[i] * sr):int(t[i] * sr) + win] for i in np.where(loud)[0]]) if loud.any() else np.zeros(1)
        tl = np.concatenate([x[int(t[i] * sr):int(t[i] * sr) + win] for i in np.where(tail)[0]]) if tail.any() else np.zeros(1)
        b, a = bands(body, sr), bands(tl, sr)
        print(f"\n{path}  loud {loud.sum()} frames, release {tail.sum()} frames ({tail.sum() * hop / sr:.2f} s)")
        print(f"  body : low<800 {b['lf']:+.1f}  0.8-2k {b['mid']:+.1f}  2-5k {b['hi']:+.1f}  5-11k {b['vhf']:+.1f}  centroid {b['centroid']:.0f} Hz")
        print(f"  tail : low<800 {a['lf']:+.1f}  0.8-2k {a['mid']:+.1f}  2-5k {a['hi']:+.1f}  5-11k {a['vhf']:+.1f}  centroid {a['centroid']:.0f} Hz")
        print(f"  tail - body (dB): low {a['lf'] - b['lf']:+.1f}  mid {a['mid'] - b['mid']:+.1f}  hi {a['hi'] - b['hi']:+.1f}  vhf {a['vhf'] - b['vhf']:+.1f}  centroid {a['centroid'] - b['centroid']:+.0f} Hz")
        # decay law inside the strongest releases
        durs = []
        i = 0
        while i < len(e) - 20:
            if e[i] > pk - 8:
                j = i
                while j < len(e) - 1 and e[j] > e[j + 1]:
                    j += 1
                k = next((m for m in range(i, j + 1) if e[m] < pk - 30), None)
                if k and e[k] < -45:
                    durs.append((t[k] - t[i]) * 1000.0)
                i = max(j, i + 1)
            else:
                i += 1
        if durs:
            d = np.array(durs)
            print(f"  peak->-30 dB decay: n={len(d)} median {np.median(d):.0f} ms  p90 {np.percentile(d, 90):.0f} ms")


if __name__ == "__main__":
    main()
