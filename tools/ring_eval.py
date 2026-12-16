"""Evaluate a de-ringer variant against the two things that matter:

  1. TAIL  - HF energy in the sub-peak release zone must drop by ~6 dB (that is the measured excess of
     this vocoder over the real reference recordings: tail-vs-body HF share +22.7 dB here against
     +15.8 / +18.8 dB on the two natural voice files).
  2. FRICATIVE - HF energy in LOUD unvoiced frames (s / sh / f / h) must stay put; killing it is exactly
     why the global noise-branch mute (variant B) was judged worse than the original.

Usage: python tools/ring_eval.py base.wav variant.wav [variant2.wav ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
from debuzz import pitch_track, read_wav  # noqa: E402
from scipy.signal import stft  # noqa: E402

HOP, WIN = 240, 480


def frames(x, sr):
    """(frame power dB series, frame centre times, HF band power, LF band power)"""
    pw = np.array([np.mean(x[i:i + WIN] ** 2) for i in range(0, len(x) - WIN, HOP)])
    db = 10 * np.log10(pw + 1e-20)
    t = (np.arange(len(db)) * HOP + WIN / 2) / sr
    f, tt, Z = stft(x, sr, nperseg=1024, noverlap=512)
    P = np.abs(Z) ** 2
    hf = P[(f >= 2000) & (f < 11000)].sum(axis=0)
    hf4 = P[(f >= 5000) & (f < 11000)].sum(axis=0)
    lf = P[(f >= 80) & (f < 800)].sum(axis=0)
    ft = (np.arange(len(hf)) + 0.5) * 512 / sr
    return db, t, ft, hf, hf4, lf


def voicing(x, sr, t):
    starts, f0s, confs, _ = pitch_track(x, sr, 1024, 256)
    ft = (np.asarray(starts, dtype=float) + 512) / sr
    return np.interp(t, ft, np.clip(np.asarray(confs, dtype=float), 0.0, 1.0))


def main():
    base = Path(sys.argv[1])
    xb, sr = read_wav(base)
    db, t, ft, hf, hf4, lf = frames(xb, sr)
    pk = db.max()
    conf = voicing(xb, sr, t)
    vv = np.interp(ft, t, conf)
    tail = np.interp(ft, t, (db > pk - 38) & (db < pk - 16)) > 0.5
    fric = np.interp(ft, t, (db > pk - 12)) > 0.5
    fric &= vv < 0.5
    vow = np.interp(ft, t, (db > pk - 12)) > 0.5
    vow &= vv > 0.5
    print(f"base {base.name}: tail {tail.sum()} stft frames, loud-unvoiced (fricative) {fric.sum()}, voiced body {vow.sum()}")
    print(f"  reference: tail needs about -6 dB of 2-11k; fricative and body should stay near 0")
    tot_hf, tot_lf = hf.sum(), lf.sum()
    for p in [Path(x) for x in sys.argv[2:]]:
        x, _ = read_wav(p)
        d2, t2, ft2, h2, h42, l2 = frames(x[:len(xb)], sr)
        r = lambda num, den: 10 * np.log10((num.sum() + 1e-24) / (den.sum() + 1e-24))
        print(f"\n{p.name}")
        print(f"  TAIL      2-11k {r(h2[tail], hf[tail]):+.2f} dB   5-11k {r(h42[tail], hf4[tail]):+.2f} dB   (want about -6 / -8)")
        print(f"  FRICATIVE 2-11k {r(h2[fric], hf[fric]):+.2f} dB   5-11k {r(h42[fric], hf4[fric]):+.2f} dB   (want > -2)")
        print(f"  BODY      2-11k {r(h2[vow], hf[vow]):+.2f} dB   LF 80-800 {r(l2[vow], lf[vow]):+.2f} dB   (want ~0)")
        print(f"  tail HF share of file: {100 * h2[tail].sum() / tot_hf:.1f}% -> own-normalised tilt stays honest")


if __name__ == "__main__":
    main()
