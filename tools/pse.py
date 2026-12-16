"""Periodicity enhancement (time-domain, pitch-synchronous) - the honest version of "remove the
background noise inside the voice without killing the fricatives".

Muting the vocoder's noise branch entirely (tools/../engine --noise-gain 0) made the voice *worse* to
the ear, because it deletes fricatives and breath together with the fuzz. The fuzz is instead measured
as energy that fails to repeat from one glottal period to the next, so this filter attacks exactly
that: estimate the periodic part of the signal by averaging it against copies delayed by an integer
number of periods, then attenuate only the difference.

    h[n] = sum_k w_k x[n - k P(n)]        (P = sr/f0, interpolated per sample)
    y[n] = conf*(h + g*(x - h)) + (1-conf)*x

For a signal that is periodic with period P every coefficient passes each harmonic at gain 1, so the
harmonic spectrum is untouched (unlike an FFT comb gate, which cannot see a moving f0). Unvoiced frames
are left alone by conf, so 沙沙的擦音 survives. g = 0 removes all aperiodicity inside voiced stretches,
g = 1 leaves the signal untouched.

Caveat recorded for later: this filter *is* the thing the pitch-synchronous hnr metric measures, so its
numbers improve by construction and cannot be used as evidence - the ear decides.

    python tools/pse.py in.wav out.wav [--g 0.0] [--k 2] [--cv 0.5]
"""
import argparse
from pathlib import Path

import numpy as np

from debuzz import read_wav, write_wav, pitch_track


def f0_curve(n, sr, starts, f0s, confs, cv):
    frames = np.array(starts, dtype=float) + (np.array(f0s > 0) * 0.0)
    idx = np.arange(n, dtype=float)
    good = (f0s > 0)
    if not good.any():
        return np.zeros(n), np.zeros(n)
    g0 = np.interp(idx, frames[good], f0s[good])              # f0 at every sample
    c = np.interp(idx, frames, np.clip(confs, 0.0, 1.0)) ** cv  # voicing weight
    per = sr / np.clip(g0, 40.0, 600.0)
    # smooth the period so that rapid tracking jitter does not detune the comb
    m = max(3, int(round(0.02 * sr)))
    ker = np.hanning(m)
    ker /= ker.sum()
    per = np.convolve(np.pad(per, m, mode="edge"), ker, mode="same")[m:-m]
    return per, c


def pse(x, sr, g=0.0, k=2, cv=0.5, nfft=1024, hop=256):
    starts, f0s, confs, _ = pitch_track(x, sr, nfft, hop)
    per, conf = f0_curve(len(x), sr, starts, f0s, confs, cv)
    idx = np.arange(len(x), dtype=float)
    ext = np.concatenate([np.repeat(x[0], 4096), x, np.repeat(x[-1], 4096)])
    base = np.arange(len(ext), dtype=float) - 4096.0   # sample index of each ext element, in x's frame
    w = np.ones(max(1, k)) / max(1, k)   # equal weights: every harmonic of P passes at gain 1
    h = np.zeros(len(x))
    pos = idx.astype(float)
    for j, wk in enumerate(w):
        h += wk * np.interp(pos - j * per, base, ext)
    y = h + g * (x - h)
    out = conf * y + (1.0 - conf) * x
    peak = float(np.abs(out).max())
    xin = float(np.abs(x).max())
    return out * (xin / peak) if peak > 1e-9 else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("outp")
    ap.add_argument("--g", type=float, default=0.0, help="0 = strip all aperiodicity when voiced")
    ap.add_argument("--k", type=int, default=2, help="periods averaged (2 = self + 1 back)")
    ap.add_argument("--cv", type=float, default=0.5, help="voicing confidence exponent")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    x, sr = read_wav(Path(a.inp))
    if a.sweep:
        Path(a.outp).mkdir(parents=True, exist_ok=True)
        for g in (0.0, 0.3):
            for k in (2, 3):
                p = Path(a.outp) / f"pse_g{int(g * 10)}_k{k}.wav"
                write_wav(p, pse(x, sr, g=g, k=k), sr)
                print(p.name, f"g={g} k={k}")
    else:
        write_wav(Path(a.outp), pse(x, sr, g=a.g, k=a.k, cv=a.cv), sr)
        print("wrote", a.outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
