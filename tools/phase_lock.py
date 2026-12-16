"""Phase-locked harmonic resynthesis (a periodicity-enhancement filter) for the tiny-voca output.

Why this exists: the pitch-synchronous measurement (tools/buzz_quality.py) says the voice is only
~2 dB more harmonic than aperiodic between 1.5 and 8 kHz, where a clean pulse+filter synthetic reads
+19 to +31 dB, and it says this is true of the float model too - the aperiodicity comes from the
vocoder's own frame-wise synthesis, not from int8 porting. Muting the model's noise branch changes it
by about 2 dB, so the irregularity lives in the harmonic branch.

This filter throws the harmonic branch's phase away and rebuilds it: per STFT frame it keeps only the
bin nearest each multiple of the tracked F0, and drives each harmonic with a phase that is integrated
in time. Consecutive periods are then identical by construction, which is what a periodic voice source
sounds like; the aperiodic part (which the ear hears as the metallic/ringing fuzz) is gone.

Fricatives and aspiration ARE aperiodic and must survive, so the resynthesis is cross-faded with the
input by the voicing confidence.

    python tools/phase_lock.py in.wav out.wav [--fmax 11000] [--mix 1.0] [--band 0.55]

band  : fraction of the harmonic spacing searched for the peak (0.5 = whole cell, hard edges)
mix   : 0 = untouched, 1 = fully phase-locked voiced frames
"""
import argparse
import math
from pathlib import Path

import numpy as np

from debuzz import read_wav, write_wav, pitch_track


def phase_lock(x, sr, nfft=1024, hop=256, fmax=11000.0, band=0.55, mix=1.0):
    starts, f0s, confs, pad = pitch_track(x, sr, nfft, hop)
    w = np.hanning(nfft + 2)[1:-1]
    chk = np.zeros(nfft + 4 * hop)
    for k in range(4):
        chk[k * hop:k * hop + nfft] += w ** 2
    norm = float(np.median(chk[2 * hop:3 * hop])) + 1e-9
    df = sr / nfft
    nb = nfft // 2 + 1
    dt = hop / sr
    out = np.zeros(len(pad))
    phi = np.zeros(256)                      # one running phase per harmonic ORDER, not per bin:
    for j, c in enumerate(starts):
        if c + nfft > len(pad):
            break
        seg = pad[c:c + nfft]
        if float(np.dot(seg, seg)) < 1e-10:
            continue
        X = np.fft.rfft(seg * w)
        f0, cf = f0s[j], confs[j] * mix
        if f0 <= 0 or cf <= 0.02:
            out[c:c + nfft] += np.fft.irfft(X, n=nfft) * w
            continue
        mag = np.abs(X)
        Y = X * (1.0 - cf)                   # the part not declared voiced keeps its own spectrum
        half = max(1, int(round(band * f0 / df)))
        n = 1
        while n * f0 <= fmax and n * f0 < sr * 0.5 and n < len(phi):
            fc = n * f0
            b = int(round(fc / df))
            lo, hi = max(b - half, 1), min(b + half + 1, nb)
            k = lo + int(np.argmax(mag[lo:hi]))
            a = float(mag[k])                # amplitude from the signal; cf only weights the blend
            if a > 0.0:
                phi[n] = (phi[n] + 2.0 * math.pi * fc * dt) % (2.0 * math.pi)
                k0 = int(math.floor(fc / df))
                v = fc / df - k0             # spread over the two bins holding this frequency
                if 0 < k0 < nb - 1:
                    z = a * complex(math.cos(phi[n]), math.sin(phi[n]))
                    Y[k0] += z * (1.0 - v)
                    Y[k0 + 1] += z * v
            n += 1
        Y[0] = 0.0
        out[c:c + nfft] += np.fft.irfft(Y, n=nfft) * w
    y = out[nfft:nfft + len(x)] / norm
    peak = float(np.abs(y).max())
    return y * (float(np.abs(x).max()) / peak) if peak > 1e-9 else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("outp")
    ap.add_argument("--fmax", type=float, default=11000.0)
    ap.add_argument("--band", type=float, default=0.55)
    ap.add_argument("--mix", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    x, sr = read_wav(Path(a.inp))
    if a.sweep:
        Path(a.outp).mkdir(parents=True, exist_ok=True)
        for band in (0.30, 0.45, 0.55):
            for mx in (0.6, 1.0):
                p = Path(a.outp) / f"pl_b{int(band * 100)}_m{int(mx * 10)}.wav"
                write_wav(p, phase_lock(x, sr, band=band, mix=mx, fmax=a.fmax), sr)
                print(p.name, f"band={band} mix={mx}")
    else:
        write_wav(Path(a.outp), phase_lock(x, sr, fmax=a.fmax, band=a.band, mix=a.mix), sr)
        print("wrote", a.outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
