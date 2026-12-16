"""De-buzz post filter for the tiny-voca output: suppress the aperiodic energy that sits between
the harmonics while the voice is sounding, and leave unvoiced frames (s/sh/f/h/x/c/z, which NEED
that noise) alone.

The engine knows the pulse period it drove the vocoder with, so on the device f0 comes for free;
this prototype estimates it so the same code can be tried on any WAV.

Per frame (32 ms Hann, hop 8 ms):
  f0, conf   autocorrelation peak and its ratio to zero-lag
  gain(f)    raised-cosine comb: 1.0 within frac*t of a harmonic, alpha in between, blended by conf
  tilt       optional shelf above 4 kHz
Then inverse FFT and weighted overlap-add.

    python tools/debuzz.py in.wav out_prefix.wav [--alpha 0.3] [--t 0.28] [--shelf -3]
    python tools/debuzz.py in.wav out_dir/ --sweep
"""
import argparse
import math
import wave
from pathlib import Path

import numpy as np


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        n, sr, frames = w.getnchannels(), w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(frames), dtype="<i2")
    if n > 1:
        data = data.reshape(-1, n).mean(axis=1)
    return data.astype(np.float64) / 32768.0, sr


def write_wav(path: Path, x, sr):
    x = np.clip(x, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32000.0).astype("<i2").tobytes())


def pitch_track(x, sr, nfft, hop, fmin=70.0, fmax=450.0):
    """f0 (0 = unvoiced) and confidence, on the same grid the STFT uses. Window starts are returned in
    the padded coordinate system so the caller can slice the identical frame."""
    pad = np.concatenate([np.zeros(nfft), x, np.zeros(nfft + hop)])
    f0s, confs, starts = [], [], []
    for p in range(0, len(pad) - nfft + 1, hop):
        f = pad[p:p + nfft]
        f = f - f.mean()
        if float(np.dot(f, f)) <= 1e-10:
            f0s.append(0.0)
            confs.append(0.0)
            starts.append(p)
            continue
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, 2 * len(f))) ** 2)[:len(f)]
        lo, hi = max(int(sr / fmax), 1), min(int(sr / fmin), len(f) - 2)
        k = int(np.argmax(ac[lo:hi])) + lo
        r = float(ac[k] / ac[0])
        starts.append(p)
        if r < 0.30:
            f0s.append(0.0)
            confs.append(0.0)
            continue
        d = ac[k - 1] - 2 * ac[k] + ac[k + 1]
        if abs(d) > 1e-12:
            k -= 0.5 * (ac[k + 1] - ac[k - 1]) / d
        f0s.append(sr / k)
        confs.append(min(1.0, max(0.0, (r - 0.30) / 0.40)))
    return np.array(starts), np.array(f0s), np.array(confs), pad


def comb_gain(freqs, f0, alpha, t):
    """1 at the harmonics, alpha in between, raised-cosine edges (hard edges ring)."""
    if f0 <= 0:
        return np.ones(len(freqs))
    dn = np.abs(freqs / f0 - np.round(freqs / f0))          # distance to nearest harmonic, in periods
    dn = np.minimum(dn, 0.5 - dn) / 0.5                      # 0 on a harmonic, 1 halfway between
    outer = min(2.0 * t, 1.0)
    ramp = np.clip((dn - t) / max(outer - t, 1e-6), 0.0, 1.0)
    g = 0.5 - 0.5 * np.cos(math.pi * ramp)
    return 1.0 - (1.0 - alpha) * g


def debuzz(x, sr, alpha=0.30, t=0.28, shelf_db=0.0, win_s=0.032, hop_s=0.008, max_hz=11500.0):
    nfft = int(2 ** math.ceil(math.log2(win_s * sr)))
    hop = int(round(hop_s * sr))
    starts, f0s, confs, pad = pitch_track(x, sr, nfft, hop)
    w = np.hanning(nfft + 2)[1:-1]
    chk = np.zeros(nfft + 4 * hop)
    for k in range(4):
        chk[k * hop:k * hop + nfft] += w ** 2
    norm = float(np.median(chk[2 * hop:3 * hop])) + 1e-9     # weighted OLA denominator
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    shelf = 10.0 ** (shelf_db / 20.0)
    tilt_gain = 1.0 + (shelf - 1.0) * (0.5 + 0.5 * np.tanh((freqs - 4000.0) / 1200.0))
    cut = freqs > max_hz
    out = np.zeros(len(pad))
    prev = None
    for j, c in enumerate(starts):
        if c + nfft > len(pad):
            break
        seg = pad[c:c + nfft]
        if float(np.dot(seg, seg)) < 1e-10:
            continue
        X = np.fft.rfft(seg * w)
        g = comb_gain(freqs, f0s[j], alpha, t) * confs[j] + (1.0 - confs[j])
        if prev is not None:                                 # time smoothing: avoids flutter
            g = 0.6 * g + 0.4 * prev
        prev = g
        g[cut] = 1.0
        Y = np.fft.irfft(X * (g * tilt_gain), n=nfft) * w
        out[c:c + nfft] += Y
    y = out[nfft:nfft + len(x)] / norm
    peak = float(np.abs(y).max())
    return y * (float(np.abs(x).max()) / peak) if peak > 1e-9 else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("outp")
    ap.add_argument("--alpha", type=float, default=0.30)
    ap.add_argument("--t", type=float, default=0.28)
    ap.add_argument("--shelf", type=float, default=0.0)
    ap.add_argument("--sweep", action="store_true", help="write a grid of strengths")
    a = ap.parse_args()
    x, sr = read_wav(Path(a.inp))
    outp = Path(a.outp)
    if a.sweep:
        outp.mkdir(parents=True, exist_ok=True)
        for al in (0.5, 0.3, 0.18, 0.1):
            for sh in (0.0, -3.0):
                y = debuzz(x, sr, alpha=al, shelf_db=sh)
                p = outp / f"db_a{int(al * 100)}_s{int(sh)}.wav"
                write_wav(p, y, sr)
                print(f"{p.name}: alpha={al} shelf={sh} dB")
    else:
        write_wav(outp, debuzz(x, sr, a.alpha, a.t, a.shelf), sr)
        print(f"wrote {outp} alpha={a.alpha} t={a.t} shelf={a.shelf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
