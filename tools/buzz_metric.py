"""Objective "electronic / buzzy voice" metrics, so 去电音 can be measured instead of argued.

Per file it reports, over voiced frames only:
  cpp    cepstral peak prominence (dB). The standard voice-quality metric: clean, naturally
         modulated voice scores high; a periodic-excitation vocoder with a flat harmonic comb
         scores low. Higher = less robotic.
  hnr    harmonic-to-noise ratio (dB), harmonics of the estimated F0 vs the interpolated
         noise floor between them. A vocoder that injects broadband noise between harmonics
         (the "metallic hiss") shows up here.
  hf_tilt dB(3-8 kHz) - dB(0.2-3 kHz). Electronic voices are usually too bright / too flat.
  hf_noise dB. Average energy 6-11.5 kHz between harmonics relative to the harmonic ridge in
         the same band - the buzz band specifically.
  flat4k spectral flatness (dB) of 4-11.5 kHz. Pure tone -> very negative, hiss -> near 0.
  f0sd    F0 standard deviation (cents) over voiced frames. Zero modulation = robotic drone;
         real speech sits around 150-400 cents for a short sentence.

Usage:  python tools/buzz_metric.py a.wav b.wav ...
"""
import argparse
import json
import math
import sys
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


def frames_of(x, sr, win_s=0.040, hop_s=0.010):
    win = int(round(win_s * sr))
    hop = int(round(hop_s * sr))
    if len(x) < win:
        return np.zeros((0, win)), hop
    idx = 1 + (len(x) - win) // hop
    pos = np.arange(idx) * hop
    return np.stack([x[p:p + win] for p in pos]), hop


def hann(win):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)


def f0_of_frame(f, sr, fmin=70.0, fmax=400.0):
    """Autocorrelation F0 with parabolic peak interpolation. 0 if unvoiced."""
    f = f - f.mean()
    e = float(np.dot(f, f))
    if e <= 1e-9:
        return 0.0
    n = len(f)
    spec = np.fft.rfft(f, 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[: n]
    lo, hi = int(sr / fmax), int(sr / fmin)
    if hi >= n:
        hi = n - 1
    seg = ac[lo:hi]
    if len(seg) < 3:
        return 0.0
    k = int(np.argmax(seg)) + lo
    if ac[k] / ac[0] < 0.30:                     # weak periodicity -> treat as unvoiced
        return 0.0
    if 0 < k < n - 1:
        d = ac[k - 1] - 2 * ac[k] + ac[k + 1]
        if abs(d) > 1e-12:
            k = k - 0.5 * (ac[k + 1] - ac[k - 1]) / d
    return sr / k


def cpp_of_frame(f, sr, f0):
    """Cepstral peak prominence, quadratic-regression baseline (standard CPP)."""
    if f0 <= 0:
        return None
    w = f * hann(len(f))
    mag = np.abs(np.fft.rfft(w * 2.0 / len(w)))
    log = np.log(mag + 1e-9)
    cep = np.fft.irfft(log)[: len(log)]
    q_lo, q_hi = 0.7 * sr / f0, 1.9 * sr / f0
    q_lo = max(int(q_lo), 2)
    q_hi = min(int(q_hi), len(cep) - 2)
    if q_hi - q_lo < 4:
        return None
    peak = float(cep[q_lo:q_hi].max())
    pk = q_lo + int(np.argmax(cep[q_lo:q_hi]))
    x = np.arange(len(cep))
    fit = np.polyfit(x, cep, 2)
    return peak - float(np.polyval(fit, pk))


def band_energy_db(spec_bins, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return 10.0 * math.log10(float((spec_bins[m] ** 2).sum()) + 1e-12)


def flatness(spec, fr, lo, hi):
    m = (fr >= lo) & (fr < hi)
    p = spec[m] ** 2
    p = p[p > 1e-14]
    if len(p) < 8:
        return None
    geo = float(np.exp(np.log(p).mean()))
    ari = float(p.mean())
    return 10.0 * math.log10(geo / ari + 1e-12)


def analyze(path: Path):
    x, sr = read_wav(path)
    x = x - x.mean()
    if np.abs(x).max() < 1e-6:
        return {"file": path.name, "error": "silent"}
    x = x / np.abs(x).max()
    fr, hop = frames_of(x, sr, 0.040, 0.010)
    cpp, hnr, tilts, flats, f0s = [], [], [], [], []
    spec_bins, frq = [], None
    for f in fr:
        f0 = f0_of_frame(f, sr)
        if f0 <= 0:
            continue
        c = cpp_of_frame(f, sr, f0)
        if c is None:
            continue
        cpp.append(c)
        f0s.append(f0)
        w = f * hann(len(f))
        s = np.abs(np.fft.rfft(w * 2.0 / len(w)))
        if frq is None:
            frq = np.fft.rfftfreq(len(w), 1.0 / sr)
        spec_bins.append(s)
        lo = band_energy_db(s, frq, 3000, 8000) - band_energy_db(s, frq, 200, 3000)
        tilts.append(lo)
        fl = flatness(s, frq, 4000, 11500)
        if fl is not None:
            flats.append(fl)
    if not cpp:
        return {"file": path.name, "error": "no voiced frames"}
    spec = np.stack(spec_bins)
    # noise floor between harmonics, using the median F0 as the comb
    med_f0 = float(np.median(f0s))
    hop_hz = sr / len(fr[0])
    harm = np.zeros(len(frq), bool)
    h = med_f0
    while h < min(sr * 0.5, 11500.0):
        b = int(round(h / hop_hz))
        w = max(int(0.30 * med_f0 / hop_hz), 1)
        harm[max(b - w, 0):b + w + 1] = True
        h += med_f0
    use = (frq >= med_f0) & (frq < 11500.0)
    hh = harm & use
    ff = use & ~harm
    mean_spec = spec.mean(axis=0)
    hnr2 = 10.0 * math.log10(float((mean_spec[hh] ** 2).sum()) / (float((mean_spec[ff] ** 2).sum()) + 1e-12) + 1e-12)
    hb = ff & (frq >= 6000.0)
    hn2 = hh & (frq >= 6000.0)
    hf_noise = (10.0 * math.log10(float((mean_spec[hb] ** 2).mean()) + 1e-12)
                - 10.0 * math.log10(float((mean_spec[hn2] ** 2).mean()) + 1e-12)) if hb.any() and hn2.any() else None
    cents = 1200.0 * np.log2(np.array(f0s) / med_f0)
    return {
        "file": path.name,
        "seconds": round(len(x) / sr, 2),
        "voiced_frames": len(cpp),
        "f0_med_hz": round(med_f0, 1),
        "cpp_db": round(float(np.mean(cpp)), 2),
        "cpp_p10": round(float(np.percentile(cpp, 10)), 2),
        "hnr_db": round(float(hnr2), 2),
        "hf_tilt_db": round(float(np.mean(tilts)), 2),
        "hf_noise_db": round(float(hf_noise), 2) if hf_noise is not None else None,
        "flat4k_db": round(float(np.mean(flats)), 2) if flats else None,
        "f0_sd_cents": round(float(np.std(cents)), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = [analyze(Path(p)) for p in a.files]
    keys = ["file", "seconds", "voiced_frames", "f0_med_hz", "cpp_db", "cpp_p10", "hnr_db",
            "hf_tilt_db", "hf_noise_db", "flat4k_db", "f0_sd_cents"]
    print("  ".join(k.ljust(11) for k in keys))
    for r in rows:
        if "error" in r:
            print(f"{r['file']:<40} {r['error']}")
            continue
        print("  ".join(str(r.get(k, "-")).ljust(11) for k in keys))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
