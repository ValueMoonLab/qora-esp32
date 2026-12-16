"""Objective "electronic / buzzy voice" metrics, so 去电音 can be measured instead of argued.

Reported per file, over voiced frames only:
  cpp_db      cepstral peak prominence (dB). Standard voice-quality metric: real speech sits around
              4-8 dB; a stiff periodic-excitation vocoder scores low. Higher = less robotic.
  hnr_db      harmonic ridge energy vs the noise floor measured between harmonics (dB). Broadband
              noise injected between harmonics - the metallic hiss - lowers this.
  hf_noise_db dB(6-11.5 kHz, between harmonics) minus dB(6-11.5 kHz, at harmonics): the buzz band.
              Less negative = relatively more inter-harmonic noise up top.
  hf_tilt_db  dB(3-8 kHz) - dB(0.2-3 kHz). Electronic voices are typically too bright / too flat.
  flat4k_db   spectral flatness of 4-11.5 kHz. Very negative = tonal, near 0 = hiss.
  f0_sd_cents F0 standard deviation across voiced frames. ~0 = dead drone; real short sentences
              sit at 150-400 cents.

Frame lengths are deliberate: F0 comes from a 40 ms window, spectral comb measures from an 80 ms
window. A 40 ms window at 24 kHz has a ~100 Hz main lobe, which is wider than half the harmonic
spacing of a 150 Hz voice, so the "noise floor" would be pure harmonic leakage and every number
would be meaningless.

    python tools/buzz_quality.py a.wav b.wav ... [--json out.json]
"""
import argparse
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

FMIN, FMAX = 70.0, 450.0
BUZZ_LO, BUZZ_HI = 6000.0, 11500.0


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        n, sr, frames = w.getnchannels(), w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(frames), dtype="<i2")
    if n > 1:
        data = data.reshape(-1, n).mean(axis=1)
    return data.astype(np.float64) / 32768.0, sr


def hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def frame_signal(x, sr, win_s, hop_s):
    win, hop = int(round(win_s * sr)), int(round(hop_s * sr))
    if len(x) < win:
        return np.zeros((0, win)), win, hop
    return np.stack([x[p:p + win] for p in range(0, len(x) - win + 1, hop)]), win, hop


def f0_of_frame(f, sr):
    """Autocorrelation F0 with parabolic peak interpolation; 0.0 when the frame is not voiced."""
    f = f - f.mean()
    if float(np.dot(f, f)) <= 1e-9:
        return 0.0
    n = len(f)
    ac = np.fft.irfft(np.abs(np.fft.rfft(f, 2 * n)) ** 2)[:n]
    lo, hi = max(int(sr / FMAX), 1), min(int(sr / FMIN), n - 2)
    if hi - lo < 3 or ac[0] <= 0:
        return 0.0
    k = int(np.argmax(ac[lo:hi])) + lo
    if ac[k] / ac[0] < 0.30:
        return 0.0
    d = ac[k - 1] - 2 * ac[k] + ac[k + 1]
    if abs(d) > 1e-12:
        k -= 0.5 * (ac[k + 1] - ac[k - 1]) / d
    return sr / k


def cpp_of_frame(f, sr, f0, win):
    """Cepstral peak prominence: log-spectrum -> inverse FFT -> peak over a fitted baseline."""
    nfft = int(2 ** math.ceil(math.log2(win)))
    mag = np.abs(np.fft.rfft(f * hann(win) * 2.0 / win, nfft)) + 1e-9
    cep = np.fft.irfft(np.log(mag))[:len(mag)]
    q = sr / f0
    lo, hi = max(int(round(q / 1.5)), 2), min(int(round(q * 1.5)), len(cep) - 3)
    if hi - lo < 4:
        return None
    x = np.arange(len(cep))
    keep = (x < lo) | (x > hi)
    if keep.sum() < 10:
        return None
    fit = np.polyfit(x[keep], cep[keep], 2)
    return float(cep[lo:hi + 1].max() - np.polyval(fit, lo + int(np.argmax(cep[lo:hi + 1])))) * 8.685896


def band_db(p, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return 10.0 * math.log10(float(p[m].sum()) + 1e-15)


def comb(f0, freqs, bin_hz, fmax_hz, peak_bins=2.5, floor_bins=4.0):
    """Harmonic bins (peak + Hann main lobe) and the between-harmonic bins that are off the skirts."""
    kmax = int(fmax_hz / f0)
    centres = (np.arange(1, kmax + 1) * f0)[:, None]
    d = np.abs(freqs[None, :] / bin_hz - centres / bin_hz)      # bin distance to each harmonic
    if d.size == 0:
        return np.zeros(len(freqs), bool), np.zeros(len(freqs), bool)
    nearest = d.min(axis=0)
    return nearest <= peak_bins, nearest >= floor_bins


def ps_hnr_bands(x, sr, f0, centre, nper, fmax=11500.0):
    """Pitch-synchronous harmonic/noise separation, done on a period-warped time axis.

    Every glottal period is resampled to L samples, so a harmonic of order n lands exactly on
    spectrum bin n*nper regardless of F0 or of pitch glide - the failure that makes a fixed FFT comb
    read a clean but moving voice as noisy. Segments are circularly aligned to their mean before
    averaging, otherwise a quarter-sample onset jitter also fakes aperiodicity.

    L sets the top representable harmonic order (warped Nyquist = L/2), so it must be at least
    2*fmax/f0 or the high bands silently read an empty bin range."""
    P = sr / f0
    L = int(2 ** math.ceil(math.log2(2.0 * fmax / f0 + 2.0)))
    L = min(max(L, 64), 1024)
    t0 = centre - (nper * P) / 2.0
    if t0 < 1.0 or t0 + nper * P > len(x) - 2.0:
        return None
    grid = np.arange(len(x), dtype=np.float64)
    frac = np.arange(L) / (L - 1.0)
    segs = np.stack([np.interp(t0 + (k + frac) * P, grid, x, left=0.0, right=0.0) for k in range(nper)])
    for _ in range(2):                                   # align each period to the running average
        ref = segs.mean(axis=0)
        best = np.arange(-L // 4, L // 4 + 1)
        segs = np.stack([np.roll(s, best[int(np.argmax([np.dot(np.roll(s, b), ref) for b in best]))])
                         for s in segs])
    h = segs.mean(axis=0)
    if float((h ** 2).sum()) < 1e-12:
        return None
    harm = np.tile(h, nper)
    noise = (segs - h).reshape(-1)
    XH = np.abs(np.fft.rfft(harm)) ** 2
    XN = np.abs(np.fft.rfft(noise)) ** 2
    ntop = L // 2 - 1                                    # highest harmonic the warp can hold

    def ratio(n1, n2):
        n1, n2 = max(n1, 1), min(n2, ntop)
        if n2 < n1:
            return None
        eh = float(XH[n1 * nper:(n2 + 1) * nper].sum())
        en = float(XN[n1 * nper:(n2 + 1) * nper].sum())
        if eh < 1e-18 and en < 1e-18:
            return None
        return 10.0 * math.log10((eh + 1e-15) / (en + 1e-15))

    out = {"hnr_db": ratio(1, ntop)}
    for name, lo, hi in (("hn_1_4", 1500.0, 4000.0), ("hn_4_8", 4000.0, 8000.0),
                         ("hn_8_12", 8000.0, 11500.0)):
        out[name] = ratio(math.ceil(lo / f0), math.floor(hi / f0))
    return out


def analyze(path: Path):
    x, sr = read_wav(path)
    x = x - x.mean()
    if np.abs(x).max() < 1e-6:
        return {"file": path.name, "error": "silent"}
    x = x / np.abs(x).max()
    f30, w30, hop30 = frame_signal(x, sr, 0.030, 0.010)      # pitch: short, so the period is local
    f45, w45, _ = frame_signal(x, sr, 0.045, 0.010)          # spectrum: long enough for quefrency
    if len(f30) == 0 or len(f45) == 0:
        return {"file": path.name, "error": "too short"}
    n = min(len(f30), len(f45))
    freqs = np.fft.rfftfreq(w45, 1.0 / sr)

    cpp, f0s, tilts, flats = [], [], [], []
    bands = {"hnr_db": [], "hn_1_4": [], "hn_4_8": [], "hn_8_12": []}
    for i in range(n):
        f0 = f0_of_frame(f30[i], sr)
        if f0 <= 0 or f0 < FMIN or f0 > FMAX:
            continue
        c = cpp_of_frame(f45[i], sr, f0, w45)
        if c is None:
            continue
        mag = np.abs(np.fft.rfft(f45[i] * hann(w45) * 2.0 / w45)) + 1e-9
        p = mag ** 2
        cpp.append(c)
        f0s.append(f0)
        tilts.append(band_db(p, freqs, 3000, 8000) - band_db(p, freqs, 200, 3000))
        m = (freqs >= 4000) & (freqs < 11500)
        q = p[m]
        q = q[q > 1e-18]
        if len(q) > 8:
            flats.append(10.0 * math.log10(float(np.exp(np.log(q).mean()) / float(q.mean())) + 1e-15))
        vals = ps_hnr_bands(x, sr, f0, i * hop30 + w30 // 2, 3)
        if vals is None:
            continue
        for k, v in vals.items():
            if v is not None:
                bands[k].append(v)
    if not cpp:
        return {"file": path.name, "error": "no voiced frames"}
    med = float(np.median(f0s))
    cents = 1200.0 * np.log2(np.array(f0s) / med)
    out = {
        "file": path.name,
        "seconds": round(len(x) / sr, 2),
        "voiced": len(cpp),
        "f0_hz": round(med, 1),
        "cpp_db": round(float(np.mean(cpp)), 2),
        "cpp_p10": round(float(np.percentile(cpp, 10)), 2),
        "hf_tilt_db": round(float(np.mean(tilts)), 2),
        "flat4k_db": round(float(np.mean(flats)), 2) if flats else None,
        "f0_sd_cents": round(float(np.std(cents)), 1),
    }
    for name in ("hnr_db", "hn_1_4", "hn_4_8", "hn_8_12"):
        out[name] = round(float(np.median(bands[name])), 2) if bands[name] else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = [analyze(Path(p)) for p in a.files]
    keys = ["file", "seconds", "voiced", "f0_hz", "cpp_db", "hnr_db", "hn_1_4", "hn_4_8",
            "hn_8_12", "hf_tilt_db", "flat4k_db", "f0_sd_cents"]
    print("  ".join(k.ljust(12) for k in keys))
    for r in rows:
        if "error" in r:
            print(f"{r['file']:<42} {r['error']}")
            continue
        print("  ".join(str(r.get(k, "-")).ljust(12) for k in keys))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
