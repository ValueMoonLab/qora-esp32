"""Is the machine tail too HARMONIC (rather than too loud in HF)?

Every attenuation fix muffled the voice, which is what you expect if the defect is not the amount of
high-frequency energy but its *character*: a real release loses periodicity (the folds go breathy, HF
becomes noise), while a source-filter vocoder keeps pushing pulse harmonics through a bright envelope.
If that is the story, the tail of A should be measurably MORE harmonic than the tail of a real
recording at the same level, while the body is comparable - and the right operation is then to swap
periodic HF for aperiodic HF (energy preserved, nothing muffled), not to turn HF down.

Per frame: comb energy at n*f0 vs the rest, restricted to 4-11 kHz, reported in the release zone
(frames 16..38 dB below the utterance peak) and in the body.
Usage: python tools/tail_harmonic.py a.wav b.wav ...
"""
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
from debuzz import pitch_track, read_wav  # noqa: E402
from scipy.signal import stft  # noqa: E402

HOP, WIN = 240, 480
LO, HI = 4000.0, 11000.0


def analyse(path):
    x, sr = read_wav(Path(path))
    env = np.array([np.mean(x[i:i + WIN] ** 2) for i in range(0, len(x) - WIN, HOP)])
    edb = 10 * np.log10(env + 1e-20)
    pk = edb.max()
    t = (np.arange(len(edb)) * HOP + WIN / 2) / sr
    starts, f0s, confs, _ = pitch_track(x, sr, 1024, 256)
    ft = (np.asarray(starts, dtype=float) + 512) / sr
    f0 = np.interp(t, ft, np.asarray(f0s, dtype=float))
    cf = np.interp(t, ft, np.asarray(confs, dtype=float))

    f, tt, Z = stft(x, sr, nperseg=2048, noverlap=1024)
    P = np.abs(Z) ** 2
    bin_hz = f[1] - f[0]
    band = (f >= LO) & (f <= HI)
    rows = np.where(band)[0]
    th = tt
    cfh = np.interp(th, t, cf)
    f0h = np.interp(th, t, f0)
    e_t = P[band].sum(axis=0)

    def hn(mask):
        on = off = 0.0
        for j in np.where(mask & (cfh > 0.5) & (f0h > 60))[0]:
            tj = th[j]
            if tj >= t[-1] or tj < t[0]:
                continue
            f0j = f0h[j]
            if f0j <= 0:
                continue
            ks = np.round(np.arange(int(np.ceil(LO / f0j)), int(HI / f0j)) * f0j / bin_hz).astype(int)
            ks = ks[(ks >= rows[0] - 1) & (ks <= rows[-1] + 1)]
            if len(ks) == 0:
                continue
            col = P[:, j]
            tot = col[rows].sum()
            hit = 0.0
            for k in ks:
                w = col[max(k - 1, 0):k + 2].sum()          # +-1 bin tolerance = 46 Hz at 2048
                hit += min(w, col[k] * 2.0 + 1e-24)
            on += hit
            off += max(tot - hit, 0.0)
        return 10 * np.log10((on + 1e-24) / (off + 1e-24)), int((mask & (cfh > 0.5) & (f0h > 60)).sum())

    tail = (edb > pk - 38) & (edb < pk - 16)
    body = edb > pk - 12
    if int(np.interp(th, t, (body & (cf > 0.5)).astype(float)).sum()) == 0:
        print(f"   [diag] env grid n={len(t)} t={t[0]:.2f}..{t[-1]:.2f}s peak {pk:.1f} dB; "
              f"stft grid n={len(th)} th={th[0]:.2f}..{th[-1]:.2f}s; "
              f"cf>0.5 on env grid {int((cf > 0.5).sum())} of {len(cf)}, on stft grid {int((cfh > 0.5).sum())}; "
              f"f0h>60 {int((f0h > 60).sum())}; body/tail {int(body.sum())}/{int(tail.sum())}")
    ht, nt = hn(np.interp(th, t, tail.astype(float)) > 0.5)
    hb, nb = hn(np.interp(th, t, body.astype(float)) > 0.5)
    tl = 10 * np.log10(e_t[np.interp(th, t, tail.astype(float)) > 0.5].sum() + 1e-24)
    tb = 10 * np.log10(e_t[np.interp(th, t, body.astype(float)) > 0.5].sum() + 1e-24)
    peak = tb
    print(f"{Path(path).name:26s} tail 4-11k {tl - peak:+6.1f} dB rel.body   comb/noise  tail {ht:+5.1f} dB ({nt} fr)   body {hb:+5.1f} dB ({nb} fr)   tail-body {ht - hb:+5.1f}")


for p in sys.argv[1:]:
    analyse(p)
