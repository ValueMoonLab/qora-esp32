"""Are the machine-tail frames voiced or unvoiced?

If the bright release zone is mostly frames the model marks VOICED, the trim can be gated on voicing and
leave fricatives (unvoiced, legitimately bright) untouched - which is exactly why a global noise-branch
mute (variant B) sounded worse: it killed the fricatives instead of the tail.
"""
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
from debuzz import pitch_track, read_wav  # noqa: E402
from scipy.signal import stft  # noqa: E402

x, sr = read_wav(Path(sys.argv[1]))
hop, win = 240, 480
env = np.array([np.mean(x[i:i + win] ** 2) for i in range(0, len(x) - win, hop)])
edb = 10 * np.log10(env + 1e-20)
pk = edb.max()
t = np.arange(len(edb)) * hop / sr + win / (2 * sr)

starts, f0s, confs, _ = pitch_track(x, sr, 1024, 256)
ft = (np.asarray(starts, dtype=float) + 512) / sr
cframe = np.clip(np.interp(t, ft, np.asarray(confs, dtype=float)), 0.0, 1.0)
voiced = cframe > 0.5

tail = (edb > pk - 38) & (edb < pk - 16)
loud = edb > pk - 12
print(f"{sys.argv[1]}: {len(edb)} frames, tail {tail.sum()} ({tail.sum() * hop / sr:.2f} s), loud {loud.sum()}")
print(f"  tail frames voiced: {voiced[tail].sum()}/{tail.sum()} = {100 * voiced[tail].mean():.0f}%   (loud zone: {100 * voiced[loud].mean():.0f}%)")
q = (edb > pk - 24) & (edb < pk - 12)
print(f"  energy-carriers (-24..-12 dB): voiced {voiced[q].sum()}/{q.sum()} = {100 * voiced[q].mean():.0f}%")
# where is the >2 kHz energy that the tail metric counts, by voicing?
from scipy.signal import stft  # noqa: E402
f, tt, Z = stft(x, sr, nperseg=1024, noverlap=512)
P = np.abs(Z) ** 2
hi = P[(f >= 2000) & (f < 11000)].sum(axis=0)
hf_t = (np.arange(len(hi)) + 0.5) * 512 / sr
hv = np.interp(hf_t, t, voiced.astype(float))
tailh = np.interp(hf_t, t, tail.astype(float)) > 0.5
lf = P[(f >= 80) & (f < 800)].sum(axis=0)
print(f"  tail-zone HF(2-11k) energy on VOICED frames: {100 * (hi[tailh] * hv[tailh]).sum() / (hi[tailh].sum() + 1e-24):.0f}%")
print(f"  tail-zone share of all HF energy: {100 * hi[tailh].sum() / hi.sum():.0f}%  (of all LF energy: {100 * lf[tailh].sum() / lf.sum():.0f}%)")
