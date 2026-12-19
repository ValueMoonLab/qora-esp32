"""Compare the C engine's output (host.wav) with the Python golden (w8a8.wav) and the fp32 model.

Same metrics as tools/export_zh.py: log-mel L1 (dB), F0 error (cents), voicing flips.
"""
import sys, math, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qora_paths
import numpy as np, soundfile as sf, torch

out = qora_paths.OUT_ZH
def load(name):
    path = out / name
    if not path.is_file():
        raise SystemExit(f"missing {path} - run tools/export_zh.py first")
    x, sr = sf.read(str(path), dtype="float32")
    assert sr == 24000, sr
    return x

def log_mel(audio, rate=24000):
    spec = torch.stft(torch.from_numpy(audio), 1024, 256, window=torch.hann_window(1024), return_complex=True).abs() ** 2
    freqs = torch.linspace(0, rate / 2, spec.shape[0])
    mel = 2595 * torch.log10(1 + freqs / 700)
    edges = torch.linspace(0, float(mel[-1]), 82)
    bank = torch.clamp(torch.minimum((mel[None] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                                     (edges[2:, None] - mel[None]) / (edges[2:, None] - edges[1:-1, None])), min=0)
    return 10 * torch.log10(bank @ spec + 1e-8)

def prosody(audio):
    """Cheap f0/voicing track: autocorrelation per 10 ms, same as the probes."""
    hop, win = 240, 720
    f0, voiced = [], []
    for s in range(0, len(audio) - win, hop):
        seg = audio[s:s + win] - audio[s:s + win].mean()
        e = float((seg ** 2).sum())
        if e < 1e-4:
            f0.append(0.0); voiced.append(False); continue
        ac = np.correlate(seg, seg, "full")[win - 1:]
        lag = int(np.argmax(ac[60:600])) + 60
        r = float(ac[lag] / (ac[0] + 1e-9))
        f = 24000.0 / lag if r > 0.45 else 0.0
        f0.append(f); voiced.append(f > 0)
    return np.array(f0), np.array(voiced)

def metrics(a, b, label):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ma, mb = log_mel(a), log_mel(b)
    loud = ma.max(0).values > ma.max() - 60
    mel_db = float((ma - mb).abs()[:, loud].mean())
    fa, va = prosody(a); fb, vb = prosody(b)
    m = min(len(fa), len(fb)); both = va[:m] & vb[:m]
    cents = float(np.sqrt(np.mean((1200 * np.log2(fa[:m][both] / fb[:m][both])) ** 2))) if both.any() else float("nan")
    flips = float(np.mean(va[:m] != vb[:m]))
    corr = float(np.corrcoef(a, b)[0, 1])
    rms = float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(a ** 2)) + 1e-9))
    print(f"{label:34s} melL1 {mel_db:5.2f} dB  f0 {cents:5.1f} cents  voicing {flips:5.1%}  "
          f"corr {corr:6.4f}  relRMS {rms:5.1%}")

host = load("host.wav")
w8a8 = load("w8a8.wav")[:len(host)]        # first clip = sentence 0, voice F2 (the test vector)
fp32 = load("fp32.wav")[:len(host)]
voc = load("host_voc.wav")[:len(host)]
print(f"host.wav {len(host)} samples = {len(host)/24000:.2f} s\n")
metrics(host, w8a8, "C engine  vs  python golden w8a8")
metrics(host, fp32, "C engine  vs  fp32 model")
metrics(voc,  w8a8, "C vocoder-only  vs  golden w8a8")
metrics(fp32, w8a8, "fp32 model  vs  python golden w8a8")
