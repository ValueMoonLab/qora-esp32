"""qora-voca-zh (Mandarin) -> ESP32-S3 int8 container, Chinese test vectors, W8A8 penalty report.

    python tools/export_zh.py [--checkpoint PATH] [--output out_zh] [--no-wav]

Writes  out_zh/tvoca.bin      TVQ1 container the engine loads (int8 weights + f32 extras + scales)
        out_zh/scales.json    calibrated activation maxima
        out_zh/test0.bin      full golden dump of one utterance (bit-exact target for the C engine)
        out_zh/test0_dev.bin  only what the board needs from the flash partition
        out_zh/{fp32,w8a8}.wav listening A/B, all sentences, all voices

Only three things differ from the English export tools: the front end (pypinyin -> 45 POLYGLOT
tokens, tone carried by the parallel `stress` channel with 6 levels), three voices instead of two,
and Chinese calibration sentences. Everything numeric is tools/tvq.py, the engine spec.
"""
import argparse, copy, json, math, sys, wave
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qora_paths                                            # noqa: E402
sys.path.insert(0, str(qora_paths.zh_src()))
ZH_REPO = qora_paths.ZH_REPO
from tiny_voca.infer import load_model, limit_peak          # noqa: E402
from tiny_voca import zh_text                                # noqa: E402
from tvq import Golden, weight_int8, conv_as_matrix          # noqa: E402

PROJECT_CHUNKS = 2
DTYPES = {np.float32: 0, np.int8: 1, np.int32: 2}

# Test sentences (also used for the on-device test vector) and the disjoint calibration set.
SENTENCES = [
    "小声一点，隔壁房间的人在睡觉。",
    "今天的风很大，路上的行人都把衣服裹紧了。",
    "这本书我读了两遍，每一次都有新的体会。",
]
CALIBRATION = [
    "你好，这是一台会说话的小设备。",
    "天气预报说明天有雨，记得带伞。",
    "请在一楼大厅等候，不要使用电梯。",
    "他的手机放在桌子上，屏幕还亮着。",
    "山重水复疑无路，柳暗花明又一村。",
    "妈妈煮了一碗热汤，味道非常好。",
    "几点开会？三点和四点都可以。",
    "这台机器只需要两节电池。",
    "窗户开着，风把书吹到了地上。",
    "我们一起去火车站，然后坐地铁回家。",
    "不要碰那个杯子，它很烫。",
    "老师讲的是古代的故事，学生听得入了迷。",
]


# ------------------------------------------------------------------ TVQ1 container
def write_container(path, tensors):
    names = list(tensors)
    header = 16 + 96 * len(names)
    offset = (header + 15) & ~15
    entries, blobs = [], []
    for name in names:
        a = np.ascontiguousarray(tensors[name])
        if a.dtype.type not in DTYPES:
            raise TypeError(f"{name}: unsupported dtype {a.dtype}")
        if len(name) >= 64 or a.ndim > 4:
            raise ValueError(name)
        shape = list(a.shape) + [1] * (4 - a.ndim)
        entries.append(struct.pack("<64sII4III", name.encode(), DTYPES[a.dtype.type], a.ndim, *shape, offset, a.nbytes))
        blobs.append((offset, a.tobytes()))
        offset = (offset + a.nbytes + 15) & ~15
    with open(path, "wb") as f:
        f.write(b"TVQ1" + struct.pack("<III", 1, len(names), 0))
        f.write(b"".join(entries))
        for off, blob in blobs:
            f.write(b"\0" * (off - f.tell()))
            f.write(blob)
    return offset


import struct                                                   # noqa: E402  (kept next to its user)


def tile16(q):
    """[N, K] int8 -> [Npad/16, K, 16] with zero padding of the output channels."""
    n, k = q.shape
    npad = (n + 15) // 16 * 16
    padded = np.zeros((npad, k), np.int8)
    padded[:n] = q
    return np.ascontiguousarray(padded.reshape(npad // 16, 16, k).transpose(0, 2, 1))


def project_preload(wq, mean_code, chunks):
    """Centre the expected running sum of each K chunk around zero."""
    n, k = wq.shape
    size = k // chunks
    out = np.zeros((chunks, n), np.int32)
    for c in range(chunks):
        w = wq[:, c * size:(c + 1) * size].astype(np.float64)
        expected = np.concatenate((np.zeros((n, 1)), np.cumsum(w * mean_code[None, c * size:(c + 1) * size], 1)), 1)
        out[c] = np.round(-0.5 * (expected.max(1) + expected.min(1)))
    return out


# ------------------------------------------------------------------ metrics (as quant_eval.py)
def log_mel(audio, sample_rate=24000):
    spec = torch.stft(audio, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs() ** 2
    freqs = torch.linspace(0, sample_rate / 2, spec.shape[0])
    mel = 2595 * torch.log10(1 + freqs / 700)
    edges = torch.linspace(0, float(mel[-1]), 82)
    bank = torch.clamp(torch.minimum((mel[None] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                                     (edges[2:, None] - mel[None]) / (edges[2:, None] - edges[1:-1, None])), min=0)
    return 10 * torch.log10(bank @ spec + 1e-8)


def compare(ref, test):
    ma, mb = log_mel(ref["audio"]), log_mel(test["audio"])
    loud = ma.max(0).values > ma.max() - 60
    mel_db = float((ma - mb).abs()[:, loud].mean())
    pa, pb = ref["prosody"], test["prosody"]
    voiced = (pa[:, 1] > 0) & (pb[:, 1] > 0)
    cents = float(((pa[voiced, 0] - pb[voiced, 0]) * 1200 / math.log(2)).pow(2).mean().sqrt())
    flips = float(((pa[:, 1] > 0) != (pb[:, 1] > 0)).float().mean())
    return mel_db, cents, flips


def run_model(model, p, voice, seed=0):
    """fp32 reference: the PyTorch model itself."""
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    speaker = torch.tensor([voice])
    with torch.inference_mode():
        audio, lengths, info = model.synthesize(tokens, stress, torch.tensor([len(p)]), speaker, 1.0, 0.0, seed, 1.0)
    return {"audio": audio[0, : int(lengths[0])], "durations": info["durations"].reshape(-1),
            "prosody": info["prosody"][0]}


def run_golden(g, p, voice, durations=None, seed=0):
    with torch.inference_mode():
        return g.synthesize(list(p.ids), list(p.stress), voice, seed=seed, durations=durations, dump=True)


def calibrate(g, utterances, voices):
    """Golden.calibrate, but over every released voice."""
    g.scales, g.observed = None, {}
    with torch.inference_mode():
        for p in utterances:
            for v in voices:
                g.synthesize(list(p.ids), list(p.stress), v)
    g.scales = {k: float(torch.tensor(v, dtype=torch.float32)) for k, v in g.observed.items()}
    return g.scales


def write_wav(path, clips, sample_rate=24000):
    audio = torch.cat(clips)
    pcm = (limit_peak(audio).clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sample_rate); f.writeframes(pcm)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ZH_REPO / "release" / "qora-voca-zh.pt"))
    ap.add_argument("--output", default=str(qora_paths.OUT_ZH))
    ap.add_argument("--test-sentence", type=int, default=0)
    ap.add_argument("--test-voice", type=int, default=0)
    ap.add_argument("--no-wav", action="store_true")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint, check_frontend=False)
    cfg = model.config
    voices = list(range(len(cfg.speakers)))
    print(f"checkpoint: {args.checkpoint}")
    print(f"voices {cfg.speakers}  vocab {cfg.vocab_size}  stress levels {cfg.stress_levels}  "
          f"layers {cfg.encoder_layers}+{cfg.prosody_layers}+{cfg.acoustic_layers} x {cfg.channels}ch  hop {cfg.hop}")

    tokens = [zh_text.phonemize(s) for s in SENTENCES]
    calibration = [zh_text.phonemize(s) for s in CALIBRATION]
    for p in tokens + calibration:
        assert max(p.ids) < cfg.vocab_size and max(p.stress) < cfg.stress_levels, "front end outside the model inventory"
    print(f"calibration: {len(calibration)} sentences, {sum(len(p) for p in calibration)} tokens; "
          f"test: {[len(p) for p in tokens]} tokens")

    reference = {(i, v): run_model(model, p, v) for i, p in enumerate(tokens) for v in voices}

    # 1) does the re-implementation agree with PyTorch in float?  (must be ~0)
    gf = Golden(model, quantize_weights=False)
    calibrate(gf, calibration, voices)
    scores = [compare(reference[i, v], run_golden(gf, p, v, reference[i, v]["durations"]))
              for i, p in enumerate(tokens) for v in voices]
    print(f"\n{'variant':12s} {'mel L1 dB':>10s} {'F0 cents':>9s} {'voicing':>8s} {'dur same':>9s}")
    def show(name, scores, same, total):
        mel, cents, flips = (sum(s[k] for s in scores) / len(scores) for k in range(3))
        print(f"{name:12s} {mel:10.2f} {cents:9.1f} {flips:8.2%} {same / total:9.1%}")
    same = sum(int((run_golden(gf, p, v, reference[i, v]['durations'])['durations'] == reference[i, v]['durations']).sum())
               for i, p in enumerate(tokens) for v in voices)
    show("golden-fp", scores, same, sum(r["durations"].numel() for r in reference.values()))

    # 2) the engine spec: int8 weights + calibrated static int8 activations
    g8 = Golden(model)
    calibrate(g8, calibration, voices)
    g8.save_scales(out / "scales.json")
    scores, same, total = [], 0, 0
    clips32, clips8 = [], []
    gap = torch.zeros(int(0.5 * 24000))
    for i, p in enumerate(tokens):
        for v in voices:
            ref = reference[i, v]
            free = run_golden(g8, p, v)
            forced = run_golden(g8, p, v, ref["durations"])
            scores.append(compare(ref, forced))
            same += int((free["durations"] == ref["durations"]).sum()); total += ref["durations"].numel()
            if not args.no_wav:
                clips32 += [limit_peak(ref["audio"]), gap]
                clips8 += [free["audio"], gap]
    show("golden-w8a8", scores, same, total)
    if not args.no_wav:
        write_wav(out / "fp32.wav", clips32)
        write_wav(out / "w8a8.wav", clips8)
        print(f"wav: {out / 'fp32.wav'} (reference) vs {out / 'w8a8.wav'} (int8 engine), "
              f"{' then '.join(cfg.speakers)} per sentence")

    # 3) the container itself
    sums, counts = {}, {}
    with torch.inference_mode():
        for p in calibration:
            for v in voices:
                g8.synthesize(list(p.ids), list(p.stress), v, dump=True)
                for name, codes in g8.dump.items():
                    if name.endswith(".gelu") and codes.dtype == torch.int8:
                        key = name[:-len(".gelu")] + ".project"
                        sums[key] = sums.get(key, 0) + codes.double().sum(0).numpy()
                        counts[key] = counts.get(key, 0) + codes.shape[0]

    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    tensors = {}
    for base in g8.w:
        w = model.state_dict()[base + ".weight"]
        matrix = conv_as_matrix(w) if w.ndim == 3 else w
        q, scale = weight_int8(matrix)
        q = q.numpy().astype(np.int8)
        if q.shape[1] % 32:
            raise ValueError(f"{base}: K={q.shape[1]} is not a multiple of 32")
        tensors[base + ".wq"] = tile16(q)
        tensors[base + ".ws"] = scale.numpy().astype(np.float32)
        tensors[base + ".b"] = sd[base + ".bias"]
        if base.endswith(".project"):
            tensors[base + ".pre"] = project_preload(q, sums[base] / counts[base], PROJECT_CHUNKS)
    for name, value in g8.scales.items():
        tensors[name + ".max"] = np.array([value], np.float32)
    # Inventory layout the engine cannot infer from tensor shapes: phones start at
    # first_phone, vowels are the contiguous suffix from first_vowel (see engine/tv.h).
    first_phone = min(zh_text.SYMBOL_TO_ID[s] for s in zh_text.PHONES)
    first_vowel = min(zh_text.SYMBOL_TO_ID[s] for s in zh_text.VOWEL_SET)
    tensors["vocab.meta"] = np.array([first_phone, first_vowel], np.int32)
    print(f"vocab.meta: first_phone {first_phone}, first_vowel {first_vowel}, vocab {cfg.vocab_size}, voices {len(cfg.speakers)}, stress {cfg.stress_levels}")
    for name, value in sd.items():
        base = name.rsplit(".", 1)[0]
        if base in g8.w and name.endswith((".weight", ".bias")):
            continue
        tensors[name] = value.astype(np.float32)
    # Optional voice-name table the console uses for `voice <name>` (main.c reads this tensor
    # when present, else falls back to F2/M2/M3). i8 [num_voices][8]: ASCII, NUL-padded.
    names = np.zeros((len(cfg.speakers), 8), dtype=np.int8)
    for i, sp in enumerate(cfg.speakers):
        if not isinstance(sp, str):
            raise ValueError(f"cfg.speakers[{i}] is not a string: {sp!r}")
        try:
            raw = sp.encode("ascii")
        except UnicodeEncodeError as e:
            raise ValueError(f"cfg.speakers[{i}] is not ASCII: {sp!r}") from e
        if len(raw) > 7:
            raise ValueError(f"cfg.speakers[{i}] = {sp!r} exceeds 7 bytes (voice.names holds 7 + NUL)")
        names[i, :len(raw)] = np.frombuffer(raw, dtype=np.int8)
    tensors["voice.names"] = names
    size = write_container(out / "tvoca.bin", tensors)
    int8_bytes = sum(v.nbytes for k, v in tensors.items() if k.endswith(".wq"))
    print(f"\ntvoca.bin: {size / 1e6:.2f} MB ({int8_bytes / 1e6:.2f} MB int8 weights, {len(tensors)} tensors)")

    # 4) test vector for the board (golden int8 dump of one utterance)
    p = tokens[args.test_sentence]
    with torch.inference_mode():
        result = g8.synthesize(list(p.ids), list(p.stress), args.test_voice, seed=0, dump=True)
    dump = g8.dump
    test = {"ids": np.array(p.ids, np.int32), "stress": np.array(p.stress, np.int32),
            "voice": np.array([args.test_voice], np.int32), "noise": dump["noise"].numpy(),
            "durations": dump["durations"].numpy().astype(np.int32), "audio": result["audio"].numpy()}
    for name, value in dump.items():
        if name in test or name.endswith(".float") and not name.startswith("encoder.blocks.0"):
            continue
        v = value.detach().numpy()
        test[name] = v.astype(np.int8 if v.dtype == np.int8 else np.int32 if v.dtype.kind in "iu" else np.float32)
    size = write_container(out / "test0.bin", test)
    write_container(out / "test0_dev.bin", {k: test[k] for k in ("ids", "stress", "voice", "noise", "durations")})
    print(f"test0.bin: {size / 1e6:.2f} MB, {len(p)} tokens, {int(result['durations'].sum())} frames "
          f"({result['durations'].sum() * cfg.hop / cfg.sample_rate:.2f} s), voice {cfg.speakers[args.test_voice]}: "
          f"{SENTENCES[args.test_sentence]!r}")
    frames = int(result["durations"].sum())
    print(f"PSRAM note: the engine budgets ~2.7 kB/frame + 0.7 MB fixed -> 8 MB boards fit "
          f"~{int((8 * 1024 * 1024 - 0.7e6) / 2765)} frames; this model allows max_frames {cfg.max_frames}.")


if __name__ == "__main__":
    main()
