"""Pull tensors out of a TVQ1 container (out_zh/test0.bin) so the Python golden reference can be
measured with the same tools as the C engine's output.

    python tools/dump_golden.py out_zh/test0.bin              # list tensors
    python tools/dump_golden.py out_zh/test0.bin audio out_zh/golden.wav
"""
import struct
import sys
import wave
from pathlib import Path

import numpy as np

DT = {0: np.float32, 1: np.int8, 2: np.int32}


def entries(path: Path):
    blob = path.read_bytes()
    assert blob[:4] == b"TVQ1", "not a TVQ1 container"
    ver, count, _ = struct.unpack("<III", blob[4:16])
    out = {}
    for i in range(count):
        name, dtype, ndim, *shape, off, nbytes = struct.unpack("<64sII4III", blob[16 + 96 * i:112 + 96 * i])
        out[name.split(b"\0")[0].decode()] = (DT[dtype], shape[:ndim], off, nbytes)
    return blob, out


def get(path: Path, name: str):
    blob, table = entries(path)
    dtype, shape, off, nbytes = table[name]
    a = np.frombuffer(blob, dtype=dtype, count=nbytes // np.dtype(dtype).itemsize, offset=off)
    return a.reshape([s for s in shape if s != 1]) if len(shape) > 1 else a


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tv = Path(sys.argv[1])
    blob, table = entries(tv)
    if len(sys.argv) == 2:
        for name, (dtype, shape, off, nbytes) in table.items():
            print(f"{name:34s} {np.dtype(dtype).name:8s} {str(shape):18s} {nbytes:9d} B @ {off}")
        return 0
    name, dst = sys.argv[2], Path(sys.argv[3])
    a = get(tv, name).astype(np.float64).reshape(-1)
    peak = float(np.abs(a).max())
    scale = 32767.0 / peak if peak > 1.0 else 32767.0
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((np.clip(a * scale, -32767, 32767)).astype("<i2").tobytes())
    print(f"{name}: {a.shape[0]} samples = {a.shape[0] / 24000:.2f} s, peak {peak:.4f} -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
