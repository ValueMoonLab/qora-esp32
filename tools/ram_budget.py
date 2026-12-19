#!/usr/bin/env python3
"""Exact RAM that the ESP32-S3 backend holds *forever* after tv_model_init, derived from the real
container + the real allocation code (tv_kernels_s3.c:73/77/78, tv.c:98):

  scale   : nblocks*16 float   per linear
  raw_pre : chunks*nblocks*64  per linear that has a .pre entry
  pre     : chunks*nblocks*16 int32   idem
  bias    : N float            per linear

All of it is either a copy of flash-resident data (pre/ws/b) or a value the exporter could bake into
the container, so it is a candidate to move out of RAM entirely.
"""
import struct, math

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qora_paths

BIN = qora_paths.tvoca_bin()
d = BIN.read_bytes()
assert d[:4] == b"TVQ1", d[:4]
ver, count = struct.unpack_from("<II", d, 4)
ESZ = 64 + 8 * 4
ents = {}
for i in range(count):
    off = 12 + i * ESZ
    name = d[off:off + 64].split(b"\0")[0].decode()
    dtype, ndim, shp, o, nb = struct.unpack_from("<II4II", d, off + 64)
    ents[name] = dict(dtype=dtype, shape=[shp], off=o, nbytes=nb)

def shp(name):
    e = ents[name]
    dtype, ndim, s0, s1, s2, s3, o, nb = struct.unpack_from("<II4II", d, 12 + list(ents).index(name) * ESZ + 64)
    return [x for x in (s0, s1, s2, s3) if x], nb

# find every linear by its .wq entry; N comes from the paired .ws length, K from wq shape
tot = dict(scale=0, raw_pre=0, pre=0, bias=0)
rows = []
for name in sorted(ents):
    if not name.endswith(".wq"):
        continue
    base = name[:-3]
    wsname, prename = base + ".ws", base + ".pre"
    if wsname not in ents:
        continue
    wshape, wbytes = shp(name)
    N = ents[wsname]["nbytes"] // 4
    K = wshape[1] if len(wshape) > 1 else (wbytes // max(N, 1))
    nblocks = (N + 15) // 16
    chunks = 1
    if prename in ents:
        pshape, pbytes = shp(prename)
        chunks = pbytes // 4 // N
    tot["scale"] += nblocks * 16 * 4
    tot["bias"] += N * 4
    if chunks > 1:
        tot["raw_pre"] += chunks * nblocks * 64
        tot["pre"] += chunks * nblocks * 16 * 4
    rows.append((base, N, K, chunks, wbytes))

print("%-34s %5s %5s %6s %9s" % ("linear", "N", "K", "chunks", "wq B"))
for base, N, K, chunks, wbytes in rows:
    print("%-34s %5d %5d %6d %9d" % (base, N, K, chunks, wbytes))

print()
for k in ("scale", "raw_pre", "pre", "bias"):
    print("%-8s %8d B" % (k, tot[k]))
resident = sum(tot.values())
print("%-8s %8d B  <- held for the whole run, all of it flash-derivable" % ("TOTAL", resident))

flash_weights = ents  # sanity: container size vs weights
import os
print("\ncontainer %.2f MB; model partition 4,849,664 B; internal free at run() 244,616 B" %
      (os.path.getsize(BIN) / 1048576.0))

# tile scratch, from the real xmalloc list in tv.c:380-394 (TV_C=192, HEADS=4, HEAD_DIM=48, FF=640)
C, H, HD, FF, PRED = 192, 4, 48, 640, 128
def tile_bytes(T):
    return (T*(C+3*C+4*HD+C)*4 + T*C*4 + T*H*HD + T*FF + T*C + T*C*4 + T*PRED*4)*1 + T*4*2*4
for T in (64, 16, 8, 4):
    print("TV_TILE=%2d -> tile scratch ~%7d B" % (T, tile_bytes(T)))
