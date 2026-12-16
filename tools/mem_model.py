#!/usr/bin/env python3
"""Exact memory model of the deployed engine, from the real container and the real allocation sites.

resident after init : tv_kernels_s3.c:73/77/78 (scale/raw_pre/pre) + tv.c:98 (bias) + tv.c:144 (softmax LUT)
fixed tile buffers  : tv.c:398-408  (vacc h qkv y ln2 i8 g8 acc), driven by TV_TILE
per position        : tv.c:394-396 + 403-404 (q8 kh vt cos_t sin_t) span the whole utterance
"""
import struct, math, os

BIN = r"E:\tools\tiny-voca-esp32s3\out_zh\tvoca.bin"
d = open(BIN, "rb").read()
ver, count = struct.unpack_from("<II", d, 4)
ESZ = 64 + 8 * 4
E = {}
for i in range(count):
    off = 16 + i * ESZ
    name = d[off:off + 64].split(b"\0")[0].decode()
    dtype, ndim, s0, s1, s2, s3, o, nb = struct.unpack_from("<II4III", d, off + 64)
    E[name] = dict(dt=dtype, shape=[x for x in (s0, s1, s2, s3) if x], off=o, nb=nb)

C, H, HD, FF, KCH, SR, HOP = 192, 4, 48, 640, 128, 24000, 256

tot = dict(scale=0, raw_pre=0, pre=0, bias=0, lut=0)
nl = 0
for name in sorted(E):
    if not name.endswith(".wq"):
        continue
    base = name[:-3]
    ws = E.get(base + ".ws")
    if not ws:
        continue
    nl += 1
    N = ws["nb"] // 4
    nblocks = (N + 15) // 16
    tot["scale"] += nblocks * 16 * 4
    tot["bias"] += N * 4
    pr = E.get(base + ".pre")
    if pr:
        chunks = pr["nb"] // 4 // N
        tot["raw_pre"] += chunks * nblocks * 64
        tot["pre"] += chunks * nblocks * 16 * 4

def maxs(nm):
    e = E.get(nm)
    return struct.unpack_from("<f", d, e["off"])[0] / 127.0 if e else None

lut_all, lut_each = 0, []
for b in sorted({n.rsplit(".", 2)[0] for n in E if n.endswith(".q.max")}):
    q, k = maxs(b + ".q.max"), maxs(b + ".k.max")
    if q and k:
        lut_each.append(int(math.ceil(math.log(254.0) / (q * k / math.sqrt(HD)))) + 1)
lut_all = sum(lut_each)
# tv.c now keeps ONE shared table refilled per block visit (block_forward), so the resident cost is
# the longest table, not the sum of all of them.
tot["lut"] = max(lut_each) if lut_each else 0

# tv.c now aliases `bias` straight onto the container's float array (flash-mapped on the device), so
# the only private copies are the folded ones for `project` (the GELU code offset), N = TV_C each.
nproj = sum(1 for k in E if k.endswith(".project.wq"))
tot["bias"] = nproj * C * 4

resident = sum(tot.values())
print("linear layers: %d" % nl)
for k in ("scale", "raw_pre", "pre", "bias", "lut"):
    print("  %-6s %8d B" % (k, tot[k]))
print("  softmax LUT: 11 separate tables %d B -> 1 shared %d B (saved %d B)" % (lut_all, tot["lut"], lut_all - tot["lut"]))
print("  %-6s %8d B  resident, reproducible from flash data" % ("TOTAL", resident))

def fixed(T):
    return 2 * T * HD * 4 + T * FF * 4 + T * 3 * C * 4 + T * C * 4 + (T + 6) * C * 4 + 2 * T * FF + T * FF * 4

print("\nfixed tile buffers (vacc+h+qkv+y+ln2+i8+g8+acc):")
for T in (64, 16, 8, 4):
    print("  TV_TILE=%2d -> %7d B" % (T, fixed(T)))

pps = C + H * HD + H * HD + 2 * (HD // 2) * 4
print("\nper position: %d B  (%.1f pos/s -> %.1f KB per second of audio)" %
      (pps, SR / HOP, pps * SR / HOP / 1024))

avail = 244616
print("\nbudget against %d B internal RAM (no PSRAM):" % avail)
for T in (64, 16, 8, 4):
    # Everything lives at once: resident tables + the fixed tile buffers + the per-position arrays
    # (q8/kh/vt/cos/sin) that span the whole utterance.
    spare = avail - resident - fixed(T)
    print("  tile(%2d): resident %6d + tile %6d = %6d -> %7d spare -> utterance %.2f s %s" %
          (T, resident, fixed(T), resident + fixed(T), spare,
           max(spare, 0) / pps * HOP / SR, "" if spare >= 0 else "  ** DOES NOT FIT **"))

print("\nvocoder-side entries:")
for n, e in sorted(E.items()):
    if n.startswith("vocoder") or "noise" in n or "pred" in n:
        print("  %-34s dtype=%d shape=%-14s %7d B" % (n, e["dt"], e["shape"], e["nb"]))
print("\ncontainer %.2f MB, partition 4,849,664 B" % (os.path.getsize(BIN) / 1048576.0))
