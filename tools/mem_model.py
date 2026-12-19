#!/usr/bin/env python3
"""Exact memory model of the deployed engine, from the real container and the real allocation sites.

resident after init : tv.c:98 (bias, flash-aliased except project) + tv.c:144 (one shared softmax LUT)
per-block scratch   : the scale/raw_pre/pre copies used to be heap-resident per linear
                      (105,856 B, tv_kernels_s3.c old:73/77/78); since the no-PSRAM commit
                      mm_run derives them from the flash-mapped arrays into 16-element stack
                      temporaries per block, so they are NOT resident any more.
fixed tile buffers  : tv.c:398-408  (vacc h qkv y ln2 i8 g8 acc), driven by TV_TILE
per position        : tv.c:394-396 + 403-404 (q8 kh vt cos_t sin_t) span the whole utterance
"""
import struct, math, os

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qora_paths

BIN = qora_paths.tvoca_bin()
d = BIN.read_bytes()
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

# scale/raw_pre/pre are derived per block on the mm_run stack since the no-PSRAM commit, so the
# resident figure is bias + lut only. The pre-cut total is kept as a line for the diff story.
resident = tot["bias"] + tot["lut"]
resident_old = sum(tot.values())
print("linear layers: %d" % nl)
for k in ("scale", "raw_pre", "pre", "bias", "lut"):
    print("  %-6s %8d B" % (k, tot[k]))
print("  softmax LUT: 11 separate tables %d B -> 1 shared %d B (saved %d B)" % (lut_all, tot["lut"], lut_all - tot["lut"]))
print("  %-6s %8d B  resident, reproducible from flash data" % ("TOTAL", resident))
print("  (pre-cut resident %d B; scale+raw_pre+pre = %d B moved to mm_run stack)" % (resident_old, resident_old - resident))

def fixed(T):
    return 2 * T * HD * 4 + T * FF * 4 + T * 3 * C * 4 + T * C * 4 + (T + 6) * C * 4 + 2 * T * FF + T * FF * 4

print("\nfixed tile buffers (vacc+h+qkv+y+ln2+i8+g8+acc):")
for T in (64, 16, 8, 4):
    print("  TV_TILE=%2d -> %7d B" % (T, fixed(T)))

pps = C + H * HD + H * HD + 2 * (HD // 2) * 4
print("\nper position: %d B  (%.1f pos/s -> %.1f KB per second of audio)" %
      (pps, SR / HOP, pps * SR / HOP / 1024))

# The vocoder phase runs after the attention scratch is freed, but it materializes the whole
# utterance's harmonic/noise source parameters before streaming samples: q int8 192 + harm 98*4 +
# nz 36*4 + f0 4 + acc 98*4 + voiced 1 ~= 1125 B per frame (the constant main.c uses), plus the
# resident tables. So it is often the binding ceiling, not the 768 B/frame transformer scratch.
vps = 1125

# arena v2: the gate is phase-aware (firmware/main/tv_budget.h, shared with main.c / zhsay /
# arenatest). The arena is carved at boot (176 KB); its DRAINED largest run on the cardputer is
# 180,176 B (i2s_player_drain() at say_piece entry returns the previous piece's stream chunks
# before the budget is computed). The ~22 KB resident tables use libc malloc inside tv.c and stay
# in the general heap, OUTSIDE the arena, so they do not enter these envelopes. Each phase reserves
# only its own live set plus SLOP for the <= 2 in-flight player chunks.
RUN = 180176
SLOP = 24576          # 2 in-flight 9,664 B player stream chunks + alignment/headroom
FRAME_RAM = 2304      # stack phase per frame (frames+ph+scratch, peak.c)
TOKEN_RAM = 5150      # predict phase per token (x freed early, peak.c slope)
VOC_FIXED = 75320     # branch x2 61,560 + out block 4,096 + filling chunk 9,664
VOC_RAM = 1893        # vocoder phase per frame (ph 768 + voc arrays ~1125)

def tile_bytes(tile):
    return 684544 if tile >= 64 else 174592 if tile >= 16 else 89600 if tile >= 8 else 47104

def budget_frames(run, tile):
    f1 = (run - tile_bytes(tile) - SLOP) // FRAME_RAM
    f2 = (run - VOC_FIXED - SLOP) // VOC_RAM
    return max(0, min(f1, f2))

def budget_tokens(run):
    return max(0, (run - SLOP) // TOKEN_RAM)

print("\narena v2 phase-aware gate (tv_budget.h), drained arena run %d B:" % RUN)
for T in (64, 16, 8, 4):
    fb = budget_frames(RUN, T)
    print("  tile(%2d): tile %6d B -> frame budget %3d (%.2f s), token cap %d" %
          (T, tile_bytes(T), fb, fb * HOP / SR, budget_tokens(RUN)))
worst = max(tile_bytes(4) + 36 * FRAME_RAM, VOC_FIXED + 36 * VOC_RAM) + SLOP
print("  zero-drop axiom: worst single char (36 frames) needs %d B <= %d B -> %s" %
      (worst, RUN, "FITS" if worst <= RUN else "DROPS"))
print("  measured collapse (old gate, tail in flight): runs 180176/139360/129664/114240 -> budgets %s" %
      [max(0, (r - VOC_FIXED - SLOP) // VOC_RAM) for r in (180176, 139360, 129664, 114240)])

print("\nvocoder-side entries:")
for n, e in sorted(E.items()):
    if n.startswith("vocoder") or "noise" in n or "pred" in n:
        print("  %-34s dtype=%d shape=%-14s %7d B" % (n, e["dt"], e["shape"], e["nb"]))
print("\ncontainer %.2f MB, partition 4,849,664 B" % (os.path.getsize(BIN) / 1048576.0))
