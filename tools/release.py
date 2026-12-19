#!/usr/bin/env python3
"""Assemble the Hugging Face release directory for qora-esp32.

``out/hf/`` ends up with the Chinese model containers, the licenses, one merged
``<board>/firmware.bin`` per requested board, the rendered model card (``README.md``) and a
``SHA256SUMS`` file.  The firmware is merged with ``esptool merge-bin @flash_args`` from
``firmware/build/<board>``; build it first, or pass ``--no-firmware``.

Standard library only.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import qora_paths

ROOT = qora_paths.ROOT
OUT_ZH = qora_paths.OUT_ZH


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src, dst, required=True, note=""):
    if not src.is_file():
        if required:
            raise SystemExit(f"missing required file: {src}{note}")
        print(f"skip (optional, missing): {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def short_commit(explicit):
    if explicit:
        return explicit
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        print("warning: not a git checkout (or git failed); COMMIT = 'unknown'", file=sys.stderr)
        return "unknown"


def merge_firmware(board, out_dir):
    build = ROOT / "firmware" / "build" / board
    flash_args = build / "flash_args"
    if not flash_args.is_file():
        raise SystemExit(
            f"no firmware build for '{board}': {flash_args} not found.\n"
            f"Build it first (build_zh.bat {board}, or cd firmware && "
            f"idf.py -B build/{board} -DBOARD={board} -DTV_ZH_FRONTEND=ON build), "
            f"or pass --no-firmware.")
    esptool = shutil.which("esptool")
    if not esptool:
        raise SystemExit("esptool not found on PATH: pip install esptool")
    dest = out_dir / board / "firmware.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [esptool, "--chip", "esp32s3", "merge-bin", "-o", str(dest), "@flash_args"]
    print("+ " + " ".join(cmd) + f"   (cwd {build})")
    subprocess.run(cmd, cwd=build, check=True)


def main():
    ap = argparse.ArgumentParser(
        description="Build out/hf/: model containers, licenses, merged firmware, README and SHA256SUMS.")
    ap.add_argument("--out", default=str(ROOT / "out" / "hf"),
                    help="release directory (default: out/hf)")
    ap.add_argument("--board", action="append", metavar="BOARD",
                    help="board to merge firmware for; repeatable (default: cardputer)")
    ap.add_argument("--no-firmware", action="store_true",
                    help="skip the esptool firmware merge")
    ap.add_argument("--commit", help="commit string for the model card (default: git short HEAD)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    boards = args.board or ["cardputer"]
    out.mkdir(parents=True, exist_ok=True)

    dist = []

    def add(src, rel, required=True, note=""):
        dst = out / rel
        if copy_file(src, dst, required=required, note=note):
            dist.append(dst)

    add(OUT_ZH / "tvoca.bin", "tvoca.bin",
        note=" -- run tools/export_zh.py first")
    add(OUT_ZH / "phonemizer_zh.bin", "phonemizer_zh.bin",
        note=" -- run tools/build_zh_front.py + tools/pack_zh_front.py first")
    add(OUT_ZH / "test0_dev.bin", "test0_dev.bin", required=False)
    add(ROOT / "LICENSE", "LICENSE")
    add(ROOT / "NOTICE", "NOTICE")
    add(ROOT / "third_party" / "dizione" / "LICENSE", "licenses/dizione/LICENSE", required=False)
    add(ROOT / "third_party" / "dizione" / "PROVENANCE.md",
        "licenses/dizione/PROVENANCE.md", required=False)

    if args.no_firmware:
        print("skip firmware merge (--no-firmware)")
    else:
        for board in boards:
            merge_firmware(board, out)
            dist.append(out / board / "firmware.bin")

    rels = sorted({(p.relative_to(out).as_posix(), p) for p in dist})

    table = ["| File | SHA-256 |", "|---|---|"]
    for rel, path in rels:
        table.append(f"| `{rel}` | `{sha256(path)}` |")
    template = (ROOT / "tools" / "hf_readme.md").read_text(encoding="utf-8")
    if "SHA256_TABLE" not in template:
        print("warning: tools/hf_readme.md has no SHA256_TABLE placeholder", file=sys.stderr)
    if "COMMIT" not in template:
        print("warning: tools/hf_readme.md has no COMMIT placeholder", file=sys.stderr)
    readme = template.replace("SHA256_TABLE", "\n".join(table))
    readme = readme.replace("COMMIT", short_commit(args.commit))
    (out / "README.md").write_text(readme, encoding="utf-8")

    sums = [f"{sha256(p)}  {rel}" for rel, p in rels]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"\nrelease directory: {out}")
    for rel, path in rels:
        print(f"  {rel:42} {path.stat().st_size:>10} B")
    print(f"  {'README.md':42} {(out / 'README.md').stat().st_size:>10} B")
    print(f"  {'SHA256SUMS':42} {(out / 'SHA256SUMS').stat().st_size:>10} B")
    print("\nreminder: ship NOTICE + LICENSE + licenses/ with the model containers "
          "(Apache-2.0 section 4).")


if __name__ == "__main__":
    main()
