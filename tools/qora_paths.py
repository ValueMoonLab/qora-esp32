"""Shared filesystem paths and serial-port discovery for the host tools.

Everything used to be pinned to one machine's ``E:\\tools\\...`` layout.  Centralising it here
means a checkout works from any location: the qora-voca-zh training repo is found through
``QORA_VOCA_ZH_DIR`` (default: a sibling of this repository), outputs default to ``out/`` and
``out_zh/`` under this repository, and the board's serial port is auto-detected.

Set ``QORA_VOCA_ZH_DIR`` when qora-voca-zh is not at ``<this repo>/../qora-voca-zh``.
"""
import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
OUT_ZH = ROOT / "out_zh"
ZH_REPO = Path(os.environ.get("QORA_VOCA_ZH_DIR", str(ROOT.parent / "qora-voca-zh"))).resolve()

# Order matters: macOS USB-serial, then Linux USB-UART bridges (CP210x/CH340), then native USB CDC.
PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/ttyUSB*", "/dev/ttyACM*")


def zh_src():
    """Return qora-voca-zh's importable ``src`` directory, or exit with a clear message."""
    src = ZH_REPO / "src"
    if not (src / "tiny_voca").is_dir():
        raise SystemExit(
            f"qora-voca-zh not found at {ZH_REPO} (looked for {src / 'tiny_voca'}).\n"
            f"Clone it next to this repository or set QORA_VOCA_ZH_DIR to its checkout.")
    return src


def speech_corpus():
    """qora-voca-zh's sentence corpus used by build_zh_front.py / zh_accept.py."""
    path = ZH_REPO / "data" / "corpus" / "sentences.jsonl"
    if not path.is_file():
        raise SystemExit(
            f"Chinese sentence corpus not found at {path}. Set QORA_VOCA_ZH_DIR to the "
            f"qora-voca-zh checkout (currently {ZH_REPO}).")
    return path


def tvoca_bin():
    """The exported Chinese model container; ``QORA_TVOCA_BIN`` overrides the default."""
    path = Path(os.environ.get("QORA_TVOCA_BIN", str(OUT_ZH / "tvoca.bin")))
    if not path.is_file():
        raise SystemExit(
            f"model container not found at {path}. Run tools/export_zh.py first, or set "
            f"QORA_TVOCA_BIN to an existing tvoca.bin.")
    return path


def find_port():
    """First attached board serial port in PORT_GLOBS order, or None."""
    for pattern in PORT_GLOBS:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def require_port(port=None):
    """Resolve an explicit --port, else auto-detect, else exit with the candidates listed."""
    if port:
        return port
    found = find_port()
    if found:
        return found
    patterns = ", ".join(PORT_GLOBS)
    raise SystemExit(
        f"no serial port found (looked for {patterns}); pass --port / set PORT, "
        f"e.g. --port /dev/ttyUSB0")
