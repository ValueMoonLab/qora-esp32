"""Pull the same sentence from the NAS tiny-voca ONNX server (float reference, all four voices) so
buzz metrics compare engine vs model on identical text instead of different recordings.

    python tools/fetch_nas_voices.py [--host 10.0.0.91] [--text 你好，世界。今天的天气很不错。]
"""
import argparse
import json
import urllib.request
import wave
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out_zh" / "nas"
TEXT = "你好，世界。今天的天气很不错。"


def fetch(host, voice, text):
    body = json.dumps({"text": text, "voice": voice}).encode("utf-8")
    req = urllib.request.Request(f"http://{host}:8091/tts", data=body,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.0.0.91")
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--voices", default="F2,M2,F3,M3")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for v in a.voices.split(","):
        try:
            data = fetch(a.host, v, a.text)
            p = OUT / f"nas_{v}.wav"
            p.write_bytes(data)
            with wave.open(str(p), "rb") as w:
                info = (w.getframerate(), w.getnframes() // w.getframerate())
            print(f"{v}: {len(data)} bytes -> {p} ({info[0]} Hz, {info[1]} s)")
        except Exception as e:
            print(f"{v}: FAILED {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
