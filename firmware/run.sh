#!/bin/bash
# Build, flash (app; model + phonemizer, and the test vector where the board has one, only with
# --data), run and capture. Hard timeouts everywhere.
#   BOARD=cardputer ./run.sh [--data] [capture seconds]
#   PORT=/dev/ttyUSB0 ./run.sh        # override serial-port auto-detection
set -o pipefail
to() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/../out_zh
mkdir -p "$OUT"
DATA=0; [ "${1:-}" = "--data" ] && { DATA=1; shift; }
CAPTURE=${1:-180}
BOARD=${BOARD:-cardputer}

IDF_PATH=${IDF_PATH:-$HOME/work/esp-idf}
if [ ! -f "$IDF_PATH/export.sh" ] && [ -f "$HOME/esp/esp-idf/export.sh" ]; then
  IDF_PATH=$HOME/esp/esp-idf
fi
if [ ! -f "$IDF_PATH/export.sh" ]; then
  echo "ESP-IDF not found: set IDF_PATH (looked at $IDF_PATH)" >&2
  exit 1
fi

first_port() { ls "$@" 2>/dev/null | head -n1 || true; }
if [ -z "${PORT:-}" ]; then
  PORT=$(first_port /dev/cu.usbmodem*)
  [ -n "$PORT" ] || PORT=$(first_port /dev/ttyUSB*)
  [ -n "$PORT" ] || PORT=$(first_port /dev/ttyACM*)
fi
if [ -z "${PORT:-}" ]; then
  echo "No serial port found (/dev/cu.usbmodem*, /dev/ttyUSB*, /dev/ttyACM*)." >&2
  echo "Plug the board in, or pass one explicitly: PORT=/dev/ttyUSB0 $0 $*" >&2
  exit 1
fi

IDF=(idf.py -B "build/$BOARD" -DBOARD="$BOARD" -DTV_ZH_FRONTEND=ON)
cd "$HERE" || exit 1
. "$IDF_PATH/export.sh" >/dev/null 2>&1
to 400 "${IDF[@]}" build 2>&1 | grep -E "error:|Project build complete" || exit 1
to 180 "${IDF[@]}" -p "$PORT" flash 2>&1 | grep -E "error|Hash of data verified|Done" | tail -2

if [ $DATA = 1 ]; then
  case "$BOARD" in
    cardputer)
      MODEL_OFF=0x110000; PHON_OFF=0x5B0000; TEST_OFF=""
      echo "note: cardputer has no testvec partition; skipping test0_dev.bin" ;;
    waveshare_s3_audio)
      MODEL_OFF=0x210000; TEST_OFF=0x810000; PHON_OFF=0x910000 ;;
    *)
      echo "unknown board '$BOARD': no --data offsets (add it from its partitions.csv)" >&2
      exit 1 ;;
  esac
  ARGS=()
  add() { if [ -f "$2" ]; then ARGS+=("$1" "$2"); else echo "skip missing $2"; fi; }
  add "$MODEL_OFF" "$OUT/tvoca.bin"
  if [ -n "$TEST_OFF" ]; then add "$TEST_OFF" "$OUT/test0_dev.bin"; fi
  add "$PHON_OFF" "$OUT/phonemizer_zh.bin"
  if [ ${#ARGS[@]} -gt 0 ]; then
    to 300 esptool --port "$PORT" write-flash "${ARGS[@]}" 2>&1 | grep -E "Wrote|error|Hash" | tail -3
  fi
fi

to $((CAPTURE + 10)) python -I "$HERE/../tools/serial_dump.py" "$PORT" "$CAPTURE" "$OUT/dev_test0.bin" | grep -av "^I (\|^W (" | sed -n '/####/,$p'
