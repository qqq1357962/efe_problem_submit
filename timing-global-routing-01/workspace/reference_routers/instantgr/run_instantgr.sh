#!/usr/bin/env bash
# Standard CLI wrapper for InstantGR (0-point non-timing baseline)
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)

CAP=""
NET=""
OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cap|-cap) CAP="$2"; shift 2 ;;
    --net|-net) NET="$2"; shift 2 ;;
    --output|--out|-out) OUT="$2"; shift 2 ;;
    --def|--sdc|--v|--tech|--threads) shift 2 ;;
    --verbose) shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$CAP" || -z "$NET" || -z "$OUT" ]]; then
  echo "Usage: $0 --cap FILE --net FILE --output FILE [--def FILE --sdc FILE --v FILE --tech DIR]" >&2
  exit 2
fi

CAP=$(realpath "$CAP")
NET=$(realpath "$NET")
OUT_DIR=$(dirname "$OUT")
mkdir -p "$OUT_DIR"
OUT="$(cd "$OUT_DIR" && pwd -P)/$(basename "$OUT")"

GR_BIN="$SCRIPT_DIR/runtime/GR"
if [[ ! -x "$GR_BIN" ]]; then
  if [[ -w "$SCRIPT_DIR/runtime" ]]; then
    echo "[InstantGR] Binary not found, compiling first..." >&2
    bash "$SCRIPT_DIR/build.sh"
  else
    GR_BIN="/tmp/efe_instantgr_runtime/GR"
    if [[ ! -x "$GR_BIN" ]]; then
      echo "[InstantGR] Read-only mount detected; compiling baseline to /tmp/efe_instantgr_runtime/GR..." >&2
      mkdir -p /tmp/efe_instantgr_runtime
      cp -f "$SCRIPT_DIR/runtime/POWV9.dat" "$SCRIPT_DIR/runtime/POST9.dat" /tmp/efe_instantgr_runtime/
      (
        cd "$SCRIPT_DIR/src"
        "${NVCC:-nvcc}" main.cpp -o "$GR_BIN" \
          -std=c++17 -x cu -Xptxas -O3 -Xcompiler -O3 -Xcompiler -fopenmp -O3 -w \
          -gencode=arch=compute_80,code=sm_80 \
          -gencode=arch=compute_86,code=sm_86 \
          -rdc=true
      ) >&2
    fi
    cd /tmp/efe_instantgr_runtime
    exec ./GR -cap "$CAP" -net "$NET" -out "$OUT"
  fi
fi

cd "$SCRIPT_DIR/runtime"
exec ./GR -cap "$CAP" -net "$NET" -out "$OUT"
