#!/usr/bin/env bash
# Generic single-case evaluator: runs ISPD 2025 evaluator + OpenROAD (1a29dadda)
# Usage: eval_case.sh <CASE_DIR> <CASE_ID> <DESIGN_NAME> <ROUTE_FILE> <NANGATE45_DIR> [OUT_DIR] [THREADS]
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
EXPECTED_OPENROAD_COMMIT="1a29dadda2c06e2cb2f5b09b8f7425778dd88b47"

if (( $# < 5 )); then
  echo "Usage: $0 <CASE_DIR> <CASE_ID> <DESIGN_NAME> <ROUTE_FILE> <NANGATE45_DIR> [OUT_DIR] [THREADS]" >&2
  exit 2
fi

CASE_DIR=$(realpath "$1")
CASE_ID="$2"
DESIGN_NAME="$3"
ROUTE_FILE=$(realpath "$4")
NANGATE45_DIR=$(realpath "$5")
OUT_DIR="${6:-/workspace/eval_results/${CASE_ID}}"
THREADS="${7:-8}"

mkdir -p "$OUT_DIR"

# Locate or build evaluator binary (supports read-only /workspace/evaluation mount)
EVAL_BIN="$SCRIPT_DIR/evaluator"
if [[ ! -x "$EVAL_BIN" ]]; then
  if [[ -w "$SCRIPT_DIR" ]]; then
    make -C "$SCRIPT_DIR" evaluator >&2
  else
    EVAL_BIN="/tmp/efe_evaluator_bin"
    if [[ ! -x "$EVAL_BIN" ]]; then
      g++ -O2 -std=c++17 -o "$EVAL_BIN" "$SCRIPT_DIR/evaluator.cpp" >&2
    fi
  fi
fi

if ! command -v openroad >/dev/null 2>&1; then
  echo "[ERROR] openroad binary not found in PATH." >&2
  exit 1
fi
OR_VER=$(openroad -version 2>/dev/null | tr -d '[:space:]' || true)
if [[ "$OR_VER" != "$EXPECTED_OPENROAD_COMMIT" ]]; then
  echo "[WARNING] Expected OpenROAD commit $EXPECTED_OPENROAD_COMMIT, got '$OR_VER'" >&2
fi

CAP_FILE="${CASE_DIR}/${DESIGN_NAME}.cap"
NET_FILE="${CASE_DIR}/${DESIGN_NAME}.net"
EVAL_LOG="${OUT_DIR}/${CASE_ID}.eval.log"
OR_TCL="${OUT_DIR}/${CASE_ID}.eval.tcl"
OR_LOG="${OUT_DIR}/${CASE_ID}.openroad.log"
if [[ "${SKIP_PATHS:-0}" == "1" ]]; then
  PATHS_FILE=""
else
  PATHS_FILE="${OUT_DIR}/${CASE_ID}.paths"
fi
METRICS_JSON="${OUT_DIR}/${CASE_ID}.metrics.json"

echo "[eval] Case=${CASE_ID} (design=${DESIGN_NAME}) Route=${ROUTE_FILE}"
set +e
"$EVAL_BIN" "$CAP_FILE" "$NET_FILE" "$ROUTE_FILE" > "$EVAL_LOG" 2>&1
EVAL_RC=$?
set -e
echo "[eval] evaluator rc=${EVAL_RC} (log: ${EVAL_LOG})"

cat > "$OR_TCL" <<EOF
set CASE_DIR "${CASE_DIR}"
set DESIGN_NAME "${DESIGN_NAME}"
set ROUTE_FILE "${ROUTE_FILE}"
set NANGATE45_DIR "${NANGATE45_DIR}"
set PATHS_FILE "${PATHS_FILE}"
source "${SCRIPT_DIR}/openroad_evaluation.tcl"
EOF

set +e
openroad -exit -threads "$THREADS" -log "$OR_LOG" "$OR_TCL" > "${OUT_DIR}/${CASE_ID}.openroad.stdout.log" 2>&1
OR_RC=$?
set -e
echo "[eval] openroad rc=${OR_RC} (log: ${OR_LOG})"

python3 "$SCRIPT_DIR/parse_metrics.py" \
  --eval-log "$EVAL_LOG" \
  --openroad-log "$OR_LOG" \
  --eval-rc "$EVAL_RC" \
  --openroad-rc "$OR_RC" \
  --case "$CASE_ID" \
  --route-file "$ROUTE_FILE" \
  --out-json "$METRICS_JSON"
