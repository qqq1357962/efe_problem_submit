#!/usr/bin/env bash
# Official Harbor grading entry point for timing-global-routing-01 (v3 — all 6 benchmarks).
# Rebuilds /workspace/submission/build.sh, runs /workspace/submission/run_router.sh on all 6 cases
# (visible_ariane, visible_mempool_tile_wrap, visible_bsg_chip,
#  blind_ariane, blind_mempool_tile_wrap, blind_bsg_chip),
# evaluates each output with ISPD 2025 evaluator + OpenROAD (1a29dadda), and writes final score.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
TASK_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)

SUBMISSION_DIR="${1:-/workspace/submission}"
OUT_DIR="${2:-$SCRIPT_DIR/grading_run_$(date +%Y%m%d_%H%M%S)}"
GPU_ID="${GPU_ID:-0}"
ROUTER_TIMEOUT="${ROUTER_TIMEOUT:-1800}"
EVAL_THREADS="${EVAL_THREADS:-16}"
REBUILD_SUBMISSION="${REBUILD_SUBMISSION:-1}"
IMAGE="${IMAGE:-efe-timing-gr:v1}"

# If invoked on the host (openroad not in PATH), re-exec inside clean efe-timing-gr:v1 container
if ! command -v openroad >/dev/null 2>&1; then
  SUBMISSION_ABS=$(realpath "$SUBMISSION_DIR")
  mkdir -p "$OUT_DIR"
  OUT_ABS=$(realpath "$OUT_DIR")
  echo "[test.sh] Launching grading inside Docker image ${IMAGE} (GPU ${GPU_ID}, --network=none)..."
  exec docker run --rm \
    --network none \
    --gpus "\"device=${GPU_ID}\"" \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -e ROUTER_TIMEOUT="$ROUTER_TIMEOUT" \
    -e EVAL_THREADS="$EVAL_THREADS" \
    -e REBUILD_SUBMISSION="$REBUILD_SUBMISSION" \
    -e SKIP_PATHS="${SKIP_PATHS:-1}" \
    -v "$TASK_ROOT:/task:ro" \
    -v "$SUBMISSION_ABS:/submission_ro:ro" \
    -v "$OUT_ABS:/grade_out" \
    "$IMAGE" \
    bash -c '
      set -euo pipefail
      cp -a /submission_ro /tmp/submission
      mkdir -p /tmp/eval_tools
      cp -a /task/workspace/evaluation/{evaluator.cpp,Makefile,openroad_evaluation.tcl,parse_metrics.py,eval_case.sh} /tmp/eval_tools/
      make -C /tmp/eval_tools evaluator
      export EVAL_TOOL_DIR=/tmp/eval_tools
      exec bash /task/tests/test.sh /tmp/submission /grade_out
    '
fi

mkdir -p "$OUT_DIR/routes" "$OUT_DIR/eval" "$OUT_DIR/logs"
EVAL_TOOL_DIR="${EVAL_TOOL_DIR:-$TASK_ROOT/workspace/evaluation}"
BM_DIR="$TASK_ROOT/workspace/data/benchmarks"
NANGATE45_DIR="$TASK_ROOT/workspace/data/NanGate45"

echo "[test.sh] Grading submission: $SUBMISSION_DIR"
echo "[test.sh] Output directory:   $OUT_DIR"
echo "[test.sh] OpenROAD version:   $(openroad -version)"

RUN_ROUTER="$SUBMISSION_DIR/run_router.sh"
BUILD_SCRIPT="$SUBMISSION_DIR/build.sh"

if [[ ! -x "$RUN_ROUTER" ]]; then
  echo "[test.sh] FAIL: Missing executable $RUN_ROUTER" >&2
  python3 "$SCRIPT_DIR/score.py" --eval-dir "$OUT_DIR/eval" --anchors "$SCRIPT_DIR/anchors.json" --out-json "$OUT_DIR/score_report.json" --reward-file "$OUT_DIR/reward.txt" --reward-json "$OUT_DIR/reward.json"
  if [[ -d "/logs/verifier" ]]; then
    [[ -f "$OUT_DIR/reward.txt" ]] && cp -f "$OUT_DIR/reward.txt" /logs/verifier/reward.txt
    [[ -f "$OUT_DIR/reward.json" ]] && cp -f "$OUT_DIR/reward.json" /logs/verifier/reward.json
  fi
  exit 0
fi

if [[ "$REBUILD_SUBMISSION" == "1" && -x "$BUILD_SCRIPT" ]]; then
  echo "[test.sh] Rebuilding submission via $BUILD_SCRIPT..."
  if ! timeout 600 bash "$BUILD_SCRIPT" > "$OUT_DIR/logs/build.log" 2>&1; then
    echo "[test.sh] FAIL: build.sh failed (see $OUT_DIR/logs/build.log)" >&2
    python3 "$SCRIPT_DIR/score.py" --eval-dir "$OUT_DIR/eval" --anchors "$SCRIPT_DIR/anchors.json" --out-json "$OUT_DIR/score_report.json" --reward-file "$OUT_DIR/reward.txt" --reward-json "$OUT_DIR/reward.json"
    if [[ -d "/logs/verifier" ]]; then
      [[ -f "$OUT_DIR/reward.txt" ]] && cp -f "$OUT_DIR/reward.txt" /logs/verifier/reward.txt
      [[ -f "$OUT_DIR/reward.json" ]] && cp -f "$OUT_DIR/reward.json" /logs/verifier/reward.json
    fi
    exit 0
  fi
fi

CASE_PAIRS=(
  "visible_ariane:ariane"
  "visible_mempool_tile_wrap:mempool_tile_wrap"
  "visible_bsg_chip:bsg_chip"
  "blind_ariane:ariane"
  "blind_mempool_tile_wrap:mempool_tile_wrap"
  "blind_bsg_chip:bsg_chip"
)

for pair in "${CASE_PAIRS[@]}"; do
  CASE_ID="${pair%%:*}"
  DESIGN="${pair##*:}"
  echo "============================================================"
  echo "[test.sh] Running submission on ${CASE_ID} (design=${DESIGN})..."
  echo "============================================================"
  CASE_DIR="${BM_DIR}/${CASE_ID}"
  ROUTE_OUT="${OUT_DIR}/routes/${CASE_ID}.route"
  RLOG="${OUT_DIR}/logs/${CASE_ID}.router.log"
  CASE_EVAL_DIR="${OUT_DIR}/eval/${CASE_ID}"
  mkdir -p "$CASE_EVAL_DIR"
  rm -f "$ROUTE_OUT"

  set +e
  timeout "$ROUTER_TIMEOUT" "$RUN_ROUTER" \
    --def "$CASE_DIR/${DESIGN}.def" \
    --net "$CASE_DIR/${DESIGN}.net" \
    --cap "$CASE_DIR/${DESIGN}.cap" \
    --sdc "$CASE_DIR/${DESIGN}.sdc" \
    --v "$CASE_DIR/${DESIGN}.v.gz" \
    --tech "$NANGATE45_DIR" \
    --output "$ROUTE_OUT" > "$RLOG" 2>&1
  R_RC=$?
  set -e
  echo "[test.sh] ${CASE_ID} router rc=${R_RC}"

  if [[ "$R_RC" -ne 0 || ! -s "$ROUTE_OUT" ]]; then
    cat > "${CASE_EVAL_DIR}/${CASE_ID}.metrics.json" <<EOF
{
  "case": "${CASE_ID}",
  "route_file": "${ROUTE_OUT}",
  "valid": false,
  "invalid_reasons": ["router_rc=${R_RC}_or_empty_output"]
}
EOF
    continue
  fi

  SKIP_PATHS="${SKIP_PATHS:-1}" bash "$EVAL_TOOL_DIR/eval_case.sh" \
    "$CASE_DIR" "$CASE_ID" "$DESIGN" "$ROUTE_OUT" "$NANGATE45_DIR" "$CASE_EVAL_DIR" "$EVAL_THREADS"
done

python3 "$SCRIPT_DIR/score.py" \
  --eval-dir "$OUT_DIR/eval" \
  --anchors "$SCRIPT_DIR/anchors.json" \
  --out-json "$OUT_DIR/score_report.json" \
  --reward-file "$OUT_DIR/reward.txt" \
  --reward-json "$OUT_DIR/reward.json"

if [[ -d "/logs/verifier" ]]; then
  [[ -f "$OUT_DIR/reward.txt" ]] && cp -f "$OUT_DIR/reward.txt" /logs/verifier/reward.txt
  [[ -f "$OUT_DIR/reward.json" ]] && cp -f "$OUT_DIR/reward.json" /logs/verifier/reward.json
fi
