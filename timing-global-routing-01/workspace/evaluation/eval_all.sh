#!/usr/bin/env bash
# Run a router sequentially on all 6 benchmarks and compute the 6-case score.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
WORKSPACE_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
ROUTER_BIN="${1:-$WORKSPACE_DIR/submission/run_router.sh}"
OUT_BASE="${2:-$WORKSPACE_DIR/eval_results/all_6cases}"
THREADS="${3:-8}"

mkdir -p "$OUT_BASE/routes" "$OUT_BASE/eval"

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
  echo "=========================================="
  echo "[eval_all] Running router on ${CASE_ID} (design=${DESIGN})..."
  echo "=========================================="
  CASE_DIR="$WORKSPACE_DIR/data/benchmarks/${CASE_ID}"
  ROUTE_OUT="$OUT_BASE/routes/${CASE_ID}.route"
  rm -f "$ROUTE_OUT"
  "$ROUTER_BIN" \
    --def "$CASE_DIR/${DESIGN}.def" \
    --net "$CASE_DIR/${DESIGN}.net" \
    --cap "$CASE_DIR/${DESIGN}.cap" \
    --sdc "$CASE_DIR/${DESIGN}.sdc" \
    --v "$CASE_DIR/${DESIGN}.v.gz" \
    --tech "$WORKSPACE_DIR/data/NanGate45" \
    --output "$ROUTE_OUT"
  "$SCRIPT_DIR/eval_${CASE_ID}.sh" "$ROUTE_OUT" "$OUT_BASE/eval/${CASE_ID}" "$THREADS"
done

python3 "$SCRIPT_DIR/score_all.py" \
  --eval-dir "$OUT_BASE/eval" \
  --anchors "$SCRIPT_DIR/anchors.json" \
  --out-json "$OUT_BASE/score_report.json"
