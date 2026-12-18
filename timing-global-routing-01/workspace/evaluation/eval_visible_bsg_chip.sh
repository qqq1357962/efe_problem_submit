#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
WORKSPACE_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
if (( $# < 1 )); then
  echo "Usage: $0 <ROUTE_FILE> [OUT_DIR] [THREADS]" >&2
  exit 2
fi
exec "$SCRIPT_DIR/eval_case.sh"   "$WORKSPACE_DIR/data/benchmarks/visible_bsg_chip"   "visible_bsg_chip"   "bsg_chip"   "$1"   "$WORKSPACE_DIR/data/NanGate45"   "${2:-$WORKSPACE_DIR/eval_results/visible_bsg_chip}"   "${3:-8}"
