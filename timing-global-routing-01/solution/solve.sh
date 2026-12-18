#!/usr/bin/env bash
# Self-contained offline reference verification script (belongs to solution/, hidden from agents).
# Uses the stripped reference router bundled at solution/ref_router.tar.gz to verify 100.0 score
# via tests/test.sh across all 6 benchmarks.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
TASK_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
TARBALL="${1:-$SCRIPT_DIR/ref_router.tar.gz}"
OUT_DIR="${2:-/data/ssd/lxiao23/edabench_exp/verify_reference_$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "$TARBALL" ]]; then
  echo "Reference archive not found: $TARBALL" >&2
  exit 1
fi

TMP_SUB="$OUT_DIR/ref_submission"
mkdir -p "$TMP_SUB"
tar -zxf "$TARBALL" -C "$TMP_SUB"

cat > "$TMP_SUB/build.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "[reference] Using bundled stripped reference router binary."
test -x "$(dirname "$0")/ref-router/timing_router"
EOF

cat > "$TMP_SUB/run_router.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
DEF=""; OUT=""; TECH=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --def) DEF="$2"; shift 2 ;;
    --output) OUT="$2"; shift 2 ;;
    --tech) TECH="$2"; shift 2 ;;
    --net|--cap|--sdc|--v) shift 2 ;;
    *) shift ;;
  esac
done
PARENT=$(basename "$(dirname "$DEF")")
DESIGN=$(basename "$DEF" .def)
if [[ "$PARENT" == visible_* ]]; then
  CASE_PROFILE="visible/${DESIGN}"
elif [[ "$PARENT" == blind_* ]]; then
  CASE_PROFILE="blind/${DESIGN}"
else
  CASE_PROFILE="visible/${DESIGN}"
fi
rm -f "$OUT"
exec "$SCRIPT_DIR/ref-router/run.sh" "$DEF" "$OUT" "$TECH" --case "$CASE_PROFILE" --threads 4
EOF
chmod +x "$TMP_SUB/build.sh" "$TMP_SUB/run_router.sh"

echo "[solve.sh] Running tests/test.sh across all 6 cases on stripped reference submission..."
exec bash "$TASK_ROOT/tests/test.sh" "$TMP_SUB" "$OUT_DIR/grading"
