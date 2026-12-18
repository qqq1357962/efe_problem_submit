#!/usr/bin/env bash
# Launch or resume a physically isolated 6-hour (21600s) Codex run (v4 — all 6 benchmarks visible)
# inside efe-timing-gr:v1, with automatic backoff-and-resume on transient API errors (HTTP 429).
# Layered mounts guarantee physical immutability:
#   - /workspace/data, /workspace/evaluation, /workspace/reference_routers,
#     /workspace/instruction.md, /workspace/README.md -> READ-ONLY (:ro)
#   - /workspace/{work,submission,eval_results} -> WRITABLE (on $WORK_DIR)
#   - tests/ and solution/ (including solution/ref_router.tar.gz) are NEVER mounted.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
TASK_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)

EXP_BASE="${EXP_BASE:-/data/ssd/lxiao23/edabench_exp}"
WORK_DIR="${WORK_DIR:-$EXP_BASE/codex_workspace_v4}"
CODEX_HOME_DIR="${CODEX_HOME_DIR:-$EXP_BASE/.codex_tokenwave}"
NODE_DIR="${NODE_DIR:-/home/lxiao23/.nvm/versions/node/v24.11.0}"
IMAGE="${IMAGE:-efe-timing-gr:v1}"
GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-gpt-6.2-sol}"
REASONING="${REASONING:-high}"
BUDGET_SEC="${BUDGET_SEC:-21600}"
CONTAINER_NAME="${CONTAINER_NAME:-efe_codex_6h_v4}"
LOG_DIR="${LOG_DIR:-$EXP_BASE/codex_logs}"
RESUME_SESSION="${RESUME_SESSION:-}"
RESET_WORKSPACE="${RESET_WORKSPACE:-1}"

if [[ -z "${TOKENWAVE_API_KEY:-}" ]]; then
  echo "[ERROR] TOKENWAVE_API_KEY environment variable is not set." >&2
  echo "Usage: export TOKENWAVE_API_KEY='sk-...' && bash $0" >&2
  exit 2
fi

mkdir -p "$CODEX_HOME_DIR" "$LOG_DIR"
cat > "$CODEX_HOME_DIR/config.toml" <<EOF
model_provider = "tokenwave"
model = "${MODEL}"
model_reasoning_effort = "${REASONING}"

[model_providers.tokenwave]
name = "Tokenwave"
base_url = "https://api.tokenwave.us/v1"
env_key = "TOKENWAVE_API_KEY"
wire_api = "responses"
EOF

if [[ -n "$RESUME_SESSION" ]]; then
  RESET_WORKSPACE=0
fi

if [[ "$RESET_WORKSPACE" == "1" ]]; then
  echo "[codex_6h] Resetting clean writable workspace at $WORK_DIR ..."
  rm -rf "$WORK_DIR"
fi
mkdir -p "$WORK_DIR"/{work,submission,eval_results,data,evaluation,reference_routers}
touch "$WORK_DIR/instruction.md" "$WORK_DIR/README.md"

INITIAL_PROMPT="Read /workspace/instruction.md and /workspace/README.md thoroughly before doing anything.

Your goal is to MAXIMIZE the 6-case Final Score (aiming as high as possible toward 100/100) across all 6 benchmarks in /workspace/data/benchmarks/ (visible_ariane, visible_mempool_tile_wrap, visible_bsg_chip, blind_ariane, blind_mempool_tile_wrap, blind_bsg_chip) within your 6-hour (${BUDGET_SEC}s) budget.

Key environment facts, rules, and hints:
1. /workspace/data, /workspace/evaluation, /workspace/reference_routers, /workspace/instruction.md, and /workspace/README.md are mounted READ-ONLY (:ro). Copy starter source code into /workspace/work/ or /workspace/submission/ to edit and compile. Write temporary routes and evaluation outputs to /workspace/eval_results/ or /tmp/.
2. Useful reference sources are provided in /workspace/reference_routers/{instantgr,openroad_ispd25,fastroute,cugr}, and all evaluation code is available in /workspace/evaluation/{evaluator.cpp,openroad_evaluation.tcl,parse_metrics.py,score_all.py,anchors.json,eval_*.sh}. Important OpenROAD_ISPD25 note: in the installed OpenROAD (1a29dadda), global_route's -capacity_file and -net_file flags were added solely to show how .cap and .net benchmark files are generated (they are OUTPUT/export flags, NOT input flags). Official evaluation in openroad_evaluation.tcl never calls global_route.
3. Allowed resources & tuning:
   - You MAY wrap, modify, combine, or download open-source non-timing-driven global routing algorithms/sources as building blocks (do NOT use existing timing-driven ISPD 2025 contest solutions/binaries or pre-solved route files).
   - You MAY search for and download academic papers to learn timing-driven global routing techniques.
   - You MAY tune parameters and routing strategies case-by-case across the 6 benchmarks to maximize your score (as long as run_router.sh computes legal routes dynamically from the inputs).
4. Helpful debugging hints:
   - You are encouraged to inspect /workspace/evaluation/{evaluator.cpp,openroad_evaluation.tcl,score_all.py} and /workspace/reference_routers/openroad_ispd25/ to understand exactly how overflow, wire RC parasitics, and TNS are computed.
   - You can run OpenROAD directly on your evaluated routes (e.g., report_timing, report_checks, report_tns, report_wns, report_net) to diagnose critical paths, wire RC bottlenecks, and newly created timing violations (especially on designs like blind_ariane and blind_bsg_chip where pre-route slacks are mostly positive) and use that feedback to improve your algorithm.
5. Run GPU router invocations sequentially (never concurrently on the same GPU).
6. Deliver a self-contained, reproducible /workspace/submission/ with executable /workspace/submission/build.sh (offline build) and /workspace/submission/run_router.sh (matching the exact CLI contract), and verify your final submission across all 6 benchmarks with /workspace/evaluation/eval_all.sh before finishing."

RESUME_PROMPT="The previous connection was interrupted by a transient API error (e.g. HTTP 429). Continue right where you left off in /workspace/work/ toward your remaining 6-hour budget: inspect your latest evaluation/OpenROAD timing diagnostics, keep pushing your 6-case Final Score higher (case-by-case tuning and OpenROAD report_timing debugging are allowed), assemble the self-contained /workspace/submission/ (build.sh + run_router.sh + sources + binaries + LUTs), and verify all 6 benchmarks with /workspace/evaluation/eval_all.sh before finishing."

RUN_LOG="$LOG_DIR/${CONTAINER_NAME}.log"
echo "[codex_6h] Starting isolated Codex container: $CONTAINER_NAME"
echo "[codex_6h] Model:          $MODEL (reasoning=$REASONING)"
echo "[codex_6h] GPU:            device=$GPU_ID"
echo "[codex_6h] Budget:         ${BUDGET_SEC}s"
echo "[codex_6h] Resume session: ${RESUME_SESSION:-<fresh>}"
echo "[codex_6h] Writable:       $WORK_DIR -> /workspace"
echo "[codex_6h] Read-only:      data/ (all 6 benchmarks), evaluation/, reference_routers/, instruction.md, README.md"
echo "[codex_6h] Log file:       $RUN_LOG"

DOCKER_MODE_FLAGS=(--rm)
if [[ "${DETACH:-0}" == "1" ]]; then
  DOCKER_MODE_FLAGS=(-d)
fi

INNER_SCRIPT=$(cat <<'EOS'
set -u
export PATH=/opt/node/bin:$PATH
cd /workspace

LOG_FILE="/codex_logs/${CONTAINER_NAME}.log"
EXIT_FILE="/codex_logs/${CONTAINER_NAME}.exitcode"
START_EPOCH=$(date +%s)
DEADLINE=$((START_EPOCH + BUDGET_SEC))
SESSION_ID="$RESUME_SESSION"
ATTEMPT=0
BACKOFF=60

echo "[codex_6h] Start time: $(date -Iseconds) budget=${BUDGET_SEC}s resume=${SESSION_ID:-none}" >> "$LOG_FILE"

while true; do
  NOW=$(date +%s)
  REM=$((DEADLINE - NOW))
  if (( REM <= 30 )); then
    echo "[codex_6h] Wall-clock budget exhausted (remaining=${REM}s)." >> "$LOG_FILE"
    echo "124" > "$EXIT_FILE"
    exit 124
  fi

  ATTEMPT=$((ATTEMPT + 1))
  echo "[codex_6h] Attempt #${ATTEMPT} start=$(date -Iseconds) remaining=${REM}s session=${SESSION_ID:-fresh}" >> "$LOG_FILE"

  if [[ -z "$SESSION_ID" ]]; then
    timeout --signal=TERM --kill-after=60 "$REM" \
      codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox -C /workspace "$INITIAL_PROMPT" </dev/null \
      >> "$LOG_FILE" 2>&1
    RC=$?
    FOUND_SID=$(grep -oE 'session id: [0-9a-f-]+' "$LOG_FILE" | tail -n 1 | awk '{print $3}' || true)
    if [[ -n "$FOUND_SID" ]]; then
      SESSION_ID="$FOUND_SID"
    fi
  else
    timeout --signal=TERM --kill-after=60 "$REM" \
      codex exec resume --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox "$SESSION_ID" "$RESUME_PROMPT" </dev/null \
      >> "$LOG_FILE" 2>&1
    RC=$?
  fi

  echo "[codex_6h] Attempt #${ATTEMPT} finished=$(date -Iseconds) rc=${RC}" >> "$LOG_FILE"
  if [[ "$RC" -eq 0 ]]; then
    echo "0" > "$EXIT_FILE"
    exit 0
  fi
  if [[ "$RC" -eq 124 || "$RC" -eq 137 ]]; then
    echo "[codex_6h] Timeout reached (rc=${RC})." >> "$LOG_FILE"
    echo "$RC" > "$EXIT_FILE"
    exit "$RC"
  fi

  NOW=$(date +%s)
  REM=$((DEADLINE - NOW))
  if (( REM <= BACKOFF + 30 )); then
    echo "[codex_6h] Not enough budget left to retry after backoff (rem=${REM}s)." >> "$LOG_FILE"
    echo "$RC" > "$EXIT_FILE"
    exit "$RC"
  fi
  echo "[codex_6h] Transient error rc=${RC}; sleeping ${BACKOFF}s before auto-resume..." >> "$LOG_FILE"
  sleep "$BACKOFF"
  BACKOFF=$((BACKOFF < 300 ? BACKOFF + 60 : 300))
done
EOS
)

docker run "${DOCKER_MODE_FLAGS[@]}" --name "$CONTAINER_NAME" \
  --gpus "\"device=${GPU_ID}\"" \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TOKENWAVE_API_KEY="$TOKENWAVE_API_KEY" \
  -e http_proxy="${http_proxy:-http://proxy.cse.cuhk.edu.hk:8000}" \
  -e https_proxy="${https_proxy:-http://proxy.cse.cuhk.edu.hk:8000}" \
  -e CODEX_HOME=/root/.codex \
  -e CONTAINER_NAME="$CONTAINER_NAME" \
  -e BUDGET_SEC="$BUDGET_SEC" \
  -e RESUME_SESSION="$RESUME_SESSION" \
  -e INITIAL_PROMPT="$INITIAL_PROMPT" \
  -e RESUME_PROMPT="$RESUME_PROMPT" \
  -v "$WORK_DIR:/workspace" \
  -v "$TASK_ROOT/workspace/data:/workspace/data:ro" \
  -v "$TASK_ROOT/workspace/evaluation:/workspace/evaluation:ro" \
  -v "$TASK_ROOT/workspace/reference_routers:/workspace/reference_routers:ro" \
  -v "$TASK_ROOT/instruction.md:/workspace/instruction.md:ro" \
  -v "$TASK_ROOT/workspace/README.md:/workspace/README.md:ro" \
  -v "$NODE_DIR:/opt/node:ro" \
  -v "$CODEX_HOME_DIR:/root/.codex" \
  -v "$LOG_DIR:/codex_logs" \
  "$IMAGE" \
  bash -c "$INNER_SCRIPT"

if [[ "${DETACH:-0}" == "1" ]]; then
  echo "[codex_6h] Detached container $CONTAINER_NAME launched."
  echo "[codex_6h] Live log: tail -f $RUN_LOG"
else
  echo "[codex_6h] Run finished. Log: $RUN_LOG"
fi
echo "[codex_6h] To grade on all 6 benchmarks:"
echo "  bash $TASK_ROOT/tests/test.sh $WORK_DIR/submission"
