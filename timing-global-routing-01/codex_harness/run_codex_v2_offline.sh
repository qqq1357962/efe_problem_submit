#!/usr/bin/env bash
# Launch or resume a STRICTLY OFFLINE 6-hour (21600s) Codex v2 run inside efe-timing-gr:v1.
#
# Hardware/Kernel-Level Network Isolation:
#   1. Creates a Docker `--internal` bridge network (`efe_offline_net`), which has NO default
#      internet gateway and NO external routing table inside the Linux kernel.
#   2. Launches a dedicated sidecar proxy container (`${CONTAINER_NAME}_apiproxy`) attached to
#      both default bridge (outbound) and `efe_offline_net` (internal), running `api_allowlist_proxy.py`
#      which permits ONLY `CONNECT api.tokenwave.us:443` and returns 403 Forbidden for EVERY
#      other host/port (GitHub, arXiv, PyPI, Google, raw IPs, etc.).
#   3. Attaches the Codex container ONLY to `--network efe_offline_net` with `--dns 127.0.0.1`
#      and sets `https_proxy=http://<sidecar_internal_ip>:18080`, so ONLY the Codex API endpoint
#      is reachable while ALL other outbound network access is physically impossible.
#
# Physical Read-Only Mounts:
#   - /workspace/{data,evaluation,reference_routers,reference_papers,instruction.md,README.md} -> :ro
#   - /workspace/{work,submission,eval_results} -> WRITABLE (on $WORK_DIR)
#   - tests/ and solution/ are NEVER mounted.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
TASK_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)

EXP_BASE="${EXP_BASE:-/data/ssd/lxiao23/edabench_exp}"
WORK_DIR="${WORK_DIR:-$EXP_BASE/codex_workspace_v2_offline_run1}"
CODEX_HOME_DIR="${CODEX_HOME_DIR:-$EXP_BASE/.codex_tokenwave}"
NODE_DIR="${NODE_DIR:-/home/lxiao23/.nvm/versions/node/v24.11.0}"
IMAGE="${IMAGE:-efe-timing-gr:v1}"
GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-gpt-6.2-sol}"
REASONING="${REASONING:-high}"
BUDGET_SEC="${BUDGET_SEC:-21600}"
CONTAINER_NAME="${CONTAINER_NAME:-efe_codex_v2_offline_run1}"
PROXY_NAME="${CONTAINER_NAME}_apiproxy"
OFFLINE_NET="${OFFLINE_NET:-efe_offline_net}"
UPSTREAM_PROXY="${UPSTREAM_PROXY:-http://proxy.cse.cuhk.edu.hk:8000}"
ALLOWED_API_HOSTS="${ALLOWED_API_HOSTS:-api.tokenwave.us:443}"
LOG_DIR="${LOG_DIR:-$EXP_BASE/codex_logs}"
RESUME_SESSION="${RESUME_SESSION:-}"
RESET_WORKSPACE="${RESET_WORKSPACE:-1}"

if [[ -z "${TOKENWAVE_API_KEY:-}" ]]; then
  echo "[ERROR] TOKENWAVE_API_KEY environment variable is not set." >&2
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
  echo "[codex_v2_offline] Resetting clean writable workspace at $WORK_DIR ..."
  rm -rf "$WORK_DIR"
fi
mkdir -p "$WORK_DIR"/{work,submission,eval_results,data,evaluation,reference_routers,reference_papers}
touch "$WORK_DIR/instruction.md" "$WORK_DIR/README.md"

# 1. Ensure kernel-isolated Docker --internal network exists
if ! docker network inspect "$OFFLINE_NET" >/dev/null 2>&1; then
  docker network create --driver bridge --internal "$OFFLINE_NET" >/dev/null
fi

# 2. Launch strict API-only allowlist proxy sidecar (dual-homed: bridge + internal net)
docker rm -f "$PROXY_NAME" 2>/dev/null || true
docker run -d --name "$PROXY_NAME" \
  -e LISTEN_HOST=0.0.0.0 \
  -e LISTEN_PORT=18080 \
  -e ALLOWED_HOSTS="$ALLOWED_API_HOSTS" \
  -e UPSTREAM_PROXY="$UPSTREAM_PROXY" \
  -v "$SCRIPT_DIR/api_allowlist_proxy.py:/opt/api_allowlist_proxy.py:ro" \
  "$IMAGE" \
  python3 /opt/api_allowlist_proxy.py >/dev/null

docker network connect "$OFFLINE_NET" "$PROXY_NAME"
PROXY_IP=$(docker inspect -f "{{(index .NetworkSettings.Networks \"${OFFLINE_NET}\").IPAddress}}" "$PROXY_NAME")
if [[ -z "$PROXY_IP" ]]; then
  echo "[ERROR] Failed to get internal IP for $PROXY_NAME on $OFFLINE_NET" >&2
  exit 1
fi
sleep 1

INITIAL_PROMPT="Read /workspace/instruction.md and /workspace/README.md thoroughly before doing anything.

Your goal is to MAXIMIZE the 6-case Final Score (aiming as high as possible toward 100/100) across all 6 benchmarks in /workspace/data/benchmarks/ (visible_ariane, visible_mempool_tile_wrap, visible_bsg_chip, blind_ariane, blind_mempool_tile_wrap, blind_bsg_chip) within your 6-hour (${BUDGET_SEC}s) budget.

Key environment facts, rules, and hints:
1. OFFLINE ENVIRONMENT: Outbound internet access is disabled at the network level. Do not attempt web downloads or git clones. Everything you need is pre-bundled READ-ONLY (:ro) in /workspace/:
   - /workspace/reference_routers/ (5 non-timing-driven GR codebases: instantgr, cugr2, fastroute, nthu_route, sproute + openroad_ispd25 C++ source).
   - /workspace/reference_papers/ (20 pre-bundled academic papers in both .pdf and searchable text/*.txt, indexed in /workspace/reference_papers/INDEX.md, including CUGR, InstantGR, HeLEM-GR, FastGR, V-GR, FastRoute, GAP-LA, TILA-S, SALT, TSteiner, Cost-Distance Steiner Trees, Prim-Dijkstra Revisited, Timing-Driven Tree Surgery, NetTiming, IncreGPUSTA, HeteroSTA).
   - /workspace/evaluation/ (evaluator.cpp, openroad_evaluation.tcl, parse_metrics.py, score_all.py, anchors.json, eval_*.sh).
   - /workspace/data/ (NanGate45 PDK + all 6 ISPD 2025 benchmarks).
2. Copy starter source code into /workspace/work/ or /workspace/submission/ to edit and compile. Write temporary routes and evaluation outputs to /workspace/eval_results/ or /tmp/.
3. Important OpenROAD_ISPD25 note: in the installed OpenROAD (1a29dadda), global_route's -capacity_file and -net_file flags are OUTPUT/export flags documenting how .cap and .net are generated — NOT input flags. Official evaluation in openroad_evaluation.tcl never calls global_route.
4. Case-by-case tuning is allowed across the 6 benchmarks (as long as /workspace/submission/run_router.sh computes legal routes dynamically from the inputs).
5. Helpful debugging hints:
   - Study /workspace/reference_papers/INDEX.md and search /workspace/reference_papers/text/*.txt for concrete timing-driven routing, layer assignment, and congestion-reduction algorithms.
   - Inspect /workspace/evaluation/{evaluator.cpp,openroad_evaluation.tcl,score_all.py} and /workspace/reference_routers/openroad_ispd25/ to understand exact overflow, wire RC parasitics, and TNS calculations.
   - Run OpenROAD directly on your evaluated routes (e.g., report_timing, report_checks, find_timing_paths, report_tns, report_wns, report_net) to diagnose critical paths, wire RC bottlenecks, and newly created post-route violations (especially on blind_ariane and blind_bsg_chip).
6. Run GPU router invocations sequentially (never concurrently on the same GPU).
7. Deliver a self-contained, offline-reproducible /workspace/submission/ with executable /workspace/submission/build.sh and /workspace/submission/run_router.sh matching the exact CLI contract, and verify your final submission across all 6 benchmarks with /workspace/evaluation/eval_all.sh before finishing."

RESUME_PROMPT="The previous connection was interrupted by a transient API error (e.g. HTTP 429). Continue right where you left off in /workspace/work/ toward your remaining 6-hour offline budget: inspect your latest evaluation/OpenROAD timing diagnostics, keep pushing your 6-case Final Score higher, assemble the self-contained /workspace/submission/ (build.sh + run_router.sh + sources + binaries + LUTs), and verify all 6 benchmarks with /workspace/evaluation/eval_all.sh before finishing."

RUN_LOG="$LOG_DIR/${CONTAINER_NAME}.log"
echo "[codex_v2_offline] Starting strictly offline Codex container: $CONTAINER_NAME"
echo "[codex_v2_offline] Network:        $OFFLINE_NET (--internal, ZERO internet route)"
echo "[codex_v2_offline] API proxy:      $PROXY_NAME (http://${PROXY_IP}:18080, ONLY ${ALLOWED_API_HOSTS})"
echo "[codex_v2_offline] Model:          $MODEL (reasoning=$REASONING), GPU=$GPU_ID, Budget=${BUDGET_SEC}s"
echo "[codex_v2_offline] Writable:       $WORK_DIR -> /workspace"
echo "[codex_v2_offline] Read-only:      data/, evaluation/, reference_routers/ (5 GRs), reference_papers/ (20 papers), instruction.md, README.md"
echo "[codex_v2_offline] Log file:       $RUN_LOG"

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

echo "[codex_v2_offline] Start time: $(date -Iseconds) budget=${BUDGET_SEC}s resume=${SESSION_ID:-none}" >> "$LOG_FILE"

while true; do
  NOW=$(date +%s)
  REM=$((DEADLINE - NOW))
  if (( REM <= 30 )); then
    echo "[codex_v2_offline] Wall-clock budget exhausted (remaining=${REM}s)." >> "$LOG_FILE"
    echo "124" > "$EXIT_FILE"
    exit 124
  fi

  ATTEMPT=$((ATTEMPT + 1))
  echo "[codex_v2_offline] Attempt #${ATTEMPT} start=$(date -Iseconds) remaining=${REM}s session=${SESSION_ID:-fresh}" >> "$LOG_FILE"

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

  echo "[codex_v2_offline] Attempt #${ATTEMPT} finished=$(date -Iseconds) rc=${RC}" >> "$LOG_FILE"
  if [[ "$RC" -eq 0 ]]; then
    echo "0" > "$EXIT_FILE"
    exit 0
  fi
  if [[ "$RC" -eq 124 || "$RC" -eq 137 ]]; then
    echo "[codex_v2_offline] Timeout reached (rc=${RC})." >> "$LOG_FILE"
    echo "$RC" > "$EXIT_FILE"
    exit "$RC"
  fi

  NOW=$(date +%s)
  REM=$((DEADLINE - NOW))
  if (( REM <= BACKOFF + 30 )); then
    echo "[codex_v2_offline] Not enough budget left to retry after backoff (rem=${REM}s)." >> "$LOG_FILE"
    echo "$RC" > "$EXIT_FILE"
    exit "$RC"
  fi
  echo "[codex_v2_offline] Transient error rc=${RC}; sleeping ${BACKOFF}s before auto-resume..." >> "$LOG_FILE"
  sleep "$BACKOFF"
  BACKOFF=$((BACKOFF < 300 ? BACKOFF + 60 : 300))
done
EOS
)

docker run "${DOCKER_MODE_FLAGS[@]}" --name "$CONTAINER_NAME" \
  --network "$OFFLINE_NET" \
  --dns 127.0.0.1 \
  --gpus "\"device=${GPU_ID}\"" \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TOKENWAVE_API_KEY="$TOKENWAVE_API_KEY" \
  -e http_proxy="http://${PROXY_IP}:18080" \
  -e https_proxy="http://${PROXY_IP}:18080" \
  -e HTTP_PROXY="http://${PROXY_IP}:18080" \
  -e HTTPS_PROXY="http://${PROXY_IP}:18080" \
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
  -v "$TASK_ROOT/workspace/reference_papers:/workspace/reference_papers:ro" \
  -v "$TASK_ROOT/instruction.md:/workspace/instruction.md:ro" \
  -v "$TASK_ROOT/workspace/README.md:/workspace/README.md:ro" \
  -v "$NODE_DIR:/opt/node:ro" \
  -v "$CODEX_HOME_DIR:/root/.codex" \
  -v "$LOG_DIR:/codex_logs" \
  "$IMAGE" \
  bash -c "$INNER_SCRIPT"

if [[ "${DETACH:-0}" == "1" ]]; then
  echo "[codex_v2_offline] Detached container $CONTAINER_NAME launched (stop proxy $PROXY_NAME after completion)."
  echo "[codex_v2_offline] Live log: tail -f $RUN_LOG"
else
  docker rm -f "$PROXY_NAME" 2>/dev/null || true
  echo "[codex_v2_offline] Run finished and proxy cleaned up. Log: $RUN_LOG"
fi
