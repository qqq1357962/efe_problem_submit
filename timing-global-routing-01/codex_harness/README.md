# Codex CLI Evaluation Harness (6-Hour Budget, v3.1)

This directory contains the isolated Codex CLI setup for running a **6-hour (`21,600` s)** evaluation of `timing-global-routing-01` (all 6 benchmarks visible) inside a physically isolated `efe-timing-gr:v1` Docker container.

## Key Isolation Guarantees

1. **Physical Read-Only Input Protection**:
   - `/workspace/data`, `/workspace/evaluation`, `/workspace/reference_routers`, `/workspace/instruction.md`, and `/workspace/README.md` are mounted **read-only (`:ro`)**.
   - Only `/workspace/work`, `/workspace/submission`, and `/workspace/eval_results` (backed by `/data/ssd/lxiao23/edabench_exp/codex_workspace_v4`) are writable.
   - `tests/` and `solution/` (including `solution/ref_router.tar.gz`) are **never mounted** into the Codex container.
2. **Host Codex Binary Reuse**:
   - Mounts host Node.js + `codex` read-only at `/opt/node`.
3. **API Key Hygiene**:
   - `TOKENWAVE_API_KEY` is passed via environment variable at launch time only and never written to the Harbor package.
4. **6-Hour Wall-Clock Budget with Auto-Resume**:
   - Enforced via `timeout 21600` (6 hours) with automatic backoff-and-resume (`codex exec resume`) on transient API errors (e.g., HTTP 429).

## Usage

```bash
export TOKENWAVE_API_KEY="sk-..."
# Foreground or detached (DETACH=1):
DETACH=1 bash /data/ssd/lxiao23/edabench/timing-global-routing-01/codex_harness/run_codex_6h.sh
```

After completion, run independent 6-case grading on `/data/ssd/lxiao23/edabench_exp/codex_workspace_v4/submission`:

```bash
bash /data/ssd/lxiao23/edabench/timing-global-routing-01/tests/test.sh \
  /data/ssd/lxiao23/edabench_exp/codex_workspace_v4/submission
```
